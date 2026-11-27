//! Generic frame detection (auto-crop) for any scan: finds the image area inside film rebate and
//! holder borders, optionally straightens it (auto-level) and applies a choke (expand / shrink).
//!
//! Our own method, on a downscaled log-luminance map:
//! 1. Border colours come from the ring (outer band) of the current box: k-means clusters that are
//!    **dark** (≥ 1.6 log below the brightest interior: holder, slide rebate), **clipped** (open light)
//!    or **bright** (as bright as anything inside: clear film base, open light).
//! 2. A row (column) is border when ≥ 65 % of its pixels match a border colour. From each edge, the
//!    frame starts after the contiguous border run (short gaps, e.g. edge print, are bridged). The
//!    box shrinks and the ring is re-read (holder, then rebate, ...) until nothing changes.
//! 3. Each side is snapped to the strongest edge (luminance gradient) within ±1.5 % and inset 0.5 %.
//! 4. Auto-level: edge points along each side are fitted with lines; a consistent small angle
//!    (0.1°..5°) is reported for straightening.

use crate::SAT_LINEAR;
use crate::stats::percentile_mut;
use lightcraft_raster::Rgb32f;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Result of [`detect_frame`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameDetection {
    /// left, top, right, bottom as fractions of the image.
    pub crop_frac: [f64; 4],
    /// 0..1: share of the four sides that ended on a real border run.
    pub confidence: f64,
    /// Measured tilt of the frame in degrees (counter-clockwise positive, as [`rotate`] counts it), 0
    /// when level or unsure. Straighten with `rotate(img, -angle_deg)`.
    pub angle_deg: f64,
    /// Film base sampled from the near-base border pixels (linear RGB), when enough were found.
    pub film_base_rgb: Option<[f64; 3]>,
}

/// A small working copy: box-downscaled linear RGB.
struct Small {
    w: usize,
    h: usize,
    rgb: Vec<[f32; 3]>,
    g: Vec<f32>,
    /// Local texture: mean |Δg| to the 4 neighbours (film rebate is smooth, image has detail).
    tex: Vec<f32>,
}

fn downscale(img: &Rgb32f, max_side: usize) -> Small {
    let f = img.width.max(img.height).div_ceil(max_side).max(1);
    let (w, h) = (img.width / f, img.height / f);
    let (w, h) = (w.max(1), h.max(1));
    let rgb: Vec<[f32; 3]> = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let mut acc = [0f32; 3];
            let mut n = 0f32;
            for yy in y * f..((y + 1) * f).min(img.height) {
                for xx in x * f..((x + 1) * f).min(img.width) {
                    let p = img.data[yy * img.width + xx];
                    for c in 0..3 {
                        acc[c] += p[c];
                    }
                    n += 1.0;
                }
            }
            acc.map(|v| v / n.max(1.0))
        })
        .collect();
    let g: Vec<f32> = rgb
        .par_iter()
        .map(|p| crate::luma(*p).max(1e-5).log10())
        .collect();
    let tex = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let c: f32 = g[i];
            let mut acc = 0f32;
            let mut n = 0f32;
            for (dx, dy) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)] {
                let (xx, yy) = (x as i64 + dx, y as i64 + dy);
                if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
                    acc += (g[yy as usize * w + xx as usize] - c).abs();
                    n += 1.0;
                }
            }
            acc / n.max(1.0)
        })
        .collect();
    Small { w, h, rgb, g, tex }
}

/// Log-luminance below the brightest film that counts as holder / unexposed slide rebate:
/// negatives rarely exceed 1.6 above base in the image; slides reach ~2.7 in deep shadows.
const DARK_NEGATIVE: f32 = 1.6;
const DARK_POSITIVE: f32 = 2.8;
/// A row/column is border when this share of its pixels matches a border colour.
const BORDER_ROW: f32 = 0.65;
/// Log-RGB distance to a border colour that still counts as that border (rebates shade off with
/// vignetting, so not too tight).
const MATCH: f32 = 0.12;

/// A border colour found on the ring of the current box.
#[derive(Clone, Copy, Debug)]
struct BorderColour {
    log: [f32; 3],
    kind: BorderKind,
    /// Dark borders: log-luminance below which a pixel matches (noise makes colour useless there).
    below: f32,
    /// Bright borders: maximum local texture of a matching pixel (∞ = any).
    max_tex: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum BorderKind {
    Dark,
    Clipped,
    /// Brighter than (almost) everything inside: clear film base or open light.
    Bright,
}

fn log3(p: [f32; 3]) -> [f32; 3] {
    p.map(|v| v.max(1e-5).log10())
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max)
}

/// k-means (k = 5, 8 rounds) on log-RGB points; returns (centre, share).
fn clusters(pts: &[[f32; 3]]) -> Vec<([f32; 3], f32)> {
    if pts.is_empty() {
        return vec![];
    }
    // seeds: luminance quantiles 0.5 %, 25 %, 50 %, 75 %, 99.5 %
    let mut idx: Vec<usize> = (0..pts.len()).collect();
    let lum = |p: &[f32; 3]| p[0] + p[1] + p[2];
    idx.sort_by(|&a, &b| lum(&pts[a]).total_cmp(&lum(&pts[b])));
    let q = |f: f64| pts[idx[((idx.len() - 1) as f64 * f) as usize]];
    let mut c: Vec<[f32; 3]> = vec![q(0.005), q(0.25), q(0.5), q(0.75), q(0.995)];
    let mut assign = vec![0usize; pts.len()];
    for _ in 0..8 {
        for (i, p) in pts.iter().enumerate() {
            assign[i] = (0..c.len())
                .min_by(|&a, &b| dist(*p, c[a]).total_cmp(&dist(*p, c[b])))
                .unwrap_or(0);
        }
        for (k, ck) in c.iter_mut().enumerate() {
            let mut acc = [0f32; 3];
            let mut n = 0f32;
            for (i, p) in pts.iter().enumerate() {
                if assign[i] == k {
                    for j in 0..3 {
                        acc[j] += p[j];
                    }
                    n += 1.0;
                }
            }
            if n > 0.0 {
                *ck = acc.map(|v| v / n);
            }
        }
    }
    (0..c.len())
        .map(|k| {
            let n = assign.iter().filter(|&&a| a == k).count();
            (c[k], n as f32 / pts.len() as f32)
        })
        .filter(|(_, share)| *share > 0.0)
        .collect()
}

impl BorderColour {
    #[inline]
    fn matches(&self, rgb: [f32; 3], g: f32, tex: f32) -> bool {
        match self.kind {
            BorderKind::Clipped => rgb.iter().any(|&v| v >= SAT_LINEAR),
            BorderKind::Dark => g < self.below,
            BorderKind::Bright => tex <= self.max_tex && dist(log3(rgb), self.log) < MATCH,
        }
    }
}

/// Border colours on the ring (outer band) of `bx`: colours common on the ring but rare inside.
fn ring_borders(s: &Small, bx: [usize; 4], dark: f32) -> Vec<BorderColour> {
    let dark_gap = if dark > 2.0 { 1.5 } else { 1.0 };
    let (bw, bh) = (bx[2] - bx[0], bx[3] - bx[1]);
    let band = (bw.min(bh) / 50).max(2);
    if bw <= 8 * band || bh <= 8 * band {
        return vec![];
    }
    let mut ring = vec![];
    let mut inner: Vec<([f32; 3], f32, f32)> = vec![];
    for y in bx[1]..bx[3] {
        for x in bx[0]..bx[2] {
            let i = y * s.w + x;
            let on_ring =
                x < bx[0] + band || x >= bx[2] - band || y < bx[1] + band || y >= bx[3] - band;
            if on_ring {
                ring.push(log3(s.rgb[i]));
            } else if x >= bx[0] + 4 * band
                && x < bx[2] - 4 * band
                && y >= bx[1] + 4 * band
                && y < bx[3] - 4 * band
            {
                inner.push((s.rgb[i], s.g[i], s.tex[i]));
            }
        }
    }
    let mut ig: Vec<f32> = inner.iter().map(|p| p.1).collect();
    let Some(inner_med) = percentile_mut(&mut ig, 50.0).map(|v| v as f32) else {
        return vec![];
    };
    let inner_p90 = percentile_mut(&mut ig, 90.0)
        .map(|v| v as f32)
        .unwrap_or(0.0);
    // "smooth": below the 35th percentile of the interior's texture
    let mut it: Vec<f32> = inner.iter().map(|p| p.2).collect();
    let smooth_tex = percentile_mut(&mut it, 35.0)
        .map(|v| v as f32)
        .unwrap_or(0.0);
    let sat = SAT_LINEAR.log10();
    let debug = std::env::var_os("NEGCRAFT_DEBUG_CROP").is_some();
    let mut out = vec![];
    for (c, share) in clusters(&ring) {
        let g = c[0] * crate::LUMA[0] + c[1] * crate::LUMA[1] + c[2] * crate::LUMA[2];
        // dark borders (holders, unexposed slide film) are noisy and shaded: match by luminance
        let b = if c.iter().any(|&v| v >= sat - 0.002) {
            BorderColour {
                log: c,
                kind: BorderKind::Clipped,
                below: f32::MIN,
                max_tex: f32::MAX,
            }
        } else if g < inner_med - dark_gap {
            BorderColour {
                log: c,
                kind: BorderKind::Dark,
                below: g + 0.25,
                max_tex: f32::MAX,
            }
        } else {
            BorderColour {
                log: c,
                kind: BorderKind::Bright,
                below: f32::MIN,
                max_tex: f32::MAX,
            }
        };
        let share_inside = |b: &BorderColour| {
            inner
                .iter()
                .filter(|(p, g, t)| b.matches(*p, *g, *t))
                .count() as f32
                / inner.len().max(1) as f32
        };
        let mut b = b;
        let mut inside = share_inside(&b);
        if b.kind == BorderKind::Bright && inside >= (0.2 * share).max(0.02) {
            // the same colour occurs inside (thin shadows look like base): keep only smooth pixels
            b.max_tex = smooth_tex;
            inside = share_inside(&b);
        }
        // rare inside, or film-base-like (thinner than 90 % of the image) and not common inside
        let ok = share >= 0.05
            && (inside < (0.2 * share).max(0.02)
                || (b.kind == BorderKind::Bright && g >= inner_p90 && inside < 0.5 * share));
        if debug {
            eprintln!(
                "  ring cluster {c:?} g {g:.2} share {share:.2} inside {inside:.3} {:?} ok={ok}",
                b.kind
            );
        }
        if ok {
            out.push(b);
        }
    }
    out
}

/// Detect the frame. `base` (linear RGB) is the known film base, if any; `positive` selects the
/// slide threshold for dark borders.
pub fn detect_frame(img: &Rgb32f, base: Option<[f64; 3]>, positive: bool) -> FrameDetection {
    let dark = if positive {
        DARK_POSITIVE
    } else {
        DARK_NEGATIVE
    };
    let s = downscale(img, 900);
    let (w, h) = (s.w, s.h);
    if w < 32 || h < 32 {
        return whole();
    }
    let given_base = base.map(|b| log3(b.map(|v| v as f32)));
    let mut bx = [0usize, 0, w, h]; // x0, y0, x1, y1
    let mut found = [false; 4];
    let mut bright_seen: Vec<([f32; 3], usize)> = vec![];
    for _round in 0..8 {
        let mut borders = ring_borders(&s, bx, dark);
        if let Some(g) = given_base
            && !borders.iter().any(|b| dist(b.log, g) < MATCH)
        {
            borders.push(BorderColour {
                log: g,
                kind: BorderKind::Bright,
                below: f32::MIN,
                max_tex: f32::MAX,
            });
        }
        if std::env::var_os("NEGCRAFT_DEBUG_CROP").is_some() {
            eprintln!("autocrop round {_round}: box {bx:?} borders {borders:?}");
        }
        if borders.is_empty() {
            break;
        }
        let is_border = |x: usize, y: usize| {
            let i = y * w + x;
            borders
                .iter()
                .any(|b| b.matches(s.rgb[i], s.g[i], s.tex[i]))
        };
        let prev = bx;
        let mut nb = bx;
        let mut nf = found;
        for _pass in 0..2 {
            let rows: Vec<bool> = (nb[1]..nb[3])
                .map(|y| frac((nb[0]..nb[2]).map(|x| is_border(x, y))) >= BORDER_ROW)
                .collect();
            let len = rows.len();
            let (t, tf) = run_from_start(&rows, len);
            let (bm, bf) = run_from_end(&rows, len);
            if bm > t {
                let y0 = nb[1];
                nb[1] = y0 + t;
                nb[3] = y0 + bm;
                nf[1] |= tf;
                nf[3] |= bf;
            }
            let cols: Vec<bool> = (nb[0]..nb[2])
                .map(|x| frac((nb[1]..nb[3]).map(|y| is_border(x, y))) >= BORDER_ROW)
                .collect();
            let len = cols.len();
            let (l, lf) = run_from_start(&cols, len);
            let (r, rf) = run_from_end(&cols, len);
            if r > l {
                let x0 = nb[0];
                nb[0] = x0 + l;
                nb[2] = x0 + r;
                nf[0] |= lf;
                nf[2] |= rf;
            }
        }
        if nb == prev {
            break;
        }
        // remember bright borders (base candidates) with how many pixels they matched
        for b in borders.iter().filter(|b| b.kind == BorderKind::Bright) {
            let mut n = 0;
            for y in prev[1]..prev[3] {
                for x in prev[0]..prev[2] {
                    let inside = x >= nb[0] && x < nb[2] && y >= nb[1] && y < nb[3];
                    if !inside && b.matches(s.rgb[y * w + x], s.g[y * w + x], s.tex[y * w + x]) {
                        n += 1;
                    }
                }
            }
            bright_seen.push((b.log, n));
        }
        bx = nb;
        found = nf;
    }
    // snap each found side to the strongest edge nearby, then inset
    let snap = |pos: usize, len: usize, horizontal: bool, inward: i64| -> usize {
        let rad = ((len as f64) * 0.015).ceil() as i64;
        let mut best = (0f32, pos as i64);
        for p in (pos as i64 - rad).max(1)..=(pos as i64 + rad).min(len as i64 - 2) {
            let grad = if horizontal {
                profile_diff_row(&s.g, w, bx[0], bx[2], p as usize)
            } else {
                profile_diff_col(&s.g, w, bx[1], bx[3], p as usize)
            };
            if grad > best.0 {
                best = (grad, p);
            }
        }
        let inset = ((len as f64) * 0.005).ceil() as i64;
        (best.1 + inward * inset).clamp(0, len as i64) as usize
    };
    let mut fb = bx;
    if found[1] {
        fb[1] = snap(bx[1], h, true, 1);
    }
    if found[3] {
        fb[3] = snap(bx[3], h, true, -1);
    }
    if found[0] {
        fb[0] = snap(bx[0], w, false, 1);
    }
    if found[2] {
        fb[2] = snap(bx[2], w, false, -1);
    }
    if fb[2] <= fb[0] + w / 10 || fb[3] <= fb[1] + h / 10 {
        return whole();
    }
    let area = ((fb[2] - fb[0]) * (fb[3] - fb[1])) as f64 / (w * h) as f64;
    if area < 0.15 {
        return whole();
    }
    // film base: the brightest unclipped border colour with real support that is not brighter than
    // the thinnest film inside (open light is)
    let mut ig: Vec<f32> = (fb[1]..fb[3])
        .flat_map(|y| (fb[0]..fb[2]).map(move |x| y * w + x))
        .filter(|&i| !s.rgb[i].iter().any(|&v| v >= SAT_LINEAR))
        .map(|i| s.g[i])
        .collect();
    let top = percentile_mut(&mut ig, 99.5)
        .map(|v| v as f32)
        .unwrap_or(0.0);
    let p90 = percentile_mut(&mut ig, 90.0)
        .map(|v| v as f32)
        .unwrap_or(0.0);
    let lum = |l: &[f32; 3]| l[0] * crate::LUMA[0] + l[1] * crate::LUMA[1] + l[2] * crate::LUMA[2];
    // film base is brighter than 90 % of the image; open light is brighter than all of it
    let cands: Vec<&([f32; 3], usize)> = bright_seen
        .iter()
        .filter(|(l, n)| *n >= 200 && lum(l) >= p90)
        .collect();
    let film_base_rgb = cands
        .iter()
        .filter(|(l, _)| lum(l) <= top + 0.1)
        .max_by(|a, b| lum(&a.0).total_cmp(&lum(&b.0)))
        .or_else(|| cands.iter().min_by(|a, b| lum(&a.0).total_cmp(&lum(&b.0))))
        .map(|(l, _)| l.map(|v| 10f64.powf(v as f64)));
    let angle_deg = level_angle(&s.g, w, h, fb, &found);
    FrameDetection {
        crop_frac: [
            fb[0] as f64 / w as f64,
            fb[1] as f64 / h as f64,
            fb[2] as f64 / w as f64,
            fb[3] as f64 / h as f64,
        ],
        confidence: found.iter().filter(|f| **f).count() as f64 / 4.0,
        angle_deg,
        film_base_rgb,
    }
}

fn frac(it: impl Iterator<Item = bool>) -> f32 {
    let (mut n, mut b) = (0usize, 0usize);
    for v in it {
        n += 1;
        if v {
            b += 1;
        }
    }
    if n == 0 { 0.0 } else { b as f32 / n as f32 }
}

fn whole() -> FrameDetection {
    FrameDetection {
        crop_frac: [0.0, 0.0, 1.0, 1.0],
        confidence: 0.0,
        angle_deg: 0.0,
        film_base_rgb: None,
    }
}

/// End of the border run starting at index 0 (exclusive), bridging image-like gaps of up to 1 %;
/// at most 35 % of the length. Returns (position, whether a run was found).
fn run_from_start(border: &[bool], len: usize) -> (usize, bool) {
    let max = (len as f64 * 0.35) as usize;
    let gap = ((len as f64) * 0.01).ceil() as usize;
    let mut end = 0;
    let mut i = 0;
    while i < max {
        if border[i] {
            end = i + 1;
            i += 1;
            continue;
        }
        // bridge a short non-border gap if the run continues after it
        let resume = (i..(i + gap + 1).min(max)).find(|&j| border[j]);
        match resume {
            Some(j) if end > 0 => i = j,
            _ => break,
        }
    }
    (end, end > 0)
}

fn run_from_end(border: &[bool], len: usize) -> (usize, bool) {
    let rev: Vec<bool> = border.iter().rev().copied().collect();
    let (n, f) = run_from_start(&rev, len);
    (len - n, f)
}

fn profile_diff_row(g: &[f32], w: usize, x0: usize, x1: usize, y: usize) -> f32 {
    let mean =
        |yy: usize| g[yy * w + x0..yy * w + x1].iter().sum::<f32>() / (x1 - x0).max(1) as f32;
    (mean(y) - mean(y - 1)).abs()
}

fn profile_diff_col(g: &[f32], w: usize, y0: usize, y1: usize, x: usize) -> f32 {
    let mean = |xx: usize| (y0..y1).map(|y| g[y * w + xx]).sum::<f32>() / (y1 - y0).max(1) as f32;
    (mean(x) - mean(x - 1)).abs()
}

/// Fit lines to the found sides; return a consistent tilt in degrees (CCW positive) or 0.
fn level_angle(g: &[f32], w: usize, h: usize, fb: [usize; 4], found: &[bool; 4]) -> f64 {
    let mut angles = vec![];
    let n = 24;
    // a 5° tilt moves an edge by tan 5° x half the side between the centre and the outer samples
    let tilt = 5f64.to_radians().tan();
    let rad_y = (((fb[2] - fb[0]) as f64 * 0.4 * tilt).ceil() as usize)
        .max(((h as f64) * 0.01).ceil() as usize)
        + 2;
    let rad_x = (((fb[3] - fb[1]) as f64 * 0.4 * tilt).ceil() as usize)
        .max(((w as f64) * 0.01).ceil() as usize)
        + 2;
    // the edge at one sample: of the strong steps (local maxima of |Δg| over 0.15) in the window
    // whose outer side is smooth (rebate, holder; image detail is not), the one nearest the crop
    // edge (a rebate's outer edge or the holder can be stronger)
    let nearest = |steps: &mut dyn Iterator<Item = (usize, f32)>,
                   at: usize,
                   smooth_out: &dyn Fn(usize) -> bool|
     -> Option<usize> {
        let v: Vec<(usize, f32)> = steps.collect();
        (0..v.len())
            .filter(|&k| {
                v[k].1 > 0.15
                    && (k == 0 || v[k].1 >= v[k - 1].1)
                    && (k + 1 == v.len() || v[k].1 >= v[k + 1].1)
                    && smooth_out(v[k].0)
            })
            .map(|k| v[k].0)
            .min_by_key(|&p| p.abs_diff(at))
    };
    // mean |Δg| over 5 px on the outer side of a step at `p` (the step itself excluded)
    const SMOOTH: f32 = 0.05;
    let smooth_y = |x: usize, p: usize, out: i64| {
        let ys: Vec<usize> = (1..=6)
            .map(|d| p as i64 + out * d - if out > 0 { 0 } else { 1 })
            .filter(|&y| y >= 1 && (y as usize) < h)
            .map(|y| y as usize)
            .collect();
        let m: f32 = ys
            .windows(2)
            .map(|q| (g[q[0] * w + x] - g[q[1] * w + x]).abs())
            .sum::<f32>()
            / (ys.len().max(2) - 1) as f32;
        ys.len() >= 4 && m < SMOOTH
    };
    let smooth_x = |y: usize, p: usize, out: i64| {
        let xs: Vec<usize> = (1..=6)
            .map(|d| p as i64 + out * d - if out > 0 { 0 } else { 1 })
            .filter(|&x| x >= 1 && (x as usize) < w)
            .map(|x| x as usize)
            .collect();
        let m: f32 = xs
            .windows(2)
            .map(|q| (g[y * w + q[0]] - g[y * w + q[1]]).abs())
            .sum::<f32>()
            / (xs.len().max(2) - 1) as f32;
        xs.len() >= 4 && m < SMOOTH
    };
    // horizontal sides: edge y at sample x positions (the middle 80 % of the side)
    for (side, y0) in [(1usize, fb[1]), (3, fb[3])] {
        if !found[side] {
            continue;
        }
        let mut pts = vec![];
        for k in 0..=n {
            let x = fb[0] + (fb[2] - fb[0]) * (n / 10 + k * 8 / 10) / n;
            if x >= w {
                continue;
            }
            let (a, b) = (y0.saturating_sub(rad_y).max(1), (y0 + rad_y).min(h - 1));
            let mut it = (a..b).map(|y| (y, (g[y * w + x] - g[(y - 1) * w + x]).abs()));
            let out = if side == 1 { -1 } else { 1 };
            if let Some(y) = nearest(&mut it, y0, &|p| smooth_y(x, p, out)) {
                pts.push((x as f64, y as f64));
            }
        }
        if let Some(s) = fit_slope(&pts) {
            angles.push(-s.atan().to_degrees());
        }
    }
    for (side, x0) in [(0usize, fb[0]), (2, fb[2])] {
        if !found[side] {
            continue;
        }
        let mut pts = vec![];
        for k in 0..=n {
            let y = fb[1] + (fb[3] - fb[1]) * (n / 10 + k * 8 / 10) / n;
            if y >= h {
                continue;
            }
            let (a, b) = (x0.saturating_sub(rad_x).max(1), (x0 + rad_x).min(w - 1));
            let mut it = (a..b).map(|x| (x, (g[y * w + x] - g[y * w + x - 1]).abs()));
            let out = if side == 0 { -1 } else { 1 };
            if let Some(x) = nearest(&mut it, x0, &|p| smooth_x(y, p, out)) {
                pts.push((y as f64, x as f64));
            }
        }
        if let Some(s) = fit_slope(&pts) {
            angles.push(s.atan().to_degrees());
        }
    }
    if std::env::var_os("NEGCRAFT_DEBUG_LEVEL").is_some() {
        eprintln!("level angles {angles:?}");
    }
    if angles.len() < 2 {
        return 0.0;
    }
    angles.sort_by(f64::total_cmp);
    let med = angles[angles.len() / 2];
    // sides that agree with the median (one side can lock onto a wrong edge)
    let agree: Vec<f64> = angles
        .iter()
        .copied()
        .filter(|a| (a - med).abs() <= 0.3)
        .collect();
    if agree.len() < 2 || med.abs() < 0.1 || med.abs() > 5.0 {
        return 0.0;
    }
    agree.iter().sum::<f64>() / agree.len() as f64
}

/// Tilt of a known crop's edges (degrees, counter-clockwise positive like [`rotate`]; 0 when level or
/// unsure): the frame detector's edge fit on any crop, e.g. a holder crop.
pub fn measure_level(img: &Rgb32f, crop_frac: [f64; 4]) -> f64 {
    let s = downscale(img, 900);
    let (w, h) = (s.w, s.h);
    if w < 32 || h < 32 {
        return 0.0;
    }
    let fb = [
        ((crop_frac[0] * w as f64) as usize).min(w - 1),
        ((crop_frac[1] * h as f64) as usize).min(h - 1),
        ((crop_frac[2] * w as f64) as usize).clamp(1, w - 1),
        ((crop_frac[3] * h as f64) as usize).clamp(1, h - 1),
    ];
    if fb[2] <= fb[0] + 16 || fb[3] <= fb[1] + 16 {
        return 0.0;
    }
    level_angle(&s.g, w, h, fb, &[true; 4])
}

/// Robust-ish slope: least squares after dropping points > 2 px from a first fit.
fn fit_slope(pts: &[(f64, f64)]) -> Option<f64> {
    let fit = |p: &[(f64, f64)]| -> Option<(f64, f64)> {
        if p.len() < 6 {
            return None;
        }
        let n = p.len() as f64;
        let (sx, sy) = p.iter().fold((0.0, 0.0), |a, q| (a.0 + q.0, a.1 + q.1));
        let (mx, my) = (sx / n, sy / n);
        let (mut sxx, mut sxy) = (0.0, 0.0);
        for q in p {
            sxx += (q.0 - mx) * (q.0 - mx);
            sxy += (q.0 - mx) * (q.1 - my);
        }
        if sxx <= 0.0 {
            return None;
        }
        let s = sxy / sxx;
        Some((s, my - s * mx))
    };
    let (s, c) = fit(pts)?;
    let keep: Vec<(f64, f64)> = pts
        .iter()
        .copied()
        .filter(|q| (q.1 - (s * q.0 + c)).abs() <= 2.0)
        .collect();
    fit(&keep).map(|v| v.0)
}

/// Rotate an image by `deg` (CCW positive) about its centre, same size, bilinear, edges clamped.
pub fn rotate(img: &Rgb32f, deg: f64) -> Rgb32f {
    let (w, h) = (img.width, img.height);
    let (s, c) = deg.to_radians().sin_cos();
    let (cx, cy) = ((w as f64 - 1.0) / 2.0, (h as f64 - 1.0) / 2.0);
    let data = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % w) as f64 - cx, (i / w) as f64 - cy);
            // inverse map: source = R(-deg) · dest (image y points down, so CCW uses -sin on x)
            let sx = c * x - s * y + cx;
            let sy = s * x + c * y + cy;
            bilinear(img, sx, sy)
        })
        .collect();
    Rgb32f {
        width: w,
        height: h,
        data,
    }
}

fn bilinear(img: &Rgb32f, x: f64, y: f64) -> [f32; 3] {
    let (w, h) = (img.width as f64, img.height as f64);
    let x = x.clamp(0.0, w - 1.0);
    let y = y.clamp(0.0, h - 1.0);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(img.width - 1), (y0 + 1).min(img.height - 1));
    let (fx, fy) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
    let p = |xx: usize, yy: usize| img.data[yy * img.width + xx];
    let (a, b, c, d) = (p(x0, y0), p(x1, y0), p(x0, y1), p(x1, y1));
    [0, 1, 2].map(|k| {
        let top = a[k] + (b[k] - a[k]) * fx;
        let bot = c[k] + (d[k] - c[k]) * fx;
        top + (bot - top) * fy
    })
}

/// Log-RGB distance to the film base that counts as base on the rebate (it shades off a little).
const RING_TOL: f32 = 0.12;
/// A line is rebate when this share of it is base-coloured (deep shadows of a thin negative reach
/// ~0.93 on the samples; the rebate band 0.95-0.99).
const RING_BAND: f32 = 0.95;
/// One line inside a band may dip to this (dust, a scratch).
const RING_DIP: f32 = 0.85;
/// A line outside the band below this share is something other than film base (rebate evidence).
const RING_OUTSIDE: f32 = 0.5;

/// Snap each side of a negative's crop to the film-base band (rebate / frame gap) around the image:
/// the first band met from outside, searching 8 % outside to 20 % inside the side, then past its
/// soft inner edge. Fixes a holder crop that keeps a strip of rebate (or cuts into the image) and a frame crop
/// that stops at the sprocket area. Sides without a clear band keep their position.
/// `base`: the film base when known; otherwise the crop's brightest unclipped 2 % (the analysis's
/// in-frame estimate, which a crop with rebate in it lands on). Returns the new crop and which
/// sides moved.
pub fn trim_to_base_ring(
    img: &Rgb32f,
    crop_frac: [f64; 4],
    base: Option<[f64; 3]>,
) -> ([f64; 4], [bool; 4]) {
    let s = downscale(img, 900);
    let (w, h) = (s.w, s.h);
    if w < 32 || h < 32 {
        return (crop_frac, [false; 4]);
    }
    let bx = [
        ((crop_frac[0] * w as f64) as usize).min(w - 1),
        ((crop_frac[1] * h as f64) as usize).min(h - 1),
        ((crop_frac[2] * w as f64).ceil() as usize).clamp(1, w),
        ((crop_frac[3] * h as f64).ceil() as usize).clamp(1, h),
    ];
    if bx[2] <= bx[0] + 16 || bx[3] <= bx[1] + 16 {
        return (crop_frac, [false; 4]);
    }
    let base = match base {
        Some(b) => b,
        None => {
            let px: Vec<[f32; 3]> = (bx[1]..bx[3])
                .flat_map(|y| (bx[0]..bx[2]).map(move |x| y * w + x))
                .map(|i| s.rgb[i])
                .collect();
            match crate::frame::sample_brightest(&px, 0.02, 50) {
                Some(b) => b,
                None => return (crop_frac, [false; 4]),
            }
        }
    };
    if std::env::var_os("NEGCRAFT_DEBUG_CROP").is_some() {
        eprintln!("base ring: base {base:?} box {bx:?}");
    }
    let bl = log3(base.map(|v| v as f32));
    let is_base = |x: usize, y: usize| dist(log3(s.rgb[y * w + x]), bl) < RING_TOL;
    let (bw, bh) = (bx[2] - bx[0], bx[3] - bx[1]);
    // lines are judged on the middle 80 % of the crop (corners hold the other sides' borders)
    let (mx0, mx1) = (bx[0] + bw / 10, bx[2] - bw / 10);
    let (my0, my1) = (bx[1] + bh / 10, bx[3] - bh / 10);
    let col = |x: usize| frac((my0..my1).map(|y| is_base(x, y)));
    let row = |y: usize| frac((mx0..mx1).map(|x| is_base(x, y)));
    let debug = std::env::var_os("NEGCRAFT_DEBUG_CROP").is_some();
    let mut out = bx;
    let mut moved = [false; 4];
    for side in 0..4 {
        let horizontal = side % 2 == 1; // top/bottom sides are rows
        let (len, edge) = if horizontal {
            (h, bx[side])
        } else {
            (w, bx[side])
        };
        let span = if horizontal { bh } else { bw };
        let inward: i64 = if side < 2 { 1 } else { -1 };
        // the side's first image line is `edge` (left/top) or `edge - 1` (right/bottom)
        let first = if side < 2 {
            edge as i64
        } else {
            edge as i64 - 1
        };
        let n_out = ((span as f64) * 0.08) as i64;
        let n_in = ((span as f64) * 0.20) as i64;
        // positions from outside to inside; k = 0 is the outermost
        let pos: Vec<usize> = (-n_out..n_in)
            .map(|k| first + inward * k)
            .filter(|&p| p >= 0 && (p as usize) < len)
            .map(|p| p as usize)
            .collect();
        let prof: Vec<f32> = pos
            .iter()
            .map(|&p| if horizontal { row(p) } else { col(p) })
            .collect();
        if debug {
            let t: Vec<String> = prof
                .iter()
                .map(|f| format!("{:2}", (f * 99.0) as u32))
                .collect();
            eprintln!("base ring side {side} from {}: {}", pos[0], t.join(" "));
        }
        // the first band from outside: the rebate comes before the image, whose deep shadows can
        // also reach the band level further in (a single dip allowed for dust or a scratch)
        let mut band: Option<(usize, usize)> = None;
        if let Some(s0) = prof.iter().position(|&v| v >= RING_BAND) {
            let mut e = s0;
            let mut j = s0 + 1;
            while j < prof.len() {
                if prof[j] >= RING_BAND {
                    e = j;
                    j += 1;
                } else if prof[j] >= RING_DIP && j + 1 < prof.len() && prof[j + 1] >= RING_BAND {
                    j += 1;
                } else {
                    break;
                }
            }
            band = Some((s0, e));
        }
        let Some((s0, e)) = band else { continue };
        // rebate evidence: something that is not film base (holder, sprocket holes, open light, a
        // neighbouring frame) lies outside the band. A band touching the scan's edge with nothing
        // beyond it may be scene content of base density, so it stays.
        // (the band may start at the search window's outer end: look further out, up to 15 %)
        let outside_seen = prof[..s0].iter().any(|&v| v < RING_OUTSIDE) || {
            let start = pos[s0] as i64;
            let reach = ((span as f64) * 0.15) as i64;
            (1..=reach)
                .map(|d| start - inward * d)
                .take_while(|&p| p >= 0 && (p as usize) < len)
                .any(|p| {
                    let v = if horizontal {
                        row(p as usize)
                    } else {
                        col(p as usize)
                    };
                    v < RING_OUTSIDE
                })
        };
        if !outside_seen {
            if debug {
                eprintln!(
                    "base ring side {side}: band at {} has nothing outside it: kept",
                    pos[s0]
                );
            }
            continue;
        }
        // the image's own base-likeness just inside the band, then the band's soft inner edge
        let a = e + 1 + (len as f64 * 0.02) as usize;
        let b = (e + 1 + (len as f64 * 0.10) as usize).min(prof.len());
        let mut inner: Vec<f32> = if a < b { prof[a..b].to_vec() } else { vec![] };
        let level = percentile_mut(&mut inner, 50.0)
            .map(|v| v as f32)
            .unwrap_or(0.0);
        let thr = level + 0.15 * (1.0 - level);
        let soft_max = ((len as f64) * 0.015).ceil() as usize;
        let mut q = e + 1;
        while q < prof.len() && q <= e + soft_max && prof[q] > thr {
            q += 1;
        }
        if q >= prof.len() {
            continue;
        }
        let inset = ((len as f64) * 0.005).ceil() as usize;
        let q = (q + inset).min(prof.len() - 1);
        let p = pos[q];
        let new_edge = if side < 2 { p } else { p + 1 };
        if debug {
            eprintln!(
                "base ring side {side}: band end {} edge {} -> {} (inside level {level:.2})",
                pos[e], edge, new_edge
            );
        }
        out[side] = new_edge;
        moved[side] = new_edge != edge;
    }
    // a ring that leaves a sliver is not a frame
    if out[2] <= out[0] + w / 10 || out[3] <= out[1] + h / 10 {
        return (crop_frac, [false; 4]);
    }
    let mut cf = crop_frac;
    for side in 0..4 {
        if moved[side] {
            cf[side] = out[side] as f64 / if side % 2 == 1 { h } else { w } as f64;
        }
    }
    (cf, moved)
}

/// Apply a choke to a crop: expand (+) or shrink (−) by `pct` % of the crop's short side.
pub fn choke(crop_frac: [f64; 4], w: usize, h: usize, pct: f64) -> [f64; 4] {
    if pct == 0.0 {
        return crop_frac;
    }
    let cw = (crop_frac[2] - crop_frac[0]) * w as f64;
    let ch = (crop_frac[3] - crop_frac[1]) * h as f64;
    let d = cw.min(ch) * pct / 100.0;
    let (dx, dy) = (d / w as f64, d / h as f64);
    let mut c = [
        (crop_frac[0] - dx).max(0.0),
        (crop_frac[1] - dy).max(0.0),
        (crop_frac[2] + dx).min(1.0),
        (crop_frac[3] + dy).min(1.0),
    ];
    // never invert
    if c[2] <= c[0] + 0.01 {
        let m = (crop_frac[0] + crop_frac[2]) / 2.0;
        c[0] = m - 0.005;
        c[2] = m + 0.005;
    }
    if c[3] <= c[1] + 0.01 {
        let m = (crop_frac[1] + crop_frac[3]) / 2.0;
        c[1] = m - 0.005;
        c[3] = m + 0.005;
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic scan: dark holder, bright rebate band, mid-density image with texture.
    fn scan(w: usize, h: usize, frame: [usize; 4], rebate: usize) -> Rgb32f {
        let mut data = vec![[0.004f32; 3]; w * h];
        for y in 0..h {
            for x in 0..w {
                let in_film = x + rebate >= frame[0]
                    && x < frame[2] + rebate
                    && y + rebate >= frame[1]
                    && y < frame[3] + rebate;
                let in_img = x >= frame[0] && x < frame[2] && y >= frame[1] && y < frame[3];
                if in_img {
                    let v = 0.05 + 0.25 * (((x / 7 + y / 11) % 5) as f32 / 5.0);
                    data[y * w + x] = [v * 1.4, v, v * 0.6];
                } else if in_film {
                    data[y * w + x] = [0.8, 0.45, 0.25];
                }
            }
        }
        Rgb32f {
            width: w,
            height: h,
            data,
        }
    }

    #[test]
    fn finds_frame_inside_rebate_and_holder() {
        let img = scan(600, 400, [100, 80, 520, 330], 30);
        let d = detect_frame(&img, None, false);
        let px = [
            d.crop_frac[0] * 600.0,
            d.crop_frac[1] * 400.0,
            d.crop_frac[2] * 600.0,
            d.crop_frac[3] * 400.0,
        ];
        let want = [100.0, 80.0, 520.0, 330.0];
        for k in 0..4 {
            assert!(
                (px[k] - want[k]).abs() <= 8.0,
                "side {k}: {px:?} vs {want:?}"
            );
        }
        assert!(d.confidence >= 0.99);
        let b = d.film_base_rgb.unwrap();
        assert!(
            (b[0] - 0.8).abs() < 0.02 && (b[2] - 0.25).abs() < 0.02,
            "{b:?}"
        );
    }

    #[test]
    fn detects_and_reverses_a_small_tilt() {
        let img = scan(800, 540, [120, 90, 690, 450], 30);
        let tilted = rotate(&img, 1.5);
        let d = detect_frame(&tilted, None, false);
        assert!((d.angle_deg - 1.5).abs() < 0.3, "angle {}", d.angle_deg);
        let fixed = detect_frame(&rotate(&tilted, -d.angle_deg), None, false);
        assert!(
            fixed.angle_deg.abs() < 0.15,
            "after straightening: {}",
            fixed.angle_deg
        );
    }

    #[test]
    fn base_ring_trims_a_rebate_strip_and_reaches_a_short_side() {
        // a holder-style crop: 30 px of rebate kept on the left, 20 px of image cut on the right
        let img = scan(600, 400, [100, 80, 520, 330], 30);
        let given = [70.0 / 600.0, 80.0 / 400.0, 500.0 / 600.0, 330.0 / 400.0];
        let (cf, moved) = trim_to_base_ring(&img, given, Some([0.8, 0.45, 0.25]));
        let px = [cf[0] * 600.0, cf[1] * 400.0, cf[2] * 600.0, cf[3] * 400.0];
        assert!(moved[0] && moved[2], "{moved:?}");
        assert!((100.0..=108.0).contains(&px[0]), "left {px:?}");
        assert!((510.0..=520.0).contains(&px[2]), "right {px:?}");
        // top and bottom already sit on the frame edge: they stay within the inset
        assert!(
            (80.0..=86.0).contains(&px[1]) && (324.0..=330.0).contains(&px[3]),
            "{px:?}"
        );
        // without a known base, the crop's brightest film is the base
        let (cf2, _) = trim_to_base_ring(&img, given, None);
        assert_eq!(cf, cf2);
    }

    #[test]
    fn base_ring_keeps_base_coloured_scene_at_the_scan_edge() {
        // a borderless scan: the leftmost 70 columns are textured scene at film-base density
        let base = [0.8f32, 0.45, 0.25];
        let img = Rgb32f::from_fn(600, 400, |x, y| {
            let n = ((x * 31 + y * 17) % 7) as f32 * 0.004;
            if x < 70 {
                base.map(|v| v * (0.97 + n))
            } else {
                let v = 0.05 + 0.25 * (((x / 7 + y / 11) % 5) as f32 / 5.0);
                [v * 1.4, v, v * 0.6]
            }
        });
        let whole = [0.0, 0.0, 1.0, 1.0];
        let (cf, moved) = trim_to_base_ring(&img, whole, Some([0.8, 0.45, 0.25]));
        assert_eq!((cf, moved), (whole, [false; 4]));
    }

    #[test]
    fn base_ring_leaves_a_clean_crop_alone() {
        let img = scan(600, 400, [100, 80, 520, 330], 30);
        let c = [102.0 / 600.0, 82.0 / 400.0, 518.0 / 600.0, 328.0 / 400.0];
        let (cf, _) = trim_to_base_ring(&img, c, Some([0.8, 0.45, 0.25]));
        for k in 0..4 {
            assert!((cf[k] - c[k]).abs() < 0.012, "side {k}: {cf:?} vs {c:?}");
        }
    }

    #[test]
    fn measures_the_tilt_of_a_given_crop() {
        let img = scan(800, 540, [120, 90, 690, 450], 30);
        let c = [120.0 / 800.0, 90.0 / 540.0, 690.0 / 800.0, 450.0 / 540.0];
        for t in [1.2, -1.2, 2.5, -2.5] {
            let a = measure_level(&rotate(&img, t), c);
            assert!((a - t).abs() < 0.3, "tilt {t}: measured {a}");
        }
        assert!(measure_level(&img, c).abs() < 0.15);
    }

    #[test]
    fn choke_expands_and_shrinks() {
        let c = [0.1, 0.1, 0.9, 0.9];
        let e = choke(c, 1000, 1000, 5.0);
        assert!(e[0] < 0.1 && e[2] > 0.9);
        let s = choke(c, 1000, 1000, -5.0);
        assert!(s[0] > 0.1 && s[2] < 0.9);
    }

    #[test]
    fn blank_image_is_whole() {
        let img = Rgb32f {
            width: 100,
            height: 80,
            data: vec![[0.5; 3]; 8000],
        };
        let d = detect_frame(&img, None, false);
        assert_eq!(d.crop_frac, [0.0, 0.0, 1.0, 1.0]);
    }
}
