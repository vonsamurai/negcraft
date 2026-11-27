//! Sprocket light: the sprocket holes of a full-bleed strip scan show the bare backlight (no film in
//! the way), so they measure the illuminant directly. Found as the brightest compact blobs in the two
//! outer bands across the strip, repeating at a steady pitch along it (holes a holder cuts across
//! the strip count). Sampled as the per-channel median of each hole's eroded interior (of a cut
//! hole: its open part), without clipped pixels. The film between the holes in
//! those bands is bare film base (the rebate), sampled the same way.
//!
//! Without holes, light leaking past the film in a holder measures the illuminant as well, but only
//! where it lies outside the film: beside a straight film edge with film base beyond it
//! ([`leak_light`], status "leak"). Brightness alone does not tell bare light from clear rebate.

use crate::stats::percentile_mut;
use lightcraft_raster::Rgb32f;
use serde::{Deserialize, Serialize};

/// A pixel with any channel at or above this (of white = 1) is clipped.
pub const CLIP: f32 = 0.98;
/// Below this confidence the measurement is not used.
pub const MIN_CONFIDENCE: f64 = 0.5;

/// What the sprocket holes say about the light.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SprocketLight {
    /// Bare backlight (linear, scan values), median of the unclipped hole interiors.
    pub backlight_rgb: Option<[f64; 3]>,
    /// Film base between the holes (linear, scan values), when it could be sampled.
    pub rebate_rgb: Option<[f64; 3]>,
    /// Holes found (after the shape, band and pitch checks).
    pub holes: usize,
    /// Share of the hole interiors that is clipped (0..1).
    pub clipped_share: f64,
    /// 0..1: hole count and pitch regularity; [`MIN_CONFIDENCE`] or more is usable.
    pub confidence: f64,
    /// "ok", "none" (no holes found), "clipped" (holes blown out), "covered" (holes found, but film
    /// is brighter than them: no bare light shows), "low-confidence", or "leak": no holes, but light
    /// leaking past the film's edge (between the film and the holder) measures the light. A leak
    /// has no hole layout (`geometry`) and no `rebate_rgb`.
    pub status: String,
    /// Where the holes are, whenever holes were found (also when clipped or low-confidence).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geometry: Option<HoleGeometry>,
}

/// Sprocket-hole layout of a strip scan, in fractions of the scan.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HoleGeometry {
    /// The strip runs along x (holes in top and bottom bands); else along y.
    pub horizontal: bool,
    /// Across extent of each hole row found, [start, end] as fractions of the across dimension
    /// (one or two rows, sorted).
    pub bands: Vec<[f64; 2]>,
    /// Median hole size across the strip, fraction of the across dimension.
    pub hole_across: f64,
    /// Median hole pitch along the strip, fraction of the along dimension (135: 8 per frame).
    pub pitch: f64,
}

impl SprocketLight {
    /// The backlight when it can serve as the white balance.
    pub fn usable(&self) -> Option<[f64; 3]> {
        (self.status == "ok" || self.status == "leak")
            .then_some(self.backlight_rgb)
            .flatten()
    }

    /// The hole layout when the holes are trusted (found with confidence, clipped or not).
    pub fn holes(&self) -> Option<&HoleGeometry> {
        self.geometry
            .as_ref()
            .filter(|_| self.status != "none" && self.confidence >= MIN_CONFIDENCE)
    }
}

struct Blob {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    area: usize,
}

/// Find the sprocket holes and sample the backlight. `img` is the linear scan (full resolution).
pub fn measure(img: &Rgb32f) -> SprocketLight {
    let none = |status: &str| SprocketLight {
        status: status.into(),
        ..Default::default()
    };
    let (w0, h0) = (img.width, img.height);
    if w0 < 64 || h0 < 64 {
        return none("none");
    }
    // working copy: box-downscaled luminance, long side ~1200
    let f = w0.max(h0).div_ceil(1200).max(1);
    let (w, h) = (w0 / f, h0 / f);
    let lum: Vec<f32> = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let mut acc = 0f32;
            for yy in y * f..(y + 1) * f {
                for xx in x * f..(x + 1) * f {
                    let p = img.data[yy * w0 + xx];
                    // the darkest channel: a hole is bright in all three (orange base is not)
                    acc += p[0].min(p[1]).min(p[2]);
                }
            }
            acc / (f * f) as f32
        })
        .collect();
    let mut tmp = lum.clone();
    let top = percentile_mut(&mut tmp, 99.8).unwrap_or(0.0) as f32;
    if top <= 0.02 {
        return none("none");
    }
    // holes: within 12 % of the brightest light (film base, even clear B&W base, is darker)
    let thr = top * 0.88;
    let mask: Vec<bool> = lum.iter().map(|&v| v >= thr).collect();
    let blobs = components(&mask, w, h);
    if std::env::var_os("NEGCRAFT_DEBUG_SPROCKET").is_some() {
        let mut big: Vec<&Blob> = blobs.iter().filter(|b| b.area >= 20).collect();
        big.sort_by_key(|b| std::cmp::Reverse(b.area));
        eprintln!(
            "sprocket: {w}x{h} top {top:.3} thr {thr:.3} blobs {}",
            blobs.len()
        );
        for b in big.iter().take(12) {
            eprintln!(
                "  blob [{},{},{},{}] area {}",
                b.x0, b.y0, b.x1, b.y1, b.area
            );
        }
    }
    // a hole is bare light in film: clearly brighter than the ring of film around it (a piece of a
    // bright band, e.g. clear rebate along a holder's edge, is not: its ring is as bright)
    let stands_out = |b: &Blob| {
        let (bw, bh) = (b.x1 - b.x0, b.y1 - b.y0);
        let m = (bw.min(bh) / 2).max(2);
        let (rx0, ry0) = (b.x0.saturating_sub(m), b.y0.saturating_sub(m));
        let (rx1, ry1) = ((b.x1 + m).min(w), (b.y1 + m).min(h));
        let mut inside = vec![];
        let mut ring = vec![];
        for y in ry0..ry1 {
            for x in rx0..rx1 {
                let v = lum[y * w + x];
                if x >= b.x0 && x < b.x1 && y >= b.y0 && y < b.y1 {
                    if mask[y * w + x] {
                        inside.push(v);
                    }
                } else {
                    ring.push(v);
                }
            }
        }
        match (
            percentile_mut(&mut inside, 50.0),
            percentile_mut(&mut ring, 50.0),
        ) {
            (Some(i), Some(r)) => r <= 0.85 * i,
            _ => false,
        }
    };
    // the holes, their layout and pitch fits: whole holes first (or ones a holder cuts a little);
    // only when none are found, holes a holder cuts across most of their size
    type Found<'a> = (Vec<&'a Blob>, bool, usize, usize, Vec<[f64; 2]>, Vec<f64>);
    let find = |allow_cut: bool| -> Option<Found> {
        // horizontal strip: holes in the top and bottom bands; vertical: left and right
        let mut best: Option<(Vec<&Blob>, bool)> = None;
        for horizontal in [true, false] {
            let (across, along) = if horizontal { (h, w) } else { (w, h) };
            let holes: Vec<&Blob> = blobs
                .iter()
                .filter(|b| {
                    let (bw, bh) = (b.x1 - b.x0, b.y1 - b.y0);
                    let (sa, sl) = if horizontal { (bh, bw) } else { (bw, bh) };
                    let c = if horizontal {
                        (b.y0 + b.y1) as f64 / 2.0
                    } else {
                        (b.x0 + b.x1) as f64 / 2.0
                    };
                    let c = c / across as f64;
                    let fill = b.area as f64 / (bw * bh).max(1) as f64;
                    let a = across as f64;
                    // 135 holes (KS): 1.98 mm along the film x 2.79 mm across (ratio 0.71); a holder can
                    // hide part of each hole across the strip (ratio up to ~2), the pitch check below
                    // still holds. `allow_cut`: most of it (down to a sixth shows, ratio up to 6, e.g.
                    // the autumn ARW sample)
                    let (min_a, max_ratio) = if allow_cut {
                        (0.006, 6.0)
                    } else {
                        (0.015, 2.0)
                    };
                    (min_a * a..=0.15 * a).contains(&(sa as f64))
                        && (0.01 * a..=0.15 * a).contains(&(sl as f64))
                        && (0.45..=max_ratio).contains(&(sl as f64 / sa.max(1) as f64))
                        && fill >= 0.6
                        && !(0.25..=0.75).contains(&c)
                        && sl < along / 3
                        && stands_out(b)
                })
                .collect();
            if best.as_ref().is_none_or(|b| holes.len() > b.0.len()) {
                best = Some((holes, horizontal));
            }
        }
        let (holes, horizontal) = best?;
        // pitch: in each band, the spacings along the strip should be steady
        let along_c = |b: &Blob| {
            if horizontal {
                (b.x0 + b.x1) as f64 / 2.0
            } else {
                (b.y0 + b.y1) as f64 / 2.0
            }
        };
        let across_len = if horizontal { h } else { w } as f64;
        let across_c = |b: &Blob| {
            let c = if horizontal {
                (b.y0 + b.y1) as f64 / 2.0
            } else {
                (b.x0 + b.x1) as f64 / 2.0
            };
            c / across_len
        };
        let (mut fits, mut gaps) = (0usize, 0usize);
        let mut kept: Vec<&Blob> = vec![];
        let mut bands: Vec<[f64; 2]> = vec![];
        let mut pitches: Vec<f64> = vec![];
        for band in [0, 1] {
            let mut b: Vec<&Blob> = holes
                .iter()
                .copied()
                .filter(|x| (across_c(x) > 0.5) == (band == 1))
                .collect();
            // holes a holder cuts are slivers, as light leaking along a holder's window edge is:
            // four or more, all of one length along the strip (punched holes are)
            if b.len() < if allow_cut { 4 } else { 3 } {
                continue;
            }
            b.sort_by(|p, q| along_c(p).total_cmp(&along_c(q)));
            let sp: Vec<f64> = b
                .windows(2)
                .map(|p| along_c(p[1]) - along_c(p[0]))
                .collect();
            let mut sorted = sp.clone();
            sorted.sort_by(f64::total_cmp);
            let med = sorted[sorted.len() / 2];
            // 135 pitch 4.75 mm against a 1.98 mm hole: the pitch is ~2.4 hole lengths
            let mut lens: Vec<f64> = b
                .iter()
                .map(|x| if horizontal { x.x1 - x.x0 } else { x.y1 - x.y0 } as f64)
                .collect();
            lens.sort_by(f64::total_cmp);
            let hole_len = lens[lens.len() / 2];
            if allow_cut && lens[lens.len() - 1] > 1.15 * lens[0] {
                continue;
            }
            if med <= 0.0 || !(1.8..=3.2).contains(&(med / hole_len.max(1.0))) {
                continue;
            }
            for s in &sp {
                gaps += 1;
                // a steady pitch; a missing hole (twice the pitch) still fits
                let r = s / med;
                if (r - 1.0).abs() < 0.2 || (r - 2.0).abs() < 0.2 {
                    fits += 1;
                }
            }
            let across_ext = |x: &Blob| {
                if horizontal {
                    (x.y0 as f64, x.y1 as f64)
                } else {
                    (x.x0 as f64, x.x1 as f64)
                }
            };
            bands.push([
                b.iter().map(|x| across_ext(x).0).fold(f64::MAX, f64::min) / across_len,
                b.iter().map(|x| across_ext(x).1).fold(0.0, f64::max) / across_len,
            ]);
            pitches.push(med);
            kept.extend(b);
        }
        if kept.len() < 3 || gaps == 0 {
            return None;
        }
        Some((kept, horizontal, fits, gaps, bands, pitches))
    };
    let (strict, cut_pass) = match find(false) {
        Some(f) => (Some(f), false),
        None => (find(true), true),
    };
    let Some((kept, horizontal, fits, gaps, bands, mut pitches)) = strict else {
        return leak_light(img, f, w, h, &lum).unwrap_or_else(|| none("none"));
    };
    let across_len = if horizontal { h } else { w } as f64;
    let regular = fits as f64 / gaps as f64;
    // (across, along) size of a hole, working pixels
    let sizes = |b: &Blob| {
        let (bw, bh) = ((b.x1 - b.x0) as f64, (b.y1 - b.y0) as f64);
        if horizontal { (bh, bw) } else { (bw, bh) }
    };
    // a hole the holder cuts across the strip (less than about half of it shows)
    let cut = |b: &Blob| {
        let (sa, sl) = sizes(b);
        sl > 2.0 * sa || sa < 0.015 * across_len
    };
    // a cut hole's size across is the whole hole's, from its length along (KS 2.79 / 1.98 mm)
    let mut across_sizes: Vec<f64> = kept
        .iter()
        .map(|b| {
            let (sa, sl) = sizes(b);
            if cut(b) { sl * 2.79 / 1.98 } else { sa }
        })
        .collect();
    across_sizes.sort_by(f64::total_cmp);
    pitches.sort_by(f64::total_cmp);
    let along_len = if horizontal { w } else { h } as f64;
    let geometry = HoleGeometry {
        horizontal,
        bands,
        hole_across: across_sizes[across_sizes.len() / 2] / across_len,
        pitch: pitches[pitches.len() / 2] / along_len,
    };
    let confidence = (kept.len() as f64 / 6.0).min(1.0) * regular;
    // sample the eroded interiors at full resolution; a cut hole is shaded by the holder's edge
    // across most of what shows (the light ramps up to the open part), so only its open part: the
    // pixels within 10 % of its brightest (the 98th percentile of the darkest channel)
    let mut px: [Vec<f32>; 3] = [vec![], vec![], vec![]];
    let (mut n, mut clipped) = (0usize, 0usize);
    for b in &kept {
        let (bw, bh) = (b.x1 - b.x0, b.y1 - b.y0);
        let (ex, ey) = (bw / 4, bh / 4);
        let (xs, ys) = if cut(b) {
            // along: eroded; across: the whole visible part (the open part lies at its edge)
            if horizontal {
                (
                    (b.x0 + ex) * f..(b.x1 - ex) * f,
                    b.y0 * f..(b.y1 * f).min(h0),
                )
            } else {
                (
                    b.x0 * f..(b.x1 * f).min(w0),
                    (b.y0 + ey) * f..(b.y1 - ey) * f,
                )
            }
        } else {
            (
                (b.x0 + ex) * f..(b.x1 - ex) * f,
                (b.y0 + ey) * f..(b.y1 - ey) * f,
            )
        };
        let floor = if cut(b) {
            let mut d: Vec<f32> = ys
                .clone()
                .flat_map(|y| xs.clone().map(move |x| (x, y)))
                .map(|(x, y)| {
                    let p = img.data[y * w0 + x];
                    p[0].min(p[1]).min(p[2])
                })
                .collect();
            0.9 * percentile_mut(&mut d, 98.0).unwrap_or(0.0) as f32
        } else {
            f32::MIN
        };
        for y in ys {
            for x in xs.clone() {
                let p = img.data[y * w0 + x];
                if p[0].min(p[1]).min(p[2]) < floor {
                    continue;
                }
                n += 1;
                if p.iter().any(|&v| v >= CLIP) {
                    clipped += 1;
                    continue;
                }
                for c in 0..3 {
                    px[c].push(p[c]);
                }
            }
        }
    }
    let clipped_share = clipped as f64 / n.max(1) as f64;
    let backlight_rgb = (px[0].len() >= 50)
        .then(|| [0, 1, 2].map(|c| percentile_mut(&mut px[c], 50.0).unwrap_or(0.0)));
    // the film between the holes must be film: darker than the light in every channel, but not
    // opaque (a holder's mask between the holes is not rebate)
    // (not beside cut holes: the holder's lip shades the film between them as it shades the holes)
    let open: Vec<&Blob> = kept.iter().copied().filter(|b| !cut(b)).collect();
    let rebate_rgb = sample_rebate(img, f, &open, horizontal, w, h).filter(|r| {
        backlight_rgb.is_some_and(|b| {
            (0..3).all(|c| r[c] < b[c])
                && crate::luma(r.map(|v| v as f32)) >= 0.05 * crate::luma(b.map(|v| v as f32))
        })
    });
    // bare light is the brightest thing in the scan: film brighter than the "holes" in any channel
    // means they are not open (e.g. holes covered by a translucent mask)
    let film_brighter = backlight_rgb.is_some_and(|bl| {
        let mut ch: [Vec<f32>; 3] = [vec![], vec![], vec![]];
        for y in 0..h {
            for x in 0..w {
                if kept
                    .iter()
                    .any(|b| x + 2 >= b.x0 && x < b.x1 + 2 && y + 2 >= b.y0 && y < b.y1 + 2)
                {
                    continue;
                }
                let p = img.data[(y * f + f / 2) * w0 + x * f + f / 2];
                if p.iter().any(|&v| v >= CLIP) {
                    continue;
                }
                for c in 0..3 {
                    ch[c].push(p[c]);
                }
            }
        }
        (0..3).any(|c| percentile_mut(&mut ch[c], 99.5).is_some_and(|v| v > 1.02 * bl[c]))
    });
    if film_brighter && clipped_share <= 0.5 {
        // slivers that are not the brightest light are not holes a holder cuts
        if cut_pass {
            return leak_light(img, f, w, h, &lum).unwrap_or_else(|| none("none"));
        }
        return SprocketLight {
            holes: kept.len(),
            confidence,
            status: "covered".into(),
            ..Default::default()
        };
    }
    let status = if clipped_share > 0.5 || backlight_rgb.is_none() {
        "clipped"
    } else if confidence < MIN_CONFIDENCE {
        "low-confidence"
    } else {
        "ok"
    };
    SprocketLight {
        // clipped holes do not measure the light: no value rather than a misleading one
        backlight_rgb: if status == "clipped" {
            None
        } else {
            backlight_rgb
        },
        rebate_rgb,
        holes: kept.len(),
        clipped_share,
        confidence,
        status: status.into(),
        geometry: Some(geometry),
    }
}

/// A straight piece of the light's boundary with film base beyond it: (line, first light pixel on
/// that line) in working pixels, lines being rows (`dir` 0, 1) or columns (2, 3).
struct FilmEdge {
    dir: usize,
    pts: Vec<(usize, usize)>,
}

/// Film base passes this share of the light at most, in its darkest channel (clear 135 B&W base
/// ~0.5, C-41 base ~0.2 in blue). Above it the "film" may be the light itself, falling off.
const LEAK_BASE_MAX: f32 = 0.85;
/// ... and this share at least: darker is a holder (or a slide's rebate, which cannot be told from
/// one). The densest base on the test strips passes 0.08 (DSC_0270), a holder under 0.02.
const LEAK_BASE_MIN: f32 = 0.05;

/// No holes: light leaking past the film in a holder, accepted when it is the light source itself.
/// Clear film rebate seen through a holder's slot
/// is as bright and as even as bare light, so brightness cannot tell them apart (D67); the place
/// can. Light counts only where it lies outside the film:
///
/// 1. beside a film edge: a straight boundary of the light, at least 15 % of the scan's short side
///    long, with a band of film base beyond it (darker than the light by a steady share along the
///    edge, flat across, not opaque). A band: within a tenth of the short side the scan turns
///    darker than it (the image, or a holder over the holes); an evenly exposed frame beside its
///    clear rebate goes on;
/// 2. on the far side of that edge from the film: from the edge outward the scan holds light, then
///    the holder or the scan's end, not film again (a sprocket hole or a clear patch of the image
///    has film on both sides). Up to 6 pixels a line that are neither count as blur, and a tenth
///    of the lines may have more;
/// 3. with that base the brightest film in the scan: an image area beside clear rebate is not the
///    base, and other parts of the image are brighter than it. Real film base varies, so film up to
///    25 % brighter than the band is let through, and so is the brightest 0.1 % of the scan;
/// 4. deep enough to reach its level: three working pixels within 5 %. A thinner sliver is shaded
///    by the holder's edge and reads low (DSC_0257's, with its holes hidden: 12 % under them).
///
/// The light must be even: where it falls off by more than 12 % it counts as film (rules 2, 3).
/// Sampled as cut holes are (the open part, unclipped; none when over half of it is clipped). No
/// hole layout and no rebate.
///
/// What these rules cannot tell from a leak: clear rebate beside an even image band at most a
/// tenth of the short side deep, with nothing in the frame over 25 % brighter than that band (but
/// for 0.1 % of the scan), and the holder (or dense image under 5 % of the rebate) on the rebate's
/// other side.
fn leak_light(img: &Rgb32f, f: usize, w: usize, h: usize, lum: &[f32]) -> Option<SprocketLight> {
    let debug = std::env::var_os("NEGCRAFT_DEBUG_SPROCKET").is_some();
    // the light: within 12 % of the brightest, as for the holes, but a leak can be a sliver far
    // smaller than a row of holes: the brightest 0.03 % of the scan sets the level
    let top = percentile_mut(&mut lum.to_vec(), 99.97).unwrap_or(0.0) as f32;
    let mask: Vec<bool> = lum.iter().map(|&v| v >= 0.88 * top).collect();
    let mask = &mask[..];
    let (w0, short) = (img.width, w.min(h));
    let min_len = (0.15 * short as f64) as usize;
    // the band of film read beyond an edge: past the edge's blur, 1 % of the short side deep
    let (guard, depth) = (2usize, ((0.01 * short as f64) as usize).max(4));
    // (line, position) to an index: rows for edges with film left / right, columns for above / below
    let at = |dir: usize, t: usize, s: usize| if dir < 2 { t * w + s } else { s * w + t };
    let dims = |dir: usize| if dir < 2 { (h, w) } else { (w, h) };
    // the light lies at rising positions (film before the edge) or falling ones
    let rising = |dir: usize| dir.is_multiple_of(2);
    // the film band beyond the edge at (t, s) into `out`, nearest first; false off the scan or
    // when light shows in it
    let band = |dir: usize, t: usize, s: usize, out: &mut Vec<f32>| -> bool {
        let n_s = dims(dir).1;
        out.clear();
        for k in guard + 1..=guard + depth {
            let p = if rising(dir) {
                s.checked_sub(k)
            } else {
                (s + k < n_s).then_some(s + k)
            };
            match p.map(|p| at(dir, t, p)) {
                Some(i) if !mask[i] => out.push(lum[i]),
                _ => return false,
            }
        }
        true
    };
    // the light's run from the edge outward: its length, counted up to `most`
    let run = |dir: usize, t: usize, s: usize, most: usize| -> usize {
        let n_s = dims(dir).1;
        let mut k = 0;
        while k < most
            && (if rising(dir) { s + k < n_s } else { k <= s })
            && mask[at(dir, t, if rising(dir) { s + k } else { s - k })]
        {
            k += 1;
        }
        k
    };
    let median = |v: &mut [f32]| percentile_mut(v, 50.0).unwrap_or(0.0) as f32;
    let mut edges: Vec<FilmEdge> = vec![];
    let (mut b, mut l): (Vec<f32>, Vec<f32>) = (vec![], vec![]);
    for dir in 0..4 {
        let (n_t, n_s) = dims(dir);
        // edges growing line by line: per position, the edge that ended there and on which line
        let mut open: Vec<Option<(usize, usize)>> = vec![None; n_s];
        let mut chains: Vec<Vec<(usize, usize)>> = vec![];
        for t in 0..n_t {
            for s in 0..n_s {
                let film = if rising(dir) {
                    s.checked_sub(1)
                } else {
                    (s + 1 < n_s).then_some(s + 1)
                };
                let Some(film) = film else { continue };
                if !mask[at(dir, t, s)] || mask[at(dir, t, film)] {
                    continue;
                }
                // film base beyond: a share of the light on this line
                if !band(dir, t, s, &mut b) {
                    continue;
                }
                l.clear();
                l.extend(
                    (0..run(dir, t, s, depth))
                        .map(|j| lum[at(dir, t, if rising(dir) { s + j } else { s - j })]),
                );
                let r = median(&mut b) / median(&mut l).max(1e-6);
                if !(LEAK_BASE_MIN..=LEAK_BASE_MAX).contains(&r) {
                    continue;
                }
                // continues an edge that ended within a pixel, up to two lines back
                let prev = [s, s.wrapping_sub(1), s + 1]
                    .into_iter()
                    .filter(|&p| p < n_s)
                    .find_map(|p| {
                        // the edge's tip, not a place it has moved on from
                        open[p].filter(|&(c, lt)| {
                            lt < t && lt + 3 >= t && chains[c].last() == Some(&(lt, p))
                        })
                    });
                let c = match prev {
                    Some((c, _)) => c,
                    None => {
                        chains.push(vec![]);
                        chains.len() - 1
                    }
                };
                chains[c].push((t, s));
                open[s] = Some((c, t));
            }
        }
        edges.extend(
            chains
                .into_iter()
                .filter(|p| p.len() >= min_len)
                .map(|pts| FilmEdge { dir, pts }),
        );
    }
    if edges.is_empty() {
        return None;
    }
    let centre = |i: usize| img.data[((i / w) * f + f / 2) * w0 + (i % w) * f + f / 2];
    // rule 3: the brightest film in the scan, away from the light (4 working pixels: its blur);
    // worked out for the first edge that passes the other rules. From working-pixel means: the
    // noise of single pixels would lift a high percentile over the base's median
    let brightest_film = || {
        let mut near = mask.to_vec();
        for _ in 0..4 {
            let m = near.clone();
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    near[i] = m[i]
                        || (x > 0 && m[i - 1])
                        || (x + 1 < w && m[i + 1])
                        || (y > 0 && m[i - w])
                        || (y + 1 < h && m[i + w]);
                }
            }
        }
        let mut film: [Vec<f32>; 3] = [vec![], vec![], vec![]];
        for i in (0..w * h).filter(|&i| !near[i]) {
            let (x, y) = (i % w, i / w);
            let mut acc = [0f32; 3];
            for yy in y * f..(y + 1) * f {
                for p in &img.data[yy * w0 + x * f..yy * w0 + (x + 1) * f] {
                    for c in 0..3 {
                        acc[c] += p[c];
                    }
                }
            }
            for c in 0..3 {
                film[c].push(acc[c] / (f * f) as f32);
            }
        }
        [0, 1, 2].map(|c| percentile_mut(&mut film[c], 99.9).unwrap_or(0.0))
    };
    let mut film_top: Option<[f64; 3]> = None;
    let mut px: [Vec<f32>; 3] = [vec![], vec![], vec![]];
    let mut dark: Vec<f32> = vec![];
    let mut base: [Vec<f32>; 3] = [vec![], vec![], vec![]];
    let mut length = 0usize;
    for e in &edges {
        let (dir, n) = (e.dir, e.pts.len());
        let n_s = dims(dir).1;
        // straight: a line fits it within 1.5 pixels, tilted 0.06 (3.4 degrees) at most
        let (mt, ms) = e.pts.iter().fold((0.0, 0.0), |a, p| {
            (a.0 + p.0 as f64 / n as f64, a.1 + p.1 as f64 / n as f64)
        });
        let (stt, sts) = e.pts.iter().fold((0.0, 0.0), |a, p| {
            let dt = p.0 as f64 - mt;
            (a.0 + dt * dt, a.1 + dt * (p.1 as f64 - ms))
        });
        let slope = sts / stt.max(1e-9);
        let mut res: Vec<f32> = e
            .pts
            .iter()
            .map(|p| (p.1 as f64 - ms - slope * (p.0 as f64 - mt)).abs() as f32)
            .collect();
        let bend = percentile_mut(&mut res, 90.0).unwrap_or(0.0);
        // rule 1: the film's share of the light, steady along the edge and flat across the band
        // (its halves alike, and no pixel of it far from the others)
        let (mut share, mut across, mut uneven) = (vec![], vec![], vec![]);
        // ... a band, not an area: lines where the scan turns darker than it within `reach` of
        // the edge
        let reach = (short / 10).max(guard + depth + 3);
        let mut banded = 0usize;
        // rule 2: lines whose far side holds film again
        let mut enclosed = 0usize;
        // rule 4: lines where the light reaches its level (three pixels within 5 %)
        let mut level_lines = 0usize;
        for &(t, s) in &e.pts {
            band(dir, t, s, &mut b);
            let k = run(dir, t, s, usize::MAX);
            l.clear();
            l.extend(
                (0..k.min(depth)).map(|j| lum[at(dir, t, if rising(dir) { s + j } else { s - j })]),
            );
            l.sort_by(|a, b| b.total_cmp(a));
            if l.len() >= 3 && l[2] >= 0.95 * l[0] {
                level_lines += 1;
            }
            let half = b.len() / 2;
            let (mut near_b, mut far_b) = (b[..half].to_vec(), b[half..].to_vec());
            across.push(median(&mut near_b) / median(&mut far_b).max(1e-6));
            let (lo, hi) = b
                .iter()
                .fold((f32::MAX, f32::MIN), |a, &v| (a.0.min(v), a.1.max(v)));
            let bm = median(&mut b);
            uneven.push((hi - lo) / bm.max(1e-6));
            let lm = median(&mut l);
            share.push(bm / lm.max(1e-6));
            let past = (guard + depth + 1..=reach)
                .filter_map(|k| {
                    if rising(dir) {
                        s.checked_sub(k)
                    } else {
                        (s + k < n_s).then_some(s + k)
                    }
                })
                .filter(|&p| lum[at(dir, t, p)] < 0.8 * bm)
                .count();
            if past >= 3 {
                banded += 1;
            }
            // past the light's run, to the end of the scan: light, or the holder (under a third
            // of the film base and under the least share a film base passes); the rest is film,
            // but for six pixels of blur where the light ends
            let holder = (0.35 * bm).min(LEAK_BASE_MIN * lm);
            let beyond: Vec<usize> = if rising(dir) {
                (s + k..n_s).collect()
            } else {
                (0..(s + 1).saturating_sub(k)).rev().collect()
            };
            let filmlike = beyond
                .iter()
                .filter(|&&p| {
                    let i = at(dir, t, p);
                    !mask[i] && lum[i] >= holder
                })
                .count();
            if filmlike > 6 {
                enclosed += 1;
            }
        }
        let spread = (percentile_mut(&mut share.clone(), 90.0).unwrap_or(0.0)
            - percentile_mut(&mut share.clone(), 10.0).unwrap_or(0.0)) as f32;
        let (share50, across50, uneven50) =
            (median(&mut share), median(&mut across), median(&mut uneven));
        // the base beyond this edge, per channel
        let mut b_rgb: [Vec<f32>; 3] = [vec![], vec![], vec![]];
        for &(t, s) in &e.pts {
            for k in guard + 1..=guard + depth {
                let p = centre(at(dir, t, if rising(dir) { s - k } else { s + k }));
                for c in 0..3 {
                    b_rgb[c].push(p[c]);
                }
            }
        }
        let b50 = [0, 1, 2].map(|c| percentile_mut(&mut b_rgb[c], 50.0).unwrap_or(0.0));
        let ok = slope.abs() <= 0.06
            && bend <= 1.5
            && spread <= 0.2 * share50
            && (0.93..=1.07).contains(&across50)
            && uneven50 <= 0.15
            && banded * 2 >= n
            && enclosed * 10 <= n
            && level_lines * 2 >= n
            && {
                let top = *film_top.get_or_insert_with(brightest_film);
                (0..3).all(|c| top[c] <= 1.25 * b50[c])
            };
        if debug {
            let (t0, s0) = e.pts[0];
            eprintln!(
                "  leak edge dir {dir} from ({t0},{s0}) len {n}: slope {slope:.3} bend {bend:.2} share {share50:.3} spread {spread:.3} across {across50:.3} uneven {uneven50:.3} banded {banded} enclosed {enclosed} level {level_lines} base {b50:.3?} film top {film_top:.3?} {}",
                if ok { "accepted" } else { "rejected" }
            );
        }
        if !ok {
            continue;
        }
        length += n;
        for c in 0..3 {
            base[c].push(b50[c] as f32);
        }
        // the light beside the edge, at full resolution: up to a tenth of the short side deep
        for &(t, s) in &e.pts {
            for j in 0..run(dir, t, s, (short / 10).max(depth)) {
                let i = at(dir, t, if rising(dir) { s + j } else { s - j });
                let (x, y) = (i % w, i / w);
                for yy in y * f..(y + 1) * f {
                    for xx in x * f..(x + 1) * f {
                        let p = img.data[yy * w0 + xx];
                        dark.push(p[0].min(p[1]).min(p[2]));
                        for c in 0..3 {
                            px[c].push(p[c]);
                        }
                    }
                }
            }
        }
    }
    if length == 0 {
        return None;
    }
    // the open part: within 10 % of the brightest (the 98th percentile of the darkest channel)
    let floor = 0.9 * percentile_mut(&mut dark.clone(), 98.0).unwrap_or(0.0) as f32;
    let (mut n, mut clipped) = (0usize, 0usize);
    let mut open: [Vec<f32>; 3] = [vec![], vec![], vec![]];
    for i in (0..dark.len()).filter(|&i| dark[i] >= floor) {
        n += 1;
        if (0..3).any(|c| px[c][i] >= CLIP) {
            clipped += 1;
            continue;
        }
        for c in 0..3 {
            open[c].push(px[c][i]);
        }
    }
    if open[0].len() < 50 || clipped * 2 > n {
        return None;
    }
    let light = [0, 1, 2].map(|c| percentile_mut(&mut open[c], 50.0).unwrap_or(0.0));
    // the film base beside it passes less than the light in every channel (a channel that is not
    // a number measures nothing)
    let film_base = [0, 1, 2].map(|c| percentile_mut(&mut base[c], 50.0).unwrap_or(0.0));
    if (0..3).any(|c| !light[c].is_finite() || film_base[c] >= light[c]) {
        return None;
    }
    Some(SprocketLight {
        backlight_rgb: Some(light),
        rebate_rgb: None,
        holes: 0,
        clipped_share: clipped as f64 / n.max(1) as f64,
        // one edge of the least length is the least evidence ([`MIN_CONFIDENCE`])
        confidence: (length as f64 / (2 * min_len).max(1) as f64).min(1.0),
        status: "leak".into(),
        geometry: None,
    })
}

/// Film base between the holes: the band rows (or columns) the holes span, away from the holes.
fn sample_rebate(
    img: &Rgb32f,
    f: usize,
    holes: &[&Blob],
    horizontal: bool,
    w: usize,
    h: usize,
) -> Option<[f64; 3]> {
    let w0 = img.width;
    let mut px: [Vec<f32>; 3] = [vec![], vec![], vec![]];
    let near_hole = |x: usize, y: usize| {
        holes.iter().any(|b| {
            let (mx, my) = ((b.x1 - b.x0) / 2 + 1, (b.y1 - b.y0) / 2 + 1);
            x + mx >= b.x0 && x < b.x1 + mx && y + my >= b.y0 && y < b.y1 + my
        })
    };
    for b in holes {
        // the middle of the hole's band, across the strip
        let (a0, a1) = if horizontal {
            (b.y0 + (b.y1 - b.y0) / 4, b.y1 - (b.y1 - b.y0) / 4)
        } else {
            (b.x0 + (b.x1 - b.x0) / 4, b.x1 - (b.x1 - b.x0) / 4)
        };
        let along = if horizontal { w } else { h };
        for t in 0..along {
            for a in a0..a1 {
                let (x, y) = if horizontal { (t, a) } else { (a, t) };
                if near_hole(x, y) {
                    continue;
                }
                let p = img.data[(y * f + f / 2) * w0 + x * f + f / 2];
                if p.iter().any(|&v| v >= CLIP) {
                    continue;
                }
                for c in 0..3 {
                    px[c].push(p[c]);
                }
            }
        }
    }
    (px[0].len() >= 50).then(|| [0, 1, 2].map(|c| percentile_mut(&mut px[c], 50.0).unwrap_or(0.0)))
}

/// 4-connected components of a mask (iterative flood fill).
fn components(mask: &[bool], w: usize, h: usize) -> Vec<Blob> {
    let mut seen = vec![false; w * h];
    let mut out = vec![];
    let mut stack = vec![];
    for i in 0..w * h {
        if !mask[i] || seen[i] {
            continue;
        }
        let mut b = Blob {
            x0: usize::MAX,
            y0: usize::MAX,
            x1: 0,
            y1: 0,
            area: 0,
        };
        seen[i] = true;
        stack.push(i);
        while let Some(j) = stack.pop() {
            let (x, y) = (j % w, j / w);
            b.x0 = b.x0.min(x);
            b.y0 = b.y0.min(y);
            b.x1 = b.x1.max(x + 1);
            b.y1 = b.y1.max(y + 1);
            b.area += 1;
            let mut push = |k: usize| {
                if mask[k] && !seen[k] {
                    seen[k] = true;
                    stack.push(k);
                }
            };
            if x > 0 {
                push(j - 1);
            }
            if x + 1 < w {
                push(j + 1);
            }
            if y > 0 {
                push(j - w);
            }
            if y + 1 < h {
                push(j + w);
            }
        }
        out.push(b);
    }
    out
}
