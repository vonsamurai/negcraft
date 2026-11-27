//! `crop: sprockets` (D57): the full film width around the detected photo, holes and edge print
//! included. Across the strip it runs to the outer film edges (the holder or light table beyond is
//! cut off); along it, one frame bounded at the middle of the gaps to the next frames (135: a frame
//! advance is 8 perforations), or at the holder window when a mask comes first.

use crate::sprocket::HoleGeometry;
use crate::stats::percentile_mut;
use lightcraft_raster::Rgb32f;

/// Film-crop result.
#[derive(Clone, Debug, PartialEq)]
pub struct FilmCrop {
    /// [left, top, right, bottom] fractions of the image.
    pub crop_frac: [f64; 4],
    /// The crop was placed from the sprocket holes (else from the film edges / holder window).
    pub from_holes: bool,
}

/// A holder mask is opaque: this much darker than the film base (the densest film edge fog on
/// the HP5 test strips is ~0.07 of the rebate, the holder ~0.02).
const HOLDER: f32 = 0.05;

/// The strip in (along, across) coordinates.
struct Strip<'a> {
    img: &'a Rgb32f,
    horizontal: bool,
}

impl Strip<'_> {
    fn along_len(&self) -> usize {
        if self.horizontal {
            self.img.width
        } else {
            self.img.height
        }
    }
    fn across_len(&self) -> usize {
        if self.horizontal {
            self.img.height
        } else {
            self.img.width
        }
    }
    fn lum(&self, u: usize, v: usize) -> f32 {
        let (x, y) = if self.horizontal { (u, v) } else { (v, u) };
        let p = self.img.data[y * self.img.width + x];
        (p[0] + p[1] + p[2]) / 3.0
    }
    /// Median brightness of the across-line `v` over `u0..u1` (about 400 samples).
    fn line(&self, v: usize, u0: usize, u1: usize) -> f32 {
        let step = ((u1 - u0) / 400).max(1);
        let mut s: Vec<f32> = (u0..u1).step_by(step).map(|u| self.lum(u, v)).collect();
        percentile_mut(&mut s, 50.0).unwrap_or(0.0) as f32
    }
    /// Median brightness of the along-line `u` over `v0..v1`.
    fn column(&self, u: usize, v0: usize, v1: usize) -> f32 {
        let step = ((v1 - v0) / 400).max(1);
        let mut s: Vec<f32> = (v0..v1).step_by(step).map(|v| self.lum(u, v)).collect();
        percentile_mut(&mut s, 50.0).unwrap_or(0.0) as f32
    }
}

/// The inter-frame gaps on both sides of the photo: unexposed film (at least the rebate's
/// brightness, even across the image height), their middles one frame advance (`advance`) apart, ±10 %: (left
/// middle, right middle, left gap's inner edge, right gap's inner edge). `None` when no such pair is
/// found.
fn gaps(
    s: &Strip,
    u0: usize,
    u1: usize,
    v0: usize,
    v1: usize,
    base: f32,
    advance: f64,
) -> Option<(f64, f64, f64, f64)> {
    let along = s.along_len();
    if base <= 0.0 || advance < 16.0 {
        return None;
    }
    let c = (u0 + u1) as f64 / 2.0;
    let lo = (c - 0.75 * advance).max(0.0) as usize;
    let hi = ((c + 0.75 * advance) as usize).min(along - 1);
    // a gap column: unexposed film, at the base brightness across the image height
    let step = ((v1 - v0) / 200).max(1);
    let is_gap: Vec<bool> = (lo..=hi)
        .map(|u| {
            let mut col: Vec<f32> = (v0..v1).step_by(step).map(|v| s.lum(u, v)).collect();
            let p25 = percentile_mut(&mut col, 25.0).unwrap_or(0.0) as f32;
            let p75 = percentile_mut(&mut col, 75.0).unwrap_or(0.0) as f32;
            let p50 = percentile_mut(&mut col, 50.0).unwrap_or(0.0) as f32;
            // at least as clear as the rebate by the holes (edge fog can make that a little
            // denser than the gap) and even: light falloff along a column spreads even a clear
            // gap, but its lower quartile stays near the base and an image column's does not
            p50 >= 0.8 * base && p25 >= 0.6 * base && p75 - p25 <= 0.6 * p50
        })
        .collect();
    // runs of gap columns (a long run, e.g. leader: the gap half-width from its near edge)
    let half_gap = advance * 1.0 / 38.0;
    let mut runs: Vec<(f64, f64, f64)> = vec![]; // (start, end, middle)
    let mut i = 0;
    while i < is_gap.len() {
        if !is_gap[i] {
            i += 1;
            continue;
        }
        let j = (i..is_gap.len())
            .find(|&k| !is_gap[k])
            .unwrap_or(is_gap.len());
        if j - i >= 2 {
            runs.push((
                (lo + i) as f64,
                (lo + j) as f64,
                (lo + i + lo + j) as f64 / 2.0,
            ));
        }
        i = j;
    }
    let long = 4.0 * half_gap;
    let mut best: Option<(f64, f64, f64, f64, f64)> = None;
    for a in &runs {
        for b in &runs {
            if b.0 <= a.1 {
                continue;
            }
            let left = if a.1 - a.0 > long {
                a.1 - half_gap
            } else {
                a.2
            };
            let right = if b.1 - b.0 > long {
                b.0 + half_gap
            } else {
                b.2
            };
            let d = right - left;
            if (d / advance - 1.0).abs() > 0.1 {
                continue;
            }
            // the frame must hold most of the photo
            let overlap = (right.min(u1 as f64) - left.max(u0 as f64)) / (u1 - u0) as f64;
            if overlap < 0.8 {
                continue;
            }
            let score = overlap - (d / advance - 1.0).abs();
            if best.is_none_or(|x| score > x.4) {
                best = Some((left, right, a.1, b.0, score));
            }
        }
    }
    best.map(|(l, r, li, ri, _)| (l, r, li, ri))
}

/// 135: the hole rows' inner edges are this far apart (24 mm image and its rebate; measured
/// 25.2 mm on DSC_0283, where both rows are found).
const ROWS_MM: f64 = 25.2;
/// The image starts this far inside a hole row's inner edge (0.7 mm nominal, plus a margin for a
/// slightly tilted row).
const INSET_MM: f64 = 0.8;

/// The photo of a strip scan with visible sprocket holes, placed by the 135 layout (D69) rather
/// than trusted from the detector (which can take in the holes, a holder gap, or half the frame):
///
/// - across: the 24 mm image between the hole rows, [`INSET_MM`] inside each row's inner edge. A row the
///   hole finder missed (dimmer backlight on that side) is placed from the found one: the inner
///   edges are [`ROWS_MM`] apart, millimetres from the hole pitch (4.75 mm).
/// - along: one frame between the inter-frame gaps nearest the crop's middle (searched whatever
///   the crop's length); without such gaps the detector's extent is kept, cut to one frame
///   advance when it is longer.
///
/// `None` when the layout does not fit the scan (rows off the image) or nothing changes.
pub fn photo_in_strip(img: &Rgb32f, photo: [f64; 4], geo: &HoleGeometry) -> Option<[f64; 4]> {
    let (w, h) = (img.width as f64, img.height as f64);
    let s = Strip {
        img,
        horizontal: geo.horizontal,
    };
    let (al, ac) = (s.along_len() as f64, s.across_len() as f64);
    let (mut pu0, mut pu1) = if geo.horizontal {
        (photo[0] * w, photo[2] * w)
    } else {
        (photo[1] * h, photo[3] * h)
    };
    let mm = geo.pitch * al / 4.75;
    if mm <= 0.0 || geo.bands.is_empty() {
        return None;
    }
    // inner edges of the hole rows (the side facing the image)
    // (each row's innermost edge, and how far a tilted row spreads across beyond one hole)
    let inner: Vec<(bool, f64, f64)> = geo
        .bands
        .iter()
        .map(|b| {
            let top = (b[0] + b[1]) / 2.0 < 0.5;
            let spread = ((b[1] - b[0]) * ac - 2.79 * mm).max(0.0);
            (top, if top { b[1] * ac } else { b[0] * ac }, spread)
        })
        .collect();
    let top = inner.iter().find(|x| x.0).map(|x| (x.1, x.2));
    let bottom = inner.iter().find(|x| !x.0).map(|x| (x.1, x.2));
    // a row placed from the other is shifted by the found row's tilt spread toward the image, so
    // it clears the image's edge at both ends of a tilted strip
    let (r0, r1) = match (top, bottom) {
        // both rows: their inner edges should be ROWS_MM apart; else trust neither layout
        (Some((t, _)), Some((b, _))) if ((b - t) / mm - ROWS_MM).abs() <= 1.5 => (t, b),
        (Some(_), Some(_)) => return None,
        (Some((t, sp)), None) => (t, t - sp + ROWS_MM * mm),
        (None, Some((b, sp))) => (b + sp - ROWS_MM * mm, b),
        (None, None) => return None,
    };
    let (pv0, pv1) = (r0 + INSET_MM * mm, r1 - INSET_MM * mm);
    if pv0 < 0.0 || pv1 > ac || pv1 <= pv0 + 8.0 {
        return None;
    }
    // along: the frame between the gaps nearest the crop's middle
    let advance = 8.0 * geo.pitch * al;
    let c = (pu0 + pu1) / 2.0;
    let px = |f: f64, n: f64| (f.max(0.0).min(n - 1.0)) as usize;
    let (t0, t1) = (px(c - advance / 2.0, al), px(c + advance / 2.0, al));
    let (v0, v1) = (px(pv0, ac), px(pv1, ac));
    let inset = INSET_MM * mm;
    let mut r = [px(pv0 - inset / 2.0, ac), px(pv1 + inset / 2.0, ac)].map(|v| s.line(v, t0, t1));
    let base = r.iter_mut().fold(0f32, |a, b| a.max(*b));
    if let Some((g0, g1, e0, e1)) = gaps(&s, t0, t1, v0, v1, base, advance) {
        // the image starts half a gap (1 mm of 38) inside each gap middle, and 0.4 mm past the
        // gap's own edge (its soft edge left a sliver of gap: DSC_0279, 0290)
        let half_gap = advance / 38.0;
        let soft = 0.4 * advance / 38.0;
        pu0 = (g0 + half_gap).max(e0 + soft);
        pu1 = (g1 - half_gap).min(e1 - soft);
    } else if pu1 - pu0 > 1.15 * advance {
        let image = advance * 36.0 / 38.0;
        pu0 = c - image / 2.0;
        pu1 = c + image / 2.0;
    }
    // fogged film at a strip end (light-struck leader: the photo and the rebate beside it both
    // dense; DSC_0240, 0285): left out from that end, 1 mm past its ragged edge. Sky at a frame's
    // end is as dense, but the rebate beside it is not.
    let (pu0, pu1) = without_fog(&s, (pu0, pu1), (pv0, pv1), inset, base, mm);
    let f = if geo.horizontal {
        [pu0 / al, pv0 / ac, pu1 / al, pv1 / ac]
    } else {
        [pv0 / ac, pu0 / al, pv1 / ac, pu1 / al]
    };
    let f = f.map(|v| v.clamp(0.0, 1.0));
    (f != photo).then_some(f)
}

/// Fogged film: the photo's median at most this share of the rebate's brightness ...
const FOG_IMAGE: f32 = 0.2;
/// ... and the rebate beside it at most this share.
const FOG_REBATE: f32 = 0.3;

/// `(pu0, pu1)` without the fogged film at either end (runs of at least 3 % of the photo; kept
/// as it is when less than a quarter would be left).
fn without_fog(
    s: &Strip,
    (pu0, pu1): (f64, f64),
    (pv0, pv1): (f64, f64),
    inset: f64,
    base: f32,
    mm: f64,
) -> (f64, f64) {
    let (al, ac) = (s.along_len() as f64, s.across_len() as f64);
    let px = |f: f64, n: f64| (f.max(0.0).min(n - 1.0)) as usize;
    let len = pu1 - pu0;
    if base <= 0.0 || len < 100.0 {
        return (pu0, pu1);
    }
    let (v0, v1) = (px(pv0, ac), px(pv1, ac));
    let band = (inset / 2.0).max(2.0);
    let rebate = [
        (px(pv0 - inset, ac), px(pv0 - inset + band, ac)),
        (px(pv1 + inset - band, ac), px(pv1 + inset, ac)),
    ];
    let fog = |u: f64| {
        let u = px(u, al);
        s.column(u, v0, v1) <= FOG_IMAGE * base
            && rebate
                .iter()
                .all(|(a, b)| b > a && s.column(u, *a, *b) <= FOG_REBATE * base)
    };
    let n = 100;
    let step = len / n as f64;
    let from_start = (0..n)
        .take_while(|i| fog(pu0 + (*i as f64 + 0.5) * step))
        .count();
    let from_end = (0..n)
        .take_while(|i| fog(pu1 - (*i as f64 + 0.5) * step))
        .count();
    let run = |k: usize| k as f64 * step >= 0.03 * len;
    let a = if run(from_start) {
        pu0 + from_start as f64 * step + mm
    } else {
        pu0
    };
    let b = if run(from_end) {
        pu1 - from_end as f64 * step - mm
    } else {
        pu1
    };
    if b - a < 0.25 * len {
        (pu0, pu1)
    } else {
        (a, b)
    }
}

/// The film crop around `photo` ([l, t, r, b] fractions, the photo crop on `img`). `geo` is the
/// sprocket-hole layout (`None`: no holes visible), `base` the film base when it was measured.
pub fn film_crop(
    img: &Rgb32f,
    photo: [f64; 4],
    geo: Option<&HoleGeometry>,
    base: Option<[f64; 3]>,
) -> FilmCrop {
    let (w, h) = (img.width as f64, img.height as f64);
    let (pw, ph) = ((photo[2] - photo[0]) * w, (photo[3] - photo[1]) * h);
    // a 135 frame's long side runs along the strip
    let horizontal = geo.map_or(pw >= ph, |g| g.horizontal);
    let s = Strip { img, horizontal };
    let (along, across) = (s.along_len(), s.across_len());
    let (al, ac) = (along as f64, across as f64);
    let (pu0, pu1, pv0, pv1) = if horizontal {
        (photo[0] * w, photo[2] * w, photo[1] * h, photo[3] * h)
    } else {
        (photo[1] * h, photo[3] * h, photo[0] * w, photo[2] * w)
    };
    let px = |f: f64, n: usize| (f.max(0.0) as usize).min(n.saturating_sub(1));
    let (u0, u1) = (px(pu0, along), px(pu1, along).max(px(pu0, along) + 1));
    let (v0, v1) = (px(pv0, across), px(pv1, across).max(px(pv0, across) + 1));
    // film base brightness: as measured, else the rebate just outside the photo across the strip
    let bref = base
        .map(|b| ((b[0] + b[1] + b[2]) / 3.0) as f32)
        .unwrap_or_else(|| {
            let d = (0.02 * ac) as usize + 1;
            let mut v: Vec<f32> = [v0.saturating_sub(d), (v1 + d).min(across - 1)]
                .iter()
                .map(|&v| s.line(v, u0, u1))
                .collect();
            percentile_mut(&mut v, 50.0).unwrap_or(0.0) as f32
        });
    // hole rows that sit outside the photo, one on each side (a missing side mirrors the other
    // about the photo's centre: the strip is symmetric)
    let rows = geo.and_then(|g| {
        let lo = g
            .bands
            .iter()
            .find(|b| b[1] * ac <= pv0 + 0.02 * ac)
            .map(|b| b[0] * ac);
        let hi = g
            .bands
            .iter()
            .find(|b| b[0] * ac >= pv1 - 0.02 * ac)
            .map(|b| b[1] * ac);
        let c = (pv0 + pv1) / 2.0;
        match (lo, hi) {
            (Some(l), Some(r)) => Some((l, r)),
            (Some(l), None) => Some((l, 2.0 * c - l)),
            (None, Some(r)) => Some((2.0 * c - r, r)),
            (None, None) => None,
        }
        .map(|(l, r)| (l, r, g.hole_across * ac, g.pitch * al))
    });
    // with holes, the film base is the rebate between the photo and the hole rows (always film)
    let bref = match rows {
        Some((lo, hi, _, _)) => {
            let mid = |a: f64, b: f64| (((a + b) / 2.0).max(0.0) as usize).min(across - 1);
            [mid(lo, pv0), mid(pv1, hi)]
                .map(|v| s.line(v, u0, u1))
                .into_iter()
                .fold(0f32, f32::max)
        }
        None => bref,
    };
    let is_holder = |v: f32| v < HOLDER * bref;
    let (a0, a1, b0, b1, from_holes) = match rows {
        Some((out_lo, out_hi, ha, pitch)) => {
            // across: the film edge beyond each hole row, the strongest step in the median line
            // brightness 0.15..1.6 hole sizes out (135: the edge is 2.0 mm past a 2.79 mm hole)
            let edge = |outer: f64, dir: f64| -> f64 {
                let at = |k: f64| (outer + dir * k * ha).clamp(0.0, ac - 1.0);
                let (from, to) = (at(0.15), at(1.6));
                let (lo, hi) = (from.min(to) as usize, from.max(to) as usize);
                if hi <= lo + 4 {
                    return at(0.72);
                }
                let prof: Vec<f32> = (lo..=hi).map(|v| s.line(v, u0, u1)).collect();
                let sliver = s.line(at(0.2) as usize, u0, u1);
                // the holder already covers the film past the holes: cut there
                if is_holder(sliver) {
                    return at(0.1);
                }
                let n = prof.len();
                let grad: Vec<f32> = (0..n)
                    .map(|i| {
                        if i < 2 || i + 2 >= n {
                            0.0
                        } else {
                            (prof[i + 2] - prof[i - 2]).abs()
                        }
                    })
                    .collect();
                let gmax = grad.iter().copied().fold(0f32, f32::max);
                if std::env::var_os("NEGCRAFT_DEBUG_FILMCROP").is_some() {
                    eprintln!(
                        "filmcrop edge outer {outer:.0} dir {dir} range {lo}..{hi} sliver {sliver:.3} gmax {gmax:.3}"
                    );
                }
                if gmax < 0.1 * sliver.max(0.02) {
                    // no visible edge: where 135 puts it, or the end of the scan
                    return at(0.72);
                }
                // the first strong step going outward (the scan's own last rows can step harder)
                let strong = (0.5 * gmax).max(0.1 * sliver.max(0.02));
                let order: Vec<usize> = if dir < 0.0 {
                    (0..n).rev().collect()
                } else {
                    (0..n).collect()
                };
                let i = order.into_iter().find(|&i| grad[i] >= strong).unwrap_or(0);
                // the peak of that step
                let mut j = i;
                while j + 1 < n && grad[j + 1] > grad[j] && dir > 0.0 {
                    j += 1;
                }
                while j > 0 && grad[j - 1] > grad[j] && dir < 0.0 {
                    j -= 1;
                }
                (lo + j) as f64
            };
            let (b0, b1) = (edge(out_lo, -1.0), edge(out_hi, 1.0));
            // along: between the inter-frame gaps a frame advance (8 perforations) apart, else
            // one frame advance centred on the photo
            let (g0, g1) = gaps(&s, u0, u1, v0, v1, bref, 8.0 * pitch)
                .map(|g| (g.0, g.1))
                .unwrap_or_else(|| {
                    let c = (pu0 + pu1) / 2.0;
                    let half = (4.0 * pitch).max((pu1 - pu0) / 2.0);
                    (c - half, c + half)
                });
            if std::env::var_os("NEGCRAFT_DEBUG_FILMCROP").is_some() {
                eprintln!("filmcrop along {g0:.0}..{g1:.0} pitch {pitch:.1} bref {bref:.3}");
            }
            (g0, g1, b0, b1, true)
        }
        None => {
            // no holes: out to the holder window or as far as 135 film goes (35 mm against a
            // 24 mm image across, ~1 mm of gap along)
            let walk_across = |start: usize, dir: isize, max: f64| -> f64 {
                let mut v = start as isize;
                let end = (start as f64 + dir as f64 * max).clamp(0.0, ac - 1.0) as isize;
                while v != end {
                    let n = v + dir;
                    if is_holder(s.line(n as usize, u0, u1)) {
                        break;
                    }
                    v = n;
                }
                v as f64
            };
            let walk_along = |start: usize, dir: isize, max: f64| -> f64 {
                let mut u = start as isize;
                let end = (start as f64 + dir as f64 * max).clamp(0.0, al - 1.0) as isize;
                while u != end {
                    let n = u + dir;
                    if is_holder(s.column(n as usize, v0, v1)) {
                        break;
                    }
                    u = n;
                }
                u as f64
            };
            let ext_ac = 0.23 * (pv1 - pv0);
            let ext_al = (pu1 - pu0) / 36.0;
            (
                walk_along(u0, -1, ext_al),
                walk_along(u1, 1, ext_al) + 1.0,
                walk_across(v0, -1, ext_ac),
                walk_across(v1, 1, ext_ac) + 1.0,
                false,
            )
        }
    };
    // along: stop at a holder mask between the photo and the frame bound
    let (mut a0, mut a1) = (a0.max(0.0), a1.min(al));
    if from_holes {
        let (bv0, bv1) = (v0, v1);
        let mut u = u0;
        while u as f64 > a0 && u > 0 {
            if is_holder(s.column(u - 1, bv0, bv1)) {
                a0 = u as f64;
                break;
            }
            u -= 1;
        }
        let mut u = u1;
        while (u as f64) < a1 && u + 1 < along {
            if is_holder(s.column(u + 1, bv0, bv1)) {
                a1 = (u + 1) as f64;
                break;
            }
            u += 1;
        }
    }
    // the photo is kept whole along a strip only when it is not cut by the frame bound (a
    // detector's photo crop can overlap the gap)
    let (a0, a1) = if from_holes {
        (a0, a1)
    } else {
        (a0.min(pu0), a1.max(pu1))
    };
    let (b0, b1) = (b0.max(0.0).min(pv0), b1.min(ac).max(pv1));
    let crop_frac = if horizontal {
        [a0 / al, b0 / ac, a1 / al, b1 / ac]
    } else {
        [b0 / ac, a0 / al, b1 / ac, a1 / al]
    };
    FilmCrop {
        crop_frac: crop_frac.map(|v| v.clamp(0.0, 1.0)),
        from_holes,
    }
}
