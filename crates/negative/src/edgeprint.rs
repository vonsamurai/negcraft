//! Auto flip (D59): was the film scanned from the wrong side? Edge print (stock name, frame numbers)
//! reads correctly from the side that shows the picture the right way round, so mirrored edge print
//! means a mirrored scan.
//!
//! No OCR: the one pure-Rust OCR (`ocrs`) ships its models under CC-BY-SA-4.0, outside the
//! permissive-licence rule. Instead each glyph in the rebate bands is compared with our own
//! stroke-drawn letters and digits, as drawn and mirrored. Rotations (0 or 180 degrees in the band)
//! do not change handedness, mirroring does, so a glyph that matches a mirrored letter better than any
//! rotation of the letter votes "mirrored". Symmetric glyphs (O, H, I, 0, 8...) match both and cast
//! no vote. Decided per roll by majority; a frame overrides only on strong evidence of its own.

use crate::sprocket::HoleGeometry;
use crate::stats::percentile_mut;
use lightcraft_raster::Rgb32f;
use serde::{Deserialize, Serialize};

/// Evidence from one frame's edge print.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EdgePrint {
    /// Glyph-like marks found in the rebate bands.
    pub glyphs: usize,
    /// Glyphs that voted (clearly handed).
    pub votes: usize,
    /// Votes for "mirrored", weighted by how clearly each glyph matched.
    pub mirrored: f64,
    /// Votes for "reads correctly", weighted the same way.
    pub correct: f64,
    /// The bands read as text (D82, [`crate::ocr`]): as drawn, turned, mirrored, mirrored-turned.
    /// All 0 without the text model.
    #[serde(default)]
    pub text: [f32; 4],
    /// Words read in the picture itself (D84, [`crate::ocr::scene_readings`]: signs, banners,
    /// packaging), the same four ways; all 0 when not read (the edge print decided, no models).
    #[serde(default)]
    pub scene: [f32; 4],
}

impl EdgePrint {
    /// `Some(true)`: mirrored; `Some(false)`: reads correctly; `None`: not enough evidence.
    pub fn verdict(&self, min_votes: usize) -> Option<bool> {
        verdict(self.votes, self.mirrored, self.correct, min_votes, 0.7)
    }

    /// The text reading's verdict (D82): `Some(true)` when the bands read clearly better
    /// mirrored, `Some(false)` when clearly better as scanned, else `None`.
    pub fn text_verdict(&self) -> Option<bool> {
        crate::ocr::mirrored(&self.text)
    }

    /// The picture's words' verdict (D84), by the same rule as the edge print's text.
    pub fn scene_verdict(&self) -> Option<bool> {
        crate::ocr::mirrored(&self.scene)
    }

    /// Share of the (weighted) votes that say mirrored; 0.5 without votes.
    pub fn mirrored_share(&self) -> f64 {
        let t = self.mirrored + self.correct;
        if t > 0.0 { self.mirrored / t } else { 0.5 }
    }
}

/// A clear majority (`share` of the weighted votes) from at least `min_votes` glyphs.
fn verdict(
    votes: usize,
    mirrored: f64,
    correct: f64,
    min_votes: usize,
    share: f64,
) -> Option<bool> {
    let t = mirrored + correct;
    (votes >= min_votes && t > 0.0 && mirrored.max(correct) / t >= share)
        .then_some(mirrored > correct)
}

/// Votes a frame needs to override the roll's verdict.
pub const STRONG_VOTES: usize = 8;
/// Votes a frame needs to decide on its own when there is no roll verdict.
pub const MIN_VOTES: usize = 4;

/// Glyph grid.
const GW: usize = 12;
const GH: usize = 16;

/// Our own stroke letters on a unit box (x right, y down): polylines.
fn strokes(c: char) -> &'static [&'static [(f32, f32)]] {
    match c {
        '0' => &[&[
            (0.5, 0.0),
            (0.0, 0.2),
            (0.0, 0.8),
            (0.5, 1.0),
            (1.0, 0.8),
            (1.0, 0.2),
            (0.5, 0.0),
        ]],
        '1' => &[
            &[(0.2, 0.25), (0.6, 0.0), (0.6, 1.0)],
            &[(0.25, 1.0), (0.95, 1.0)],
        ],
        '2' => &[&[
            (0.0, 0.2),
            (0.3, 0.0),
            (0.7, 0.0),
            (1.0, 0.25),
            (1.0, 0.45),
            (0.0, 1.0),
            (1.0, 1.0),
        ]],
        '3' => &[
            &[
                (0.0, 0.1),
                (0.3, 0.0),
                (0.8, 0.0),
                (1.0, 0.2),
                (1.0, 0.35),
                (0.7, 0.5),
                (0.3, 0.5),
            ],
            &[
                (0.7, 0.5),
                (1.0, 0.65),
                (1.0, 0.85),
                (0.8, 1.0),
                (0.3, 1.0),
                (0.0, 0.9),
            ],
        ],
        '4' => &[&[(0.75, 1.0), (0.75, 0.0), (0.0, 0.7), (1.0, 0.7)]],
        '5' => &[&[
            (1.0, 0.0),
            (0.05, 0.0),
            (0.0, 0.45),
            (0.6, 0.4),
            (1.0, 0.6),
            (1.0, 0.85),
            (0.7, 1.0),
            (0.0, 0.95),
        ]],
        '6' => &[&[
            (0.9, 0.0),
            (0.4, 0.05),
            (0.0, 0.45),
            (0.0, 0.85),
            (0.4, 1.0),
            (0.9, 0.9),
            (1.0, 0.65),
            (0.6, 0.5),
            (0.0, 0.6),
        ]],
        '7' => &[&[(0.0, 0.0), (1.0, 0.0), (0.35, 1.0)]],
        '8' => &[
            &[
                (0.5, 0.5),
                (0.1, 0.35),
                (0.1, 0.1),
                (0.5, 0.0),
                (0.9, 0.1),
                (0.9, 0.35),
                (0.5, 0.5),
            ],
            &[
                (0.5, 0.5),
                (0.0, 0.7),
                (0.0, 0.9),
                (0.5, 1.0),
                (1.0, 0.9),
                (1.0, 0.7),
                (0.5, 0.5),
            ],
        ],
        '9' => &[&[
            (0.1, 1.0),
            (0.6, 0.95),
            (1.0, 0.55),
            (1.0, 0.15),
            (0.6, 0.0),
            (0.1, 0.1),
            (0.0, 0.35),
            (0.4, 0.5),
            (1.0, 0.4),
        ]],
        'A' => &[
            &[(0.0, 1.0), (0.5, 0.0), (1.0, 1.0)],
            &[(0.2, 0.62), (0.8, 0.62)],
        ],
        'B' => &[
            &[
                (0.0, 0.0),
                (0.0, 1.0),
                (0.75, 1.0),
                (1.0, 0.85),
                (1.0, 0.65),
                (0.75, 0.5),
                (0.0, 0.5),
            ],
            &[(0.0, 0.0), (0.7, 0.0), (0.9, 0.12), (0.9, 0.38), (0.7, 0.5)],
        ],
        'C' => &[&[
            (1.0, 0.1),
            (0.7, 0.0),
            (0.3, 0.0),
            (0.0, 0.3),
            (0.0, 0.7),
            (0.3, 1.0),
            (0.7, 1.0),
            (1.0, 0.9),
        ]],
        'D' => &[&[
            (0.0, 0.0),
            (0.0, 1.0),
            (0.6, 1.0),
            (1.0, 0.7),
            (1.0, 0.3),
            (0.6, 0.0),
            (0.0, 0.0),
        ]],
        'E' => &[
            &[(1.0, 0.0), (0.0, 0.0), (0.0, 1.0), (1.0, 1.0)],
            &[(0.0, 0.5), (0.8, 0.5)],
        ],
        'F' => &[
            &[(1.0, 0.0), (0.0, 0.0), (0.0, 1.0)],
            &[(0.0, 0.5), (0.8, 0.5)],
        ],
        'G' => &[&[
            (1.0, 0.1),
            (0.7, 0.0),
            (0.3, 0.0),
            (0.0, 0.3),
            (0.0, 0.7),
            (0.3, 1.0),
            (0.8, 1.0),
            (1.0, 0.8),
            (1.0, 0.55),
            (0.55, 0.55),
        ]],
        'J' => &[&[
            (1.0, 0.0),
            (1.0, 0.75),
            (0.75, 1.0),
            (0.25, 1.0),
            (0.0, 0.8),
        ]],
        'K' => &[
            &[(0.0, 0.0), (0.0, 1.0)],
            &[(1.0, 0.0), (0.0, 0.6)],
            &[(0.3, 0.42), (1.0, 1.0)],
        ],
        'L' => &[&[(0.0, 0.0), (0.0, 1.0), (1.0, 1.0)]],
        'N' => &[&[(0.0, 1.0), (0.0, 0.0), (1.0, 1.0), (1.0, 0.0)]],
        'P' => &[&[
            (0.0, 1.0),
            (0.0, 0.0),
            (0.75, 0.0),
            (1.0, 0.15),
            (1.0, 0.4),
            (0.75, 0.55),
            (0.0, 0.55),
        ]],
        'R' => &[
            &[
                (0.0, 1.0),
                (0.0, 0.0),
                (0.75, 0.0),
                (1.0, 0.15),
                (1.0, 0.4),
                (0.75, 0.55),
                (0.0, 0.55),
            ],
            &[(0.45, 0.55), (1.0, 1.0)],
        ],
        'S' => &[&[
            (1.0, 0.1),
            (0.7, 0.0),
            (0.3, 0.0),
            (0.0, 0.15),
            (0.0, 0.35),
            (0.3, 0.5),
            (0.7, 0.5),
            (1.0, 0.65),
            (1.0, 0.85),
            (0.7, 1.0),
            (0.3, 1.0),
            (0.0, 0.9),
        ]],
        'Z' => &[&[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]],
        _ => &[],
    }
}

/// The handed characters (their mirror image is not a rotation of them) plus a few symmetric ones,
/// so a symmetric glyph finds its match and casts no vote.
/// (E and 3 are left out: a mirrored 3 reads as an E and the other way round.)
const CHARS: &str = "012456789ABCDFGJKLNPRSZ";

type Glyph = [f32; GW * GH];

/// Stroke weights of the templates (fractions of the character's box): edge print runs from a
/// medium to a heavy sans (Ilford's is about a third of the width).
const WEIGHTS: [f32; 2] = [0.22, 0.32];

/// `c` drawn with strokes `thick` wide, inset by half a stroke so its ink fills the box the way a
/// mark's ink fills its tight bounding box (strokes on the box edge put half their ink outside it,
/// and bold letters then matched other letters better than their own: DSC_0250).
fn raster(c: char, thick: f32) -> Glyph {
    let mut g = [0f32; GW * GH];
    let inset = |v: f32| thick / 2.0 + v * (1.0 - thick);
    for y in 0..GH {
        for x in 0..GW {
            let (px, py) = ((x as f32 + 0.5) / GW as f32, (y as f32 + 0.5) / GH as f32);
            let mut d = f32::MAX;
            for line in strokes(c) {
                for s in line.windows(2) {
                    let (a, b) = (
                        (inset(s[0].0), inset(s[0].1)),
                        (inset(s[1].0), inset(s[1].1)),
                    );
                    d = d.min(seg_dist((px, py), a, b));
                }
            }
            // soft edge
            g[y * GW + x] = (1.0 - ((d - thick / 2.0) / 0.08).clamp(0.0, 1.0)).max(0.0);
        }
    }
    blur(&g)
}

/// 3 x 3 box blur (edges clamped).
fn blur(g: &Glyph) -> Glyph {
    let mut o = [0f32; GW * GH];
    for y in 0..GH {
        for x in 0..GW {
            let mut s = 0f32;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let (xx, yy) = (
                        (x as i32 + dx).clamp(0, GW as i32 - 1) as usize,
                        (y as i32 + dy).clamp(0, GH as i32 - 1) as usize,
                    );
                    s += g[yy * GW + xx];
                }
            }
            o[y * GW + x] = s / 9.0;
        }
    }
    o
}

/// One of our stroke characters drawn into a `w x h` coverage map (0..1), as the matcher sees it
/// (for tests and tools: synthetic edge print).
pub fn draw_char(c: char, w: usize, h: usize, thick: f32) -> Vec<f32> {
    let mut g = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let (px, py) = ((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
            let mut d = f32::MAX;
            for line in strokes(c) {
                for s in line.windows(2) {
                    d = d.min(seg_dist((px, py), s[0], s[1]));
                }
            }
            g[y * w + x] = if d <= thick / 2.0 { 1.0 } else { 0.0 };
        }
    }
    g
}

fn seg_dist(p: (f32, f32), a: (f32, f32), b: (f32, f32)) -> f32 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let l = dx * dx + dy * dy;
    let t = if l > 0.0 {
        (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / l).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (qx, qy) = (a.0 + t * dx - p.0, a.1 + t * dy - p.1);
    (qx * qx + qy * qy).sqrt()
}

fn mirror_h(g: &Glyph) -> Glyph {
    let mut o = [0f32; GW * GH];
    for y in 0..GH {
        for x in 0..GW {
            o[y * GW + x] = g[y * GW + GW - 1 - x];
        }
    }
    o
}

fn rot180(g: &Glyph) -> Glyph {
    let mut o = *g;
    o.reverse();
    o
}

/// Zero-mean, unit-norm (in place); `false` when flat.
fn normalise(g: &mut Glyph) -> bool {
    let m = g.iter().sum::<f32>() / g.len() as f32;
    g.iter_mut().for_each(|v| *v -= m);
    let n = g.iter().map(|v| v * v).sum::<f32>().sqrt();
    if n < 1e-6 {
        return false;
    }
    g.iter_mut().for_each(|v| *v /= n);
    true
}

fn dot(a: &Glyph, b: &Glyph) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Templates: (as drawn and turned 180 degrees, mirrored and mirrored-turned), normalised.
fn templates() -> &'static [(Glyph, Glyph, Glyph, Glyph)] {
    static T: std::sync::OnceLock<Vec<(Glyph, Glyph, Glyph, Glyph)>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        WEIGHTS
            .iter()
            .flat_map(|w| CHARS.chars().map(move |c| (c, *w)))
            .map(|(c, w)| {
                let g = raster(c, w);
                let mut v = [g, rot180(&g), mirror_h(&g), rot180(&mirror_h(&g))];
                for x in &mut v {
                    normalise(x);
                }
                (v[0], v[1], v[2], v[3])
            })
            .collect()
    })
}

/// A normalised glyph's best match over all templates as drawn, turned 180 degrees, mirrored and
/// mirrored-turned.
fn fit(g: &Glyph) -> [f32; 4] {
    let mut f = [f32::MIN; 4];
    for (a, b, c, d) in templates() {
        for (k, t) in [a, b, c, d].into_iter().enumerate() {
            f[k] = f[k].max(dot(g, t));
        }
    }
    f
}

/// Edge-print evidence from a scan (linear, negative or positive) with sprocket holes at `geo`.
/// The bands searched: from each hole row out to the film edge (1 hole size).
/// `negative`: edge print is exposed film, dense (dark) in a negative's scan and clear (light) on a
/// slide's dense rebate.
pub fn read(img: &Rgb32f, geo: &HoleGeometry, negative: bool) -> EdgePrint {
    let ac = if geo.horizontal {
        img.height
    } else {
        img.width
    };
    let ha = geo.hole_across * ac as f64;
    // 135 edge print sits between each hole row and the film edge; a row the detector missed is
    // taken opposite the found one (the strip is roughly centred in a strip scan)
    let mut rows: Vec<[f64; 2]> = geo
        .bands
        .iter()
        .map(|b| [b[0] * ac as f64, b[1] * ac as f64])
        .collect();
    if rows.len() == 1 {
        let r = rows[0];
        rows.push([ac as f64 - r[1], ac as f64 - r[0]]);
    }
    let bands: Vec<(f64, f64)> = rows
        .iter()
        .map(|&[b0, b1]| {
            if (b0 + b1) / 2.0 < ac as f64 / 2.0 {
                (b0 - 1.4 * ha, b0 + 0.2 * ha)
            } else {
                (b1 - 0.2 * ha, b1 + 1.4 * ha)
            }
        })
        .collect();
    // 135 edge print is ~1.5 mm tall: about 0.6 of a 2.79 mm hole
    let al = if geo.horizontal {
        img.width
    } else {
        img.height
    };
    read_bands(img, geo.horizontal, &bands, (0, al), 0.6 * ha, negative)
}

/// Edge-print evidence without visible holes (a holder scan), read only where the rebate is
/// established on its own: lines across the strip, outside the photo, whose level along the photo's
/// length is the film base's (unexposed film; sparse edge print leaves the upper quartile at the
/// base). Without a base or such a run of lines it abstains (no votes): scene texture near the
/// photo's edge must not vote (a frame was falsely flipped by it).
/// `photo`: [l, t, r, b] fractions; `base`: the film base, linear RGB of the scan.
pub fn read_rebate(
    img: &Rgb32f,
    photo: [f64; 4],
    horizontal: bool,
    negative: bool,
    base: Option<[f64; 3]>,
) -> EdgePrint {
    let (w, h) = (img.width, img.height);
    let (al, ac) = if horizontal { (w, h) } else { (h, w) };
    let (p0, p1, q0, q1) = if horizontal {
        (photo[1], photo[3], photo[0], photo[2])
    } else {
        (photo[0], photo[2], photo[1], photo[3])
    };
    // ~1.5 mm against a 24 mm image height
    let char_px = 0.06 * (p1 - p0) * ac as f64;
    if char_px < 4.0 {
        return EdgePrint::default();
    }
    // read as text wherever it is beside the photo (D82): a holder shows the print through its
    // own slots, apart from the photo, where no rebate run is established
    let text = text_beside(img, horizontal, [p0, p1, q0, q1], char_px, negative);
    let Some(base) = base else {
        return EdgePrint {
            text,
            ..Default::default()
        };
    };
    let level = (base[0] + base[1] + base[2]) / 3.0;
    if level.is_nan() || level <= 0.0 {
        return EdgePrint {
            text,
            ..Default::default()
        };
    }
    let (u0, u1) = (
        (q0 * al as f64).max(0.0) as usize,
        ((q1 * al as f64) as usize).min(al),
    );
    let step = ((u1.saturating_sub(u0)) / 400).max(1);
    let rebate_line = |a: usize| -> bool {
        let mut v: Vec<f32> = (u0..u1)
            .step_by(step)
            .map(|u| {
                let (x, y) = if horizontal { (u, a) } else { (a, u) };
                let p = img.data[y * w + x];
                (p[0] + p[1] + p[2]) / 3.0
            })
            .collect();
        let (Some(q75), Some(q50)) = (percentile_mut(&mut v, 75.0), percentile_mut(&mut v, 50.0))
        else {
            return false;
        };
        (0.85 * level..=1.15 * level).contains(&q75) && q50 >= 0.7 * level
    };
    // runs of rebate lines on each side of the photo (gaps the height of a character closed: the
    // print's own lines), tall enough for a line of print with a margin
    let gap = char_px.ceil() as usize;
    let mut bands = vec![];
    for (a0, a1) in [
        (0, ((p0 * ac as f64).max(0.0) as usize).min(ac)),
        (((p1 * ac as f64) as usize).min(ac), ac),
    ] {
        let mut run: Option<(usize, usize)> = None;
        for a in a0..a1 {
            if !rebate_line(a) {
                continue;
            }
            run = match run {
                Some((s, e)) if a - e <= gap => Some((s, a + 1)),
                Some((s, e)) => {
                    bands.push((s, e));
                    Some((a, a + 1))
                }
                None => Some((a, a + 1)),
            };
        }
        bands.extend(run);
    }
    let bands: Vec<(f64, f64)> = bands
        .into_iter()
        .filter(|&(s, e)| (e - s) as f64 >= 1.5 * char_px)
        .map(|(s, e)| (s as f64, e as f64))
        .collect();
    // the text was read above, not again on these bands
    let mut out = read_bands_glyphs(img, horizontal, &bands, (u0, u1), char_px, negative);
    out.text = text;
    out
}

/// Text readings (D82) of the film beside a photo without holes: bands about 2.5 characters
/// tall, a character apart, from each long side of the photo out to 0.4 of its height, along the
/// photo's length. `p`: across from `p[0]` to `p[1]`, along from `p[2]` to `p[3]` (fractions).
fn text_beside(
    img: &Rgb32f,
    horizontal: bool,
    p: [f64; 4],
    char_px: f64,
    negative: bool,
) -> [f32; 4] {
    let mut out = [0f32; 4];
    let Some(m) = crate::ocr::TextModel::shared() else {
        return out;
    };
    let (w, h) = (img.width, img.height);
    let (al, ac) = if horizontal { (w, h) } else { (h, w) };
    let (a0, a1) = (p[0] * ac as f64, p[1] * ac as f64);
    let reach = 0.4 * (a1 - a0);
    let (u0, u1) = (
        (p[2] * al as f64).max(0.0),
        (p[3] * al as f64).min(al as f64),
    );
    // characters at ~24 px, as the glyph reader
    let f = (char_px / 24.0).max(1.0);
    let (bh, bw) = (((2.5 * char_px) / f) as usize, ((u1 - u0) / f) as usize);
    if bh < 8 || bw < 16 {
        return out;
    }
    let step = char_px;
    let mut tops = vec![];
    let mut t = a0 - 2.5 * char_px;
    while t >= (a0 - reach).max(0.0) {
        tops.push(t);
        t -= step;
    }
    let mut t = a1;
    while t + 2.5 * char_px <= (a1 + reach).min(ac as f64) {
        tops.push(t);
        t += step;
    }
    for top in tops {
        let band: Vec<f32> = (0..bh * bw)
            .map(|i| {
                let (x, y) = band_xy(horizontal, u0, top, bh, f, i % bw, i / bw);
                let q = img.data[y.min(h - 1) * w + x.min(w - 1)];
                (q[0] + q[1] + q[2]) / 3.0
            })
            .collect();
        let r = m.read_band(&band, bw, bh, negative);
        for k in 0..4 {
            out[k] += r[k];
        }
    }
    out
}

/// The scan pixel of a band's pixel `(u, v)` (`u` along, `v` across, `bh` rows of `f` scan pixels
/// from `a0` across, columns from `u0` along). A vertical band is the scan turned a quarter
/// anticlockwise (along runs down the scan, across from right to left), a rotation: transposing it
/// would mirror the print and reverse every verdict.
fn band_xy(
    horizontal: bool,
    u0: f64,
    a0: f64,
    bh: usize,
    f: f64,
    u: usize,
    v: usize,
) -> (usize, usize) {
    let along = (u0 + (u as f64 + 0.5) * f) as usize;
    if horizontal {
        (along, (a0 + (v as f64 + 0.5) * f) as usize)
    } else {
        (
            (a0 + (bh as f64 - v as f64 - 0.5) * f).max(0.0) as usize,
            along,
        )
    }
}

/// `along`: the pixels read along the strip; `char_px`: the expected character height,
/// full-resolution pixels.
fn read_bands(
    img: &Rgb32f,
    horizontal: bool,
    bands: &[(f64, f64)],
    along: (usize, usize),
    char_px: f64,
    negative: bool,
) -> EdgePrint {
    read_bands_with(img, horizontal, bands, along, char_px, negative, true)
}

/// [`read_bands`] without reading the bands as text.
fn read_bands_glyphs(
    img: &Rgb32f,
    horizontal: bool,
    bands: &[(f64, f64)],
    along: (usize, usize),
    char_px: f64,
    negative: bool,
) -> EdgePrint {
    read_bands_with(img, horizontal, bands, along, char_px, negative, false)
}

fn read_bands_with(
    img: &Rgb32f,
    horizontal: bool,
    bands: &[(f64, f64)],
    along: (usize, usize),
    char_px: f64,
    negative: bool,
    text: bool,
) -> EdgePrint {
    let (w, h) = (img.width, img.height);
    let ac = if horizontal { h } else { w };
    let al = along.1.saturating_sub(along.0);
    let mut out = EdgePrint::default();
    for &(a0, a1) in bands {
        let (a0, a1) = (a0.max(0.0), a1.min(ac as f64));
        if a1 - a0 < 8.0 {
            continue;
        }
        // characters at ~24 px
        let f = (char_px / 24.0).max(1.0);
        let bh = ((a1 - a0) / f) as usize;
        let bw = (al as f64 / f) as usize;
        if bh < 8 || bw < 16 {
            continue;
        }
        let at = |u: usize, v: usize| {
            let (x, y) = band_xy(horizontal, along.0 as f64, a0, bh, f, u, v);
            let p = img.data[y.min(h - 1) * w + x.min(w - 1)];
            (p[0] + p[1] + p[2]) / 3.0
        };
        let band: Vec<f32> = (0..bh * bw).map(|i| at(i % bw, i / bw)).collect();
        if let Some(m) = crate::ocr::TextModel::shared().filter(|_| text) {
            let r = m.read_band(&band, bw, bh, negative);
            for k in 0..4 {
                out.text[k] += r[k];
            }
        }
        // local background along the band (windows of ~3 band heights), text is dark in the scan
        // of a negative (exposed) and light only on a positive's dense rebate: use the polarity
        // that gives more compact marks
        // background per row, in windows of ~3 band heights along it (the band is shaded across
        // its height: film edge, holes, light falloff): above the marks when they are dark, below
        // them when light
        let win = (3 * bh).max(1);
        let nk = bw.div_ceil(win);
        let background = |pct: f64| -> Vec<f32> {
            let mut bg = vec![0f32; nk * bh];
            for v in 0..bh {
                for k in 0..nk {
                    let mut row: Vec<f32> = (k * win..((k + 1) * win).min(bw))
                        .map(|u| band[v * bw + u])
                        .collect();
                    bg[v * nk + k] = percentile_mut(&mut row, pct).unwrap_or(0.0) as f32;
                }
            }
            bg
        };
        let (bg_dark, bg_light) = if negative {
            (background(75.0), vec![])
        } else {
            (vec![], background(25.0))
        };
        {
            let dark = negative;
            let bg = if dark { &bg_dark } else { &bg_light };
            let ink: Vec<f32> = (0..bh * bw)
                .map(|i| {
                    let (u, v) = (i % bw, i / bw);
                    let b = bg[v * nk + u / win].max(1e-4);
                    let r = band[v * bw + u] / b;
                    if dark { 1.0 - r } else { r - 1.0 }
                })
                .collect();
            let mask: Vec<bool> = ink.iter().map(|&x| x > 0.25).collect();
            // a character: about the expected height, not touching the band's edges, its shape
            let marks: Vec<_> = components8(&mask, bw, bh)
                .into_iter()
                .filter(|&(x0, y0, x1, y1, area)| {
                    let (gw, gh) = (x1 - x0, y1 - y0);
                    // 12..40 px: half to 1.7 times the expected height
                    !(!(12..=40).contains(&gh)
                        || y0 == 0
                        || y1 == bh
                        || gw * 10 < gh
                        || gw * 10 > gh * 12
                        || area * 10 < gw * gh
                        || area * 100 > gw * gh * 85)
                })
                .collect();
            // printed text: marks of one height on one line, close together, three or more in a
            // run (a frame number "26A", "PLUS"); texture and holder edges seldom line up so
            let near = |m: &(usize, usize, usize, usize, usize),
                        n: &(usize, usize, usize, usize, usize)| {
                let (h1, h2) = ((m.3 - m.1) as f64, (n.3 - n.1) as f64);
                let hm = h1.max(h2);
                let gap = n.0.saturating_sub(m.2).max(m.0.saturating_sub(n.2)) as f64;
                (h1 - h2).abs() <= 0.2 * hm
                    && (m.1 as f64 - n.1 as f64).abs() <= 0.15 * hm
                    && gap <= 1.0 * hm
            };
            let mut run = vec![usize::MAX; marks.len()];
            for start in 0..marks.len() {
                if run[start] != usize::MAX {
                    continue;
                }
                run[start] = start;
                let mut stack = vec![start];
                while let Some(a) = stack.pop() {
                    for b in 0..marks.len() {
                        if run[b] == usize::MAX && near(&marks[a], &marks[b]) {
                            run[b] = start;
                            stack.push(b);
                        }
                    }
                }
            }
            let in_line: Vec<bool> = run
                .iter()
                .map(|r| run.iter().filter(|x| *x == r).count() >= 3)
                .collect();
            // each mark's best match as drawn, turned 180 degrees, mirrored and mirrored-turned
            let mut fits: Vec<(usize, [f32; 4])> = vec![];
            for (i, (&(x0, y0, x1, y1, _), _)) in
                marks.iter().zip(&in_line).enumerate().filter(|x| *x.1.1)
            {
                let (gw, gh) = (x1 - x0, y1 - y0);
                out.glyphs += 1;
                let mut g = [0f32; GW * GH];
                for gy in 0..GH {
                    for gx in 0..GW {
                        let u = x0 + (gx * gw + gw / 2) / GW;
                        let v = y0 + (gy * gh + gh / 2) / GH;
                        g[gy * GW + gx] = if mask[v * bw + u] { 1.0 } else { 0.0 };
                    }
                }
                let mut g = blur(&g);
                if !normalise(&mut g) {
                    continue;
                }
                fits.push((run[i], fit(&g)));
            }
            // a printed line is one way up: decided from all its marks together (one mark alone
            // confuses a mirrored F with a turned L, a mirrored R with a turned 5: DSC_0250), each
            // mark then voting only between reading correctly and mirrored that way up
            let mut lines: Vec<usize> = fits.iter().map(|f| f.0).collect();
            lines.sort_unstable();
            lines.dedup();
            for line in lines {
                let of_line = || fits.iter().filter(move |f| f.0 == line).map(|f| f.1);
                let upright: f32 = of_line().map(|f| f[0].max(f[2])).sum();
                let turned: f32 = of_line().map(|f| f[1].max(f[3])).sum();
                let (e_at, o_at) = if upright >= turned { (0, 2) } else { (1, 3) };
                for f in of_line() {
                    let (e, o) = (f[e_at], f[o_at]);
                    let best = e.max(o);
                    let margin = (e - o) as f64;
                    if best < 0.45 || margin.abs() < 0.06 {
                        continue;
                    }
                    out.votes += 1;
                    if margin < 0.0 {
                        out.mirrored += margin.abs();
                    } else {
                        out.correct += margin;
                    }
                }
            }
        }
    }
    out
}

impl EdgePrint {
    /// The frame's own decision, without its strip (D82): the text reading, else strong glyph
    /// evidence, else the picture's words (D84), else weaker glyph evidence.
    pub fn own_verdict(&self) -> Option<bool> {
        self.text_verdict()
            .or(self.verdict(STRONG_VOTES))
            .or(self.scene_verdict())
            .or(self.verdict(MIN_VOTES))
    }
}

/// Frames a 135 strip holds (six): two frames that read the same way at most this far apart in
/// scan order enclose no whole strip of their own.
pub const STRIP_SPAN: usize = 6;

/// Per-strip verdicts (D82) without capture times: [`continuous_strip_verdicts`] with every pair of
/// neighbours along the same axis taken as continuous. Kept for callers that have no times; it
/// joins scans of different days or holders, so use
/// [`continuous_strip_verdicts`] where the times are known.
pub fn strip_verdicts(frames: &[Option<(bool, Option<bool>)>]) -> Vec<Option<bool>> {
    strip_verdicts_by(
        &frames.iter().map(|f| f.map(|f| f.1)).collect::<Vec<_>>(),
        |a, b| matches!((frames[a], frames[b]), (Some(x), Some(y)) if x.0 == y.0),
    )
}

/// What the strip vote needs of a frame (D82).
#[derive(Clone, Copy, Debug)]
pub struct StripFrame {
    /// Its strip axis (sprocket holes or the photo's long side horizontal).
    pub horizontal: bool,
    /// When it was shot ([`crate::source::Capture::taken`]).
    pub taken: Option<i64>,
    /// Its own decision ([`EdgePrint::own_verdict`]).
    pub own: Option<bool>,
}

/// Per-strip verdicts (D82): frames scanned together share their mirror state. `frames`, in scan
/// order (`None`: not read). A frame that does not decide takes the decision of the nearest frames
/// that do, one before and one after it, when they agree, are at most [`STRIP_SPAN`] frames apart
/// and every frame from one to the other continues the strip: the same axis, each shot at most
/// [`SITTING_GAP`] after the one before (an unread frame or a missing time ends it: scans of other
/// days are other strips). Holes in view or not do not end it: in a
/// holder they come and go along one strip (frames 0274–0279 of the test roll, one strip in four minutes: holes
/// clipped, none, in view).
/// Between two frames read the same way, with no room for a whole strip of their own, is their
/// strip or theirs. A folder can hold strips scanned both ways (the test roll: 0215–0246 read
/// correctly, 0248–0290 mirrored), so no wider vote is taken.
pub fn continuous_strip_verdicts(frames: &[Option<StripFrame>]) -> Vec<Option<bool>> {
    strip_verdicts_by(
        &frames.iter().map(|f| f.map(|f| f.own)).collect::<Vec<_>>(),
        |a, b| match (frames[a], frames[b]) {
            (Some(x), Some(y)) => {
                x.horizontal == y.horizontal
                    && matches!((x.taken, y.taken), (Some(s), Some(t)) if (t - s).abs() <= SITTING_GAP)
            }
            _ => false,
        },
    )
}

/// The strip vote over frames' own decisions (`None`: not read), `joined(j, j + 1)` saying whether
/// neighbours continue one strip.
fn strip_verdicts_by(
    own: &[Option<Option<bool>>],
    joined: impl Fn(usize, usize) -> bool,
) -> Vec<Option<bool>> {
    let n = own.len();
    let mut out = vec![None; n];
    for i in 0..n {
        if own[i] != Some(None) {
            continue;
        }
        let mut before = None;
        for j in (0..i).rev() {
            if !joined(j, j + 1) {
                break;
            }
            if let Some(Some(v)) = own[j] {
                before = Some((j, v));
                break;
            }
        }
        let mut after = None;
        for j in i + 1..n {
            if !joined(j - 1, j) {
                break;
            }
            if let Some(Some(v)) = own[j] {
                after = Some((j, v));
                break;
            }
        }
        if let (Some((a, va)), Some((b, vb))) = (before, after)
            && va == vb
            && b - a <= STRIP_SPAN
        {
            out[i] = Some(va);
        }
    }
    out
}

/// Frames shot at most this far apart (seconds, by the camera's clock) were scanned in one sitting
/// (D85).
pub const SITTING_GAP: i64 = 30 * 60;

/// Frames of a sitting that must decide, all the same way, before the sitting decides the rest.
pub const SITTING_READERS: usize = 2;

/// What the sitting vote needs of a frame (D85).
#[derive(Clone, Copy, Debug)]
pub struct Sitting {
    /// Scanned without sprocket holes in view (in a holder, its window masking them).
    pub holder: bool,
    /// When it was shot ([`crate::source::Capture::taken`]).
    pub taken: Option<i64>,
    /// Its own decision ([`EdgePrint::own_verdict`]).
    pub own: Option<bool>,
}

/// Per-sitting verdicts (D85): holder frames scanned in one sitting share a mirror state, as a
/// strip's frames do. `frames`, in scan order (`None`: not read). A sitting is a run of
/// consecutive holder frames, each shot at most [`SITTING_GAP`] after the one before (a frame
/// with holes, an unread frame or a missing time ends it). When at least [`SITTING_READERS`] of its
/// frames decide and every one of them decides the same way, its frames between them and up to
/// [`STRIP_SPAN`] frames beyond the first and the last take that decision; one dissenting frame
/// and the sitting decides nothing (the test roll has a sitting of both: 0239–0290). Not the whole
/// sitting: one can hold more than one roll (frames 0157–0200 of the test roll: 44 frames, two rolls, read only on
/// a shirt's print in 0170–0171).
pub fn sitting_verdicts(frames: &[Option<Sitting>]) -> Vec<Option<bool>> {
    let n = frames.len();
    let mut out = vec![None; n];
    let mut i = 0;
    while i < n {
        let Some(f) = frames[i].filter(|f| f.holder) else {
            i += 1;
            continue;
        };
        let mut end = i + 1;
        let mut last = f.taken;
        while end < n {
            let Some(g) = frames[end].filter(|g| g.holder) else {
                break;
            };
            match (last, g.taken) {
                (Some(a), Some(b)) if (b - a).abs() <= SITTING_GAP => {}
                _ => break,
            }
            last = g.taken;
            end += 1;
        }
        let readers: Vec<(usize, bool)> = (i..end)
            .filter_map(|j| frames[j].and_then(|f| f.own).map(|v| (j, v)))
            .collect();
        if readers.len() >= SITTING_READERS && readers.iter().all(|r| r.1 == readers[0].1) {
            let first = readers[0].0.saturating_sub(STRIP_SPAN).max(i);
            let last = (readers[readers.len() - 1].0 + STRIP_SPAN).min(end - 1);
            for j in first..=last {
                if frames[j].is_some_and(|f| f.own.is_none()) {
                    out[j] = Some(readers[0].1);
                }
            }
        }
        i = end;
    }
    out
}

/// The roll's verdict: every frame's votes together, 80 % one way (`None` otherwise). Stricter than
/// a frame's: a folder can hold strips scanned both ways (one 161-frame test roll: 18 read correctly, 41
/// mirrored), and a 70 % roll verdict flipped correct frames there.
pub fn roll_verdict(frames: &[EdgePrint]) -> Option<bool> {
    let votes = frames.iter().map(|e| e.votes).sum();
    let m = frames.iter().map(|e| e.mirrored).sum();
    let c = frames.iter().map(|e| e.correct).sum();
    verdict(votes, m, c, STRONG_VOTES, 0.8)
}

/// Votes a frame needs before the roll's verdict applies to it (fewer: no edge print to speak of).
pub const PRINT_VOTES: usize = 2;

/// 8-connected components: (x0, y0, x1, y1, area).
fn components8(mask: &[bool], w: usize, h: usize) -> Vec<(usize, usize, usize, usize, usize)> {
    let mut seen = vec![false; w * h];
    let mut out = vec![];
    let mut stack = vec![];
    for i in 0..w * h {
        if !mask[i] || seen[i] {
            continue;
        }
        let (mut x0, mut y0, mut x1, mut y1, mut area) = (usize::MAX, usize::MAX, 0, 0, 0);
        seen[i] = true;
        stack.push(i);
        while let Some(j) = stack.pop() {
            let (x, y) = (j % w, j / w);
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x + 1);
            y1 = y1.max(y + 1);
            area += 1;
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                        continue;
                    }
                    let k = ny as usize * w + nx as usize;
                    if mask[k] && !seen[k] {
                        seen[k] = true;
                        stack.push(k);
                    }
                }
            }
        }
        out.push((x0, y0, x1, y1, area));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handed_letters_vote_and_symmetric_ones_do_not() {
        // as drawn against mirrored, at both template weights (a line's rotation is decided
        // before this comparison)
        for w in WEIGHTS {
            for c in "FPR4257NSZLJ".chars() {
                let mut g = raster(c, w);
                normalise(&mut g);
                let f = fit(&g);
                assert!(f[0] > f[2] + 0.06, "{c} ({w}): {f:?}");
                let mut m = mirror_h(&raster(c, w));
                normalise(&mut m);
                let f = fit(&m);
                assert!(f[2] > f[0] + 0.06, "mirrored {c} ({w}): {f:?}");
            }
            for c in "08".chars() {
                let mut g = raster(c, w);
                normalise(&mut g);
                let f = fit(&g);
                assert!((f[0] - f[2]).abs() < 0.06, "{c} ({w}): {f:?}");
            }
        }
    }
}
