//! The print stage: our own model of exposing a chosen colour paper or B&W paper with the
//! negative, then viewing the print (D76–D81). All numbers here are our own representative values
//! chosen from physics and from the kinds of figures manufacturers publish (characteristic curves,
//! spectral dye densities, image tone and base tint descriptions); none is transcribed from another
//! converter, and none is a measured curve of a named product.
//!
//! The stage works on the display value the tone curve produced, so the tone profile and sliders
//! stay in charge of the tonal scale:
//!
//! 1. **Density.** Each channel's display value is read back as the reflection density a perfect
//!    neutral print would need to show it: `d = −log10(linear)`.
//! 2. **Layers.** Each paper layer (cyan dye from the red-sensitive layer, magenta from green,
//!    yellow from blue) turns that density into dye with its own contrast, its own toe and shoulder
//!    (crossovers: a layer that runs short in the shadows tints them), and the print's interimage
//!    separation (how far a colour's dyes spread from the neutral).
//! 3. **Dyes.** Real dyes absorb outside their own band (cyan absorbs some green, magenta some blue).
//!    The printer is grey-balanced: each layer's exposure is set so a neutral prints neutral, which
//!    a per-layer factor can do but a matrix cannot. So neutrals come out exactly as the tone curve
//!    made them, and colours pick up the unwanted absorptions: saturated colours print denser and
//!    shift in hue, the subtractive look of a print.
//! 4. **Viewing.** A printer filtration cast, the paper base's tint and the paper's maximum density
//!    (its deepest black), then back to display values.
//!
//! B&W prints ([`BwPrint`]) use the same density view with a silver image: a paper grade, a
//! maximum density, a base tint and an image tone (the colour of the silver), and toners that turn
//! silver into silver sulfide (sepia, from the highlights down) or silver selenide (selenium, from
//! the shadows up, deepening the blacks).

use crate::color::LookDef;
use crate::tone::smoothstep;
use lightcraft_color::transfer::{linear_to_srgb, srgb_to_linear};
use serde::{Deserialize, Serialize};

/// Density of an 18 % grey: the pivot for contrast and layer gamma.
pub const D_MID: f32 = 0.745;
/// Densities below this roll off softly toward 0 (paper white), so a contrast above 1 never clips
/// the whites.
const TOE: f32 = 0.1;
/// Soft black limit of the colour print stages that raise contrast: well past a real colour
/// paper's maximum density (about 2.0–2.6 Status A in the published curves), because the tone
/// curve has already placed black; it only keeps print contrast from crushing deep shadows to 0.
pub const PRINT_DMAX: f32 = 3.2;
/// Deepest density read from a display value (linear 1e-4).
const D_FLOOR_LIN: f32 = 1e-4;

/// Reflection density of a display value (sRGB-encoded).
#[inline]
pub fn density_of(y: f32) -> f32 {
    -srgb_to_linear(y.min(1.5)).max(D_FLOOR_LIN).log10()
}

/// Display value (sRGB-encoded) of a reflection density.
#[inline]
pub fn display_of(d: f32) -> f32 {
    linear_to_srgb(10f32.powf(-d))
}

/// Lightest density a print reaches (display 254 of 255): the toe approaches it, never passes.
const D_WHITE: f32 = 0.0035;

/// Soft white: identity above [`TOE`], an exponential approach to [`D_WHITE`] below (slope 1 at
/// the join), so no channel clips at white.
#[inline]
fn toe(x: f32) -> f32 {
    if x >= TOE {
        x
    } else {
        let k = TOE - D_WHITE;
        D_WHITE + k * ((x - TOE) / k).exp()
    }
}

/// Soft display white for the sector tweaks' lightness: identity up to 0.92, then a smooth
/// approach to 0.99 (a lighter colour never clips).
#[inline]
fn soft_white(v: f32) -> f32 {
    const K: f32 = 0.92;
    const TOP: f32 = 0.99;
    if v <= K {
        v
    } else {
        K + (TOP - K) * ((v - K) / (TOP - K)).tanh()
    }
}

/// Soft maximum density: identity well below `dmax`, approaching it above (a print cannot get
/// blacker than its paper's Dmax).
#[inline]
fn shoulder(x: f32, dmax: f32) -> f32 {
    if !dmax.is_finite() || x <= 0.0 {
        return x;
    }
    x / (1.0 + (x / dmax).powi(6)).powf(1.0 / 6.0)
}

/// A colour print stage: a paper and its printing (our own parameters).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrintStage {
    /// Interimage separation: dye deviation from the pixel's neutral density × this.
    pub separation: f32,
    /// Neutral print contrast around [`D_MID`] (1 = the tone curve's contrast).
    pub contrast: f32,
    /// Per-layer contrast relative to neutral (cyan, magenta, yellow), e.g. 0.05 = 5 % steeper.
    pub layer_gamma: [f32; 3],
    /// Per-layer extra dye in the deep shadows (neutral density 1.0 → 2.0): a toe/shoulder
    /// crossover. Negative magenta = greenish shadows.
    pub shadow_dye: [f32; 3],
    /// Per-layer extra dye in the highlights (neutral density below 0.6).
    pub highlight_dye: [f32; 3],
    /// Unwanted absorptions: `unwanted[channel][dye]`, channel R, G, B, dye C, M, Y (the diagonal
    /// is ignored; each dye's own band is 1).
    pub unwanted: [[f32; 3]; 3],
    /// Paper maximum density (`f32::INFINITY`: no limit beyond the tone curve's black).
    pub dmax: f32,
    /// Printer filtration cast, density per channel (R, G, B); half of it reaches paper white.
    pub cast: [f32; 3],
    /// Paper base tint, density per channel (relative to display white).
    pub base: [f32; 3],
    /// Scanner-style hue corrections after the print (our own sector tweaks).
    pub hue: Option<LookDef>,
}

impl PrintStage {
    /// A stage that changes nothing (the base for the definitions below).
    pub const IDENTITY: PrintStage = PrintStage {
        separation: 1.0,
        contrast: 1.0,
        layer_gamma: [0.0; 3],
        shadow_dye: [0.0; 3],
        highlight_dye: [0.0; 3],
        unwanted: [[0.0; 3]; 3],
        dmax: f32::INFINITY,
        cast: [0.0; 3],
        base: [0.0; 3],
        hue: None,
    };

    /// Precompute the grey-balanced dye matrix.
    pub fn compile(&self) -> CompiledPrint {
        let mut a = self.unwanted;
        for (i, row) in a.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        // grey balance: per-layer factors b with A·b = (1, 1, 1), so equal dyes print neutral
        let b = solve3(a, [1.0; 3]).unwrap_or([1.0; 3]);
        let m = [0, 1, 2].map(|r| [0, 1, 2].map(|c| a[r][c] * b[c]));
        CompiledPrint { s: *self, m }
    }
}

/// A [`PrintStage`] ready to run per pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompiledPrint {
    s: PrintStage,
    /// Grey-balanced dye matrix: integral density = m · dye.
    m: [[f32; 3]; 3],
}

impl CompiledPrint {
    /// Print one display value (sRGB-encoded) and view it.
    pub fn apply(&self, y: [f32; 3]) -> [f32; 3] {
        let s = &self.s;
        let d = y.map(density_of);
        let dn = (d[0] + d[1] + d[2]) / 3.0;
        let ws = smoothstep(dn - 1.0);
        let wh = smoothstep((0.6 - dn) / 0.5);
        let mut dye = [0f32; 3];
        for c in 0..3 {
            let x = dn + s.separation * (d[c] - dn);
            let x = D_MID + (x - D_MID) * s.contrast * (1.0 + s.layer_gamma[c]);
            let x = x + s.shadow_dye[c] * ws + s.highlight_dye[c] * wh;
            dye[c] = shoulder(toe(x), s.dmax);
        }
        let mut out = [0f32; 3];
        for (r, o) in out.iter_mut().enumerate() {
            let di = self.m[r][0] * dye[0] + self.m[r][1] * dye[1] + self.m[r][2] * dye[2];
            *o = display_of(toe(di + s.cast[r] * (1.0 - 0.5 * wh) + s.base[r]));
        }
        match &s.hue {
            Some(h) => h.apply(out).map(soft_white),
            None => out,
        }
    }
}

/// Solve a 3×3 linear system (Cramer's rule); `None` when singular.
fn solve3(a: [[f32; 3]; 3], v: [f32; 3]) -> Option<[f32; 3]> {
    let det = |m: [[f32; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(a);
    if d.abs() < 1e-6 {
        return None;
    }
    Some([0, 1, 2].map(|k| {
        let mut m = a;
        for r in 0..3 {
            m[r][k] = v[r];
        }
        det(m) / d
    }))
}

/// B&W paper (`ConvertOptions::bw_paper`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BwPaper {
    /// No paper: the scan's own grey scale (the default; unchanged).
    #[default]
    None,
    /// Neutral-black fibre paper: deep, neutral blacks on a natural white base.
    Neutral,
    /// Warm-tone (chlorobromide-type) paper: brown-black image on a cream base, a softer grade,
    /// a lower maximum density.
    Warm,
    /// Cold-tone paper: blue-black image on a bright, slightly blue-white base, a crisper grade,
    /// the deepest blacks.
    Cold,
}

impl BwPaper {
    pub const ALL: [BwPaper; 4] = [
        BwPaper::None,
        BwPaper::Neutral,
        BwPaper::Warm,
        BwPaper::Cold,
    ];

    /// The paper's (grade, maximum density, base tint, image tone, selenium response).
    fn params(self) -> PaperParams {
        match self {
            BwPaper::None => PaperParams {
                grade: 1.0,
                dmax: f32::INFINITY,
                base: [0.0; 3],
                tone: [0.0; 3],
                selenium: 1.0,
            },
            BwPaper::Neutral => PaperParams {
                grade: 1.1,
                dmax: 2.25,
                base: [0.0, 0.003, 0.01],
                tone: [-0.005, 0.0, 0.006],
                selenium: 1.0,
            },
            BwPaper::Warm => PaperParams {
                grade: 0.9,
                dmax: 2.05,
                base: [0.0, 0.014, 0.05],
                tone: [-0.045, -0.006, 0.07],
                selenium: 1.6,
            },
            BwPaper::Cold => PaperParams {
                grade: 1.1,
                dmax: 2.4,
                base: [0.008, 0.003, -0.006],
                tone: [0.03, 0.008, -0.035],
                selenium: 0.6,
            },
        }
    }
}

struct PaperParams {
    /// Contrast around mid grey (highlights kept).
    grade: f32,
    dmax: f32,
    /// Base tint, density per channel.
    base: [f32; 3],
    /// Image tone: the silver image's density per channel is `D × (1 + tone)`.
    tone: [f32; 3],
    /// How strongly selenium changes this paper's image colour (warm-tone papers the most).
    selenium: f32,
}

/// B&W toner (`ConvertOptions::bw_toner`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BwToner {
    #[default]
    None,
    /// Sulfide (sepia) toning: yellow-brown, from the highlights down; slightly lighter blacks.
    Sepia,
    /// Selenium toning: from the shadows up; deeper blacks, purple-brown on warm papers, a
    /// slight cool purple on neutral and cold papers.
    Selenium,
    /// Split: a partial sepia in the highlights, selenium in the shadows.
    Split,
}

impl BwToner {
    pub const ALL: [BwToner; 4] = [
        BwToner::None,
        BwToner::Sepia,
        BwToner::Selenium,
        BwToner::Split,
    ];
}

/// Silver sulfide's density per channel relative to silver (yellow-brown).
const SULFIDE: [f32; 3] = [-0.17, -0.06, 0.1];
/// Its maximum density relative to silver.
const SULFIDE_DMAX: f32 = 0.93;
/// Silver selenide's colour relative to silver (purple-brown).
const SELENIDE: [f32; 3] = [-0.045, 0.03, -0.01];
/// Its density gain (selenium deepens the blacks).
const SELENIDE_GAIN: f32 = 0.07;

/// A B&W print: paper and toner, ready to run per pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BwPrint {
    grade: f32,
    dmax: f32,
    base: [f32; 3],
    tone: [f32; 3],
    selenium: f32,
    toner: BwToner,
    /// 0..1.
    strength: f32,
}

impl BwPrint {
    /// `None` when neither a paper nor a toner is chosen (the scan's grey scale, unchanged).
    pub fn new(paper: BwPaper, toner: BwToner, strength: f64) -> Option<BwPrint> {
        let strength = (strength / 100.0).clamp(0.0, 1.0) as f32;
        if paper == BwPaper::None && (toner == BwToner::None || strength == 0.0) {
            return None;
        }
        let p = paper.params();
        Some(BwPrint {
            grade: p.grade,
            dmax: p.dmax,
            base: p.base,
            tone: p.tone,
            selenium: p.selenium,
            toner,
            strength,
        })
    }

    /// Print one grey display value (sRGB-encoded).
    pub fn apply(&self, y: f32) -> [f32; 3] {
        let d = density_of(y);
        // grade pivots at mid grey and fades out in the highlights, so paper white stays white
        let d = d + (self.grade - 1.0) * (d - D_MID) * smoothstep(d / 0.5);
        let d = shoulder(toe(d), self.dmax);
        let dmax = if self.dmax.is_finite() {
            self.dmax
        } else {
            2.4
        };
        let u = (d / dmax).clamp(0.0, 1.2);
        let s = self.strength;
        // toned fractions: sulfide from the highlights down, selenide from the shadows up
        let (f_sep, f_sel) = match self.toner {
            BwToner::None => (0.0, 0.0),
            BwToner::Sepia => (sepia_fraction(u, s), 0.0),
            BwToner::Selenium => (0.0, selenium_fraction(u, s)),
            // a partial bleach-and-sepia reaches the highlights and midtones, a short selenium
            // bath the shadows
            BwToner::Split => {
                let sel = selenium_fraction(u, 0.6 * s);
                (sepia_fraction(u, 0.6 * s) * (1.0 - sel), sel)
            }
        };
        let gain = (1.0 + SELENIDE_GAIN * f_sel) * (1.0 - (1.0 - SULFIDE_DMAX) * f_sep * u);
        [0, 1, 2].map(|c| {
            let tone = self.tone[c] + f_sep * SULFIDE[c] + f_sel * SELENIDE[c] * self.selenium;
            display_of(d * gain * (1.0 + tone) + self.base[c])
        })
    }
}

/// Share of the silver turned to sulfide at relative density `u` for strength `s` (highlights
/// first; full strength reaches the deepest shadows only partly).
#[inline]
fn sepia_fraction(u: f32, s: f32) -> f32 {
    if s <= 0.0 {
        return 0.0;
    }
    s.min(1.0) * smoothstep((1.35 * s - u) / 0.45 + 0.5)
}

/// Share turned to selenide (shadows first).
#[inline]
fn selenium_fraction(u: f32, s: f32) -> f32 {
    if s <= 0.0 {
        return 0.0;
    }
    smoothstep((u - (1.0 - 1.4 * s)) / 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn density_round_trip() {
        for y in [0.02f32, 0.1, 0.5, 0.9, 1.0] {
            assert!((display_of(density_of(y)) - y).abs() < 1e-4, "{y}");
        }
    }

    #[test]
    fn identity_stage_is_identity() {
        let p = PrintStage::IDENTITY.compile();
        for y in [[0.2f32, 0.4, 0.6], [0.9, 0.1, 0.3], [0.5; 3]] {
            let o = p.apply(y);
            for c in 0..3 {
                assert!((o[c] - y[c]).abs() < 2e-3, "{y:?} -> {o:?}");
            }
        }
    }

    #[test]
    fn grey_balance_keeps_neutrals_with_unwanted_absorptions() {
        let clean = PrintStage {
            separation: 1.2,
            ..PrintStage::IDENTITY
        };
        let p = PrintStage {
            unwanted: [[0.0, 0.08, 0.02], [0.2, 0.0, 0.1], [0.08, 0.18, 0.0]],
            ..clean
        }
        .compile();
        for v in [0.1f32, 0.3, 0.5, 0.8] {
            let o = p.apply([v; 3]);
            assert!(o.iter().all(|x| (x - v).abs() < 2e-3), "{v} -> {o:?}");
        }
        // subtractive: a red's own (red) light is dimmed by the magenta and yellow dyes' unwanted
        // red absorption, which block dyes would not have
        let red = [0.8f32, 0.2, 0.15];
        let (o, c) = (p.apply(red), clean.compile().apply(red));
        assert!(o[0] < c[0] - 0.01, "{o:?} vs {c:?}");
    }

    #[test]
    fn papers_and_toners_have_their_colours() {
        let lab = |p: [f32; 3]| {
            // b* sign proxy: blue vs red-green mean, a* proxy: red vs green
            ((p[0] - p[1]), (p[0] + p[1]) / 2.0 - p[2])
        };
        let mid = 0.45;
        let warm = BwPrint::new(BwPaper::Warm, BwToner::None, 100.0)
            .unwrap()
            .apply(mid);
        let cold = BwPrint::new(BwPaper::Cold, BwToner::None, 100.0)
            .unwrap()
            .apply(mid);
        assert!(lab(warm).1 > 0.01, "warm paper is yellow-brown: {warm:?}");
        assert!(lab(cold).1 < -0.01, "cold paper is blue: {cold:?}");
        let sepia = BwPrint::new(BwPaper::Neutral, BwToner::Sepia, 100.0)
            .unwrap()
            .apply(mid);
        assert!(lab(sepia).0 > 0.01 && lab(sepia).1 > 0.03, "{sepia:?}");
        // selenium deepens the blacks
        let black = 0.06;
        let n = BwPrint::new(BwPaper::Neutral, BwToner::None, 100.0)
            .unwrap()
            .apply(black);
        let se = BwPrint::new(BwPaper::Neutral, BwToner::Selenium, 100.0)
            .unwrap()
            .apply(black);
        assert!(crate::luma(se) < crate::luma(n), "{se:?} vs {n:?}");
        // strength 0 = the paper alone
        let a = BwPrint::new(BwPaper::Warm, BwToner::Sepia, 0.0)
            .unwrap()
            .apply(mid);
        let b = BwPrint::new(BwPaper::Warm, BwToner::None, 100.0)
            .unwrap()
            .apply(mid);
        assert_eq!(a, b);
        assert!(BwPrint::new(BwPaper::None, BwToner::None, 100.0).is_none());
        assert!(BwPrint::new(BwPaper::None, BwToner::Sepia, 0.0).is_none());
    }

    #[test]
    fn bw_prints_keep_white_and_order() {
        for paper in BwPaper::ALL {
            for toner in BwToner::ALL {
                let Some(p) = BwPrint::new(paper, toner, 100.0) else {
                    continue;
                };
                let mut prev = -1.0;
                for i in 0..=100 {
                    let y = i as f32 / 100.0;
                    let o = p.apply(y);
                    let l = crate::luma(o);
                    assert!(l >= prev - 1e-4, "{paper:?} {toner:?} not monotonic at {y}");
                    assert!(o.iter().all(|v| v.is_finite() && *v <= 1.0 + 1e-4));
                    prev = l;
                }
                // paper white stays close to white (only the base tint)
                assert!(crate::luma(p.apply(0.97)) > 0.93, "{paper:?} {toner:?}");
            }
        }
    }
}
