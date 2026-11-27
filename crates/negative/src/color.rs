//! Colour controls, all our own maths: colour models, WB modes and static mask presets, pre-saturation,
//! colour balance (shadows / mids / highs), saturation, looks with Amount, process modes and the
//! advanced WB options.
//!
//! Spaces: `t` is normalised density per channel (0 = black point, 1 = white point, before the tone
//! curve); `y` is the display-encoded output (sRGB-encoded values in [0, 1]).

use crate::luma;
use crate::print::{PRINT_DMAX, PrintStage};
use serde::{Deserialize, Serialize};

/// Colour model (`ConvertOptions::color_model`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ColorModel {
    /// Neutral, accurate starting point.
    #[default]
    Basic,
    /// Our warm lab-scanner look: stronger dye separation, teal blues, golden yellows, warm highlights.
    LabWarm,
    /// The same separation, less warm.
    LabNeutral,
    /// Black and white (luminance density).
    Bw,
    /// No colour model: no pre-saturation, no separation, no model hue tweaks.
    None,
}

impl ColorModel {
    pub fn parse(s: &str) -> Option<ColorModel> {
        Some(match s {
            "basic" => ColorModel::Basic,
            "lab-warm" => ColorModel::LabWarm,
            "lab-neutral" => ColorModel::LabNeutral,
            "bw" | "b+w" | "b&w" => ColorModel::Bw,
            "none" => ColorModel::None,
            _ => return None,
        })
    }

    /// Row-stochastic separation matrix applied to `t` (rows sum to 1, so neutrals stay neutral).
    pub fn separation(self) -> Option<[[f32; 3]; 3]> {
        match self {
            ColorModel::LabWarm | ColorModel::LabNeutral => Some([
                [1.10, -0.06, -0.04],
                [-0.05, 1.08, -0.03],
                [-0.02, -0.10, 1.12],
            ]),
            _ => None,
        }
    }

    /// Fixed midtone balance of the model, in `t` units (R, G, B).
    pub fn tint(self) -> [f32; 3] {
        match self {
            ColorModel::LabWarm => [0.012, 0.004, -0.012],
            _ => [0.0; 3],
        }
    }

    /// The model's own hue tweaks (scanner-style sector corrections), part of [`ColorModel::print`].
    pub fn look(self) -> Option<LookDef> {
        self.print().and_then(|p| p.hue)
    }

    /// The model's print stage (D77): how the lab renders the colours it scanned, as a paper and
    /// printing of our own (grey-balanced, so neutral greys stay where the tone curve put them,
    /// apart from the model's cast). `None` for Basic, B&W and None.
    pub fn print(self) -> Option<PrintStage> {
        // scanner-style sector corrections: teal blues (blue turned toward cyan), golden yellows
        // (yellow turned toward orange and richer); `k` scales them
        let lab_hue = |k: f32| LookDef {
            sectors: [
                (0.0, 1.0 + 0.04 * k, 0.0),
                (-4.0 * k, 1.0 + 0.08 * k, 0.0),
                (-7.0 * k, 1.0 + 0.12 * k, 0.02 * k),
                (2.0 * k, 1.0, 0.0),
                (-8.0 * k, 1.0 + 0.10 * k, 0.0),
                (-16.0 * k, 1.0 + 0.10 * k, 0.0),
                (0.0, 1.0, 0.0),
            ],
            global_sat: 1.0,
            neutral_purity: 0.0,
            shadow_tint: [0.0; 3],
        };
        let lab = PrintStage {
            separation: 1.18,
            // the lab's print contrast (its paper is graded for the negative's range)
            contrast: 1.12,
            dmax: PRINT_DMAX,
            // a consumer-paper dye set: cyan absorbs some green, magenta some blue
            unwanted: [[0.0, 0.05, 0.0], [0.12, 0.0, 0.05], [0.04, 0.10, 0.0]],
            ..PrintStage::IDENTITY
        };
        match self {
            ColorModel::LabWarm => Some(PrintStage {
                // warm printer filtration: more red and less blue light reach the eye
                cast: [-0.016, -0.002, 0.022],
                hue: Some(lab_hue(1.0)),
                ..lab
            }),
            ColorModel::LabNeutral => Some(PrintStage {
                cast: [-0.004, 0.0, 0.004],
                hue: Some(lab_hue(0.7)),
                ..lab
            }),
            _ => None,
        }
    }
}

/// White balance at conversion (`ConvertOptions::wb`). Auto modes use the frame's statistics; static
/// presets only remove the film base (shared bounds) plus our own fixed balance per stock family.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WbMode {
    /// Auto-Neutral: per-channel black and white points.
    #[default]
    Neutral,
    /// Static "Standard": remove the base only (shared luminance bounds), keep the scene's cast.
    #[serde(alias = "standard")]
    Base,
    /// Auto-Warm.
    Warm,
    /// Auto-Cool.
    Cool,
    /// Auto-AVG: per-channel points, then equal channel means (gray world).
    Avg,
    /// Auto-Mix: between Neutral and AVG, slightly warm.
    Mix,
    /// Static presets (our own values).
    Kodak,
    Fuji,
    CineT,
    CineD,
    /// Sprocket light: the bare backlight measured in the sprocket holes (D55). Negatives: density
    /// on the measured rebate base, shared points (the scene's cast is kept); positives and Edit
    /// Only: transmittance = scan / backlight. Falls back to Base, then Neutral, without holes
    /// (or light leaking past the film's edge in a holder, D71).
    Sprocket,
}

impl WbMode {
    pub const ALL: [WbMode; 11] = [
        WbMode::Neutral,
        WbMode::Base,
        WbMode::Warm,
        WbMode::Cool,
        WbMode::Avg,
        WbMode::Mix,
        WbMode::Kodak,
        WbMode::Fuji,
        WbMode::CineT,
        WbMode::CineD,
        WbMode::Sprocket,
    ];

    pub fn name(self) -> &'static str {
        match self {
            WbMode::Neutral => "neutral",
            WbMode::Base => "base",
            WbMode::Warm => "warm",
            WbMode::Cool => "cool",
            WbMode::Avg => "avg",
            WbMode::Mix => "mix",
            WbMode::Kodak => "kodak",
            WbMode::Fuji => "fuji",
            WbMode::CineT => "cine-t",
            WbMode::CineD => "cine-d",
            WbMode::Sprocket => "sprocket",
        }
    }

    pub fn parse(s: &str) -> Option<WbMode> {
        if s == "standard" {
            return Some(WbMode::Base);
        }
        WbMode::ALL.into_iter().find(|m| m.name() == s)
    }

    /// Per-channel black/white points (auto modes) or shared luminance points (static presets).
    pub fn per_channel_points(self) -> bool {
        matches!(
            self,
            WbMode::Neutral | WbMode::Warm | WbMode::Cool | WbMode::Avg | WbMode::Mix
        )
    }

    /// Fixed balance in `t` units (R, G, B), before Temp/Tint. Avg/Mix add a measured part.
    pub fn fixed_shift(self) -> [f64; 3] {
        match self {
            WbMode::Warm => [0.03, 0.0, -0.03],
            WbMode::Cool => [-0.03, 0.0, 0.03],
            WbMode::Mix => [0.012, 0.0, -0.012],
            WbMode::Kodak => [0.012, 0.0, -0.015],
            WbMode::Fuji => [-0.006, 0.008, 0.0],
            WbMode::CineT => [0.05, 0.0, -0.06],
            WbMode::CineD => [0.01, 0.0, -0.01],
            _ => [0.0; 3],
        }
    }

    /// Weight of the measured gray-world shift.
    pub fn avg_weight(self) -> f64 {
        match self {
            WbMode::Avg => 1.0,
            WbMode::Mix => 0.5,
            _ => 0.0,
        }
    }
}

/// Temp/Tint as a `t` shift: Temp + warms (R up, B down), Tint + is magenta (G down).
pub fn temp_tint_shift(temp: f64, tint: f64) -> [f64; 3] {
    let k = 0.001;
    [
        temp * k + tint * k * 0.5,
        -tint * k,
        -temp * k + tint * k * 0.5,
    ]
}

/// Inverse of [`temp_tint_shift`] (least squares): the Temp/Tint that best produce a shift.
pub fn shift_to_temp_tint(s: [f64; 3]) -> (f64, f64) {
    // remove the luminance-neutral part first; temp = (r - b)/2k, tint = ((r + b)/2 - g) / 1.5k
    let k = 0.001;
    let temp = (s[0] - s[2]) / (2.0 * k);
    let tint = ((s[0] + s[2]) / 2.0 - s[1]) / (1.5 * k);
    (temp, tint)
}

/// How a WB shift is distributed over luminance (`ConvertOptions::wb_density`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WbDensity {
    /// Only add (shift − min).
    Add,
    /// Luminance-neutral (shift − mean).
    #[default]
    Neutral,
    /// Only subtract (shift − max).
    Subtract,
}

impl WbDensity {
    pub fn apply(self, s: [f64; 3]) -> [f64; 3] {
        let r = match self {
            WbDensity::Add => s.iter().cloned().fold(f64::MAX, f64::min),
            WbDensity::Neutral => (s[0] + s[1] + s[2]) / 3.0,
            WbDensity::Subtract => s.iter().cloned().fold(f64::MIN, f64::max),
        };
        s.map(|v| v - r)
    }
}

/// Where along the tonal range a WB shift acts (`ConvertOptions::wb_type`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WbType {
    #[default]
    LinearFixed,
    /// Proportional to each channel's own density range.
    LinearDynamic,
    MidtoneWeighted,
    HighlightWeighted,
    ShadowWeighted,
}

impl WbType {
    #[inline]
    pub fn weight(self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self {
            WbType::LinearFixed | WbType::LinearDynamic => 1.0,
            WbType::MidtoneWeighted => 4.0 * t * (1.0 - t),
            WbType::HighlightWeighted => t,
            WbType::ShadowWeighted => 1.0 - t,
        }
    }
}

/// Colour process (`ConvertOptions::color_process`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ColorProcess {
    /// The tone curve on each channel: vivid, curve-driven saturation and hue shifts.
    Classic,
    /// The tone curve on luminance; colour carried as a slope-scaled deviation: cleaner neutrals,
    /// steadier hues.
    #[default]
    Refined,
}

/// Highlight/shadow toning style (`ConvertOptions::toning`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Toning {
    /// Offsets on the output.
    #[default]
    Standard,
    /// Offsets on normalised density, before the curve (stronger, print-like).
    Vintage,
}

/// What happens to colours pushed out of [0, 1] (`ConvertOptions::clip_method`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ClipMethod {
    /// Clamp each channel.
    Linear,
    /// Pull the colour toward its luminance until it fits (keeps hue).
    #[default]
    ProtectColor,
}

/// Process order (`ConvertOptions::process_order`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProcessOrder {
    /// WB and colour model on density, then the tone curve.
    #[default]
    ColorsFirst,
    /// Tone curve first, then the WB shift on the output.
    TonesFirst,
}

/// Look (`ConvertOptions::look`), with `look_amount` 0..2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Look {
    #[default]
    None,
    /// Truer blues, natural greens and skin, less cyan.
    Natural,
    /// Richer colour, purer neutrals, peachier skin, bluer skies, less cherry reds.
    Lab,
    /// Print-like: saturated colours denser, greenish shadows.
    Print,
    /// Clean contrast: saturated colours lighter, bright neutrals.
    Clean,
}

impl Look {
    pub fn parse(s: &str) -> Option<Look> {
        Some(match s {
            "none" => Look::None,
            "natural" => Look::Natural,
            "lab" => Look::Lab,
            "print" => Look::Print,
            "clean" => Look::Clean,
            _ => return None,
        })
    }

    /// The look's hue/saturation part (its sector tweaks), part of [`Look::print`].
    pub fn def(self) -> Option<LookDef> {
        self.print().and_then(|p| p.hue)
    }

    /// The look as a print stage plus sector tweaks (D78). Sectors: red 0°, orange 30°, yellow 60°,
    /// green 120°, cyan 180°, blue 240°, magenta 300° (RGB hue): (hue shift in degrees, saturation
    /// factor, lightness shift per unit chroma). A positive shift turns red toward yellow, cyan
    /// toward blue.
    pub fn print(self) -> Option<PrintStage> {
        let none = (0.0, 1.0, 0.0);
        Some(match self {
            Look::None => return None,
            // truer blues (cyan-leaning blues turned toward blue), less cyan, natural greens and
            // skin: a little less separation than the scan, no added density
            Look::Natural => PrintStage {
                separation: 0.85,
                contrast: 0.92,
                hue: Some(LookDef {
                    sectors: [
                        none,
                        (2.0, 0.96, 0.0),
                        (4.0, 0.92, 0.0),
                        (6.0, 0.86, 0.0),
                        (14.0, 0.8, 0.0),
                        (8.0, 1.0, 0.0),
                        none,
                    ],
                    global_sat: 1.0,
                    neutral_purity: 0.0,
                    shadow_tint: [0.0; 3],
                }),
                ..PrintStage::IDENTITY
            },
            // richer colour, purer neutrals, peachier skin (orange lighter, toward yellow), less
            // cyan sky (cyan and blue toward blue), less cherry red (red toward orange)
            Look::Lab => PrintStage {
                separation: 1.2,
                contrast: 1.12,
                dmax: PRINT_DMAX,
                unwanted: [[0.0, 0.05, 0.0], [0.10, 0.0, 0.04], [0.03, 0.08, 0.0]],
                hue: Some(LookDef {
                    sectors: [
                        (8.0, 0.94, 0.0),
                        (4.0, 0.96, 0.10),
                        (0.0, 1.03, 0.02),
                        (0.0, 1.02, 0.0),
                        (14.0, 0.82, 0.0),
                        (6.0, 1.06, 0.0),
                        (-4.0, 0.95, 0.0),
                    ],
                    global_sat: 1.14,
                    neutral_purity: 0.6,
                    shadow_tint: [0.0; 3],
                }),
                ..PrintStage::IDENTITY
            },
            // subtractive print colour (a paper dye set with strong unwanted absorptions, so
            // saturated colours print denser), print contrast, greenish shadows (the magenta
            // layer runs short in the toe)
            Look::Print => PrintStage {
                separation: 1.3,
                contrast: 1.18,
                dmax: PRINT_DMAX,
                shadow_dye: [0.03, -0.2, -0.01],
                unwanted: [[0.0, 0.08, 0.0], [0.22, 0.0, 0.08], [0.08, 0.18, 0.0]],
                // what the subtractive dyes do to a colour's lightness that grey balance cannot
                // undo: the more saturated, the denser
                hue: Some(LookDef {
                    sectors: [
                        (0.0, 1.0, -0.14),
                        (0.0, 1.0, -0.08),
                        (0.0, 1.0, -0.06),
                        (0.0, 1.0, -0.12),
                        (0.0, 1.0, -0.10),
                        (0.0, 1.0, -0.14),
                        (0.0, 1.0, -0.12),
                    ],
                    global_sat: 1.0,
                    neutral_purity: 0.0,
                    shadow_tint: [0.0; 3],
                }),
                ..PrintStage::IDENTITY
            },
            // clean contrast, more luminosity (block dyes: saturated colours print lighter, as an
            // additive display shows them), bright, pure neutrals
            Look::Clean => PrintStage {
                separation: 1.08,
                contrast: 1.1,
                dmax: PRINT_DMAX,
                // a lighter print: brighter neutrals and colours (half of it at paper white)
                cast: [-0.05; 3],
                unwanted: [
                    [0.0, -0.08, -0.03],
                    [-0.10, 0.0, -0.06],
                    [-0.03, -0.10, 0.0],
                ],
                hue: Some(LookDef {
                    sectors: [
                        (0.0, 1.0, 0.12),
                        (0.0, 1.0, 0.12),
                        (0.0, 1.0, 0.10),
                        (0.0, 1.0, 0.12),
                        (0.0, 1.0, 0.12),
                        (0.0, 1.0, 0.10),
                        (0.0, 1.0, 0.12),
                    ],
                    global_sat: 1.0,
                    neutral_purity: 0.8,
                    shadow_tint: [0.0; 3],
                }),
                ..PrintStage::IDENTITY
            },
        })
    }
}

/// A look: per-hue sector tweaks plus global terms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LookDef {
    /// (hue shift °, saturation ×, lightness shift per unit chroma) at 0, 30, 60, 120, 180, 240, 300°.
    pub sectors: [(f32, f32, f32); 7],
    pub global_sat: f32,
    /// 0..1: how much near-neutral colours (chroma < 0.06) are pulled to gray.
    pub neutral_purity: f32,
    /// Additive tint in deep shadows.
    pub shadow_tint: [f32; 3],
}

const SECTOR_HUES: [f32; 7] = [0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 300.0];

impl LookDef {
    fn at_hue(&self, h: f32) -> (f32, f32, f32) {
        // piecewise linear over the (cyclic) sector hues
        let h = h.rem_euclid(360.0);
        for i in 0..7 {
            let (h0, h1) = (
                SECTOR_HUES[i],
                if i == 6 { 360.0 } else { SECTOR_HUES[i + 1] },
            );
            if h >= h0 && h <= h1 {
                let w = (h - h0) / (h1 - h0);
                let a = self.sectors[i];
                let b = self.sectors[(i + 1) % 7];
                return (
                    a.0 + (b.0 - a.0) * w,
                    a.1 + (b.1 - a.1) * w,
                    a.2 + (b.2 - a.2) * w,
                );
            }
        }
        (0.0, 1.0, 0.0)
    }

    /// Apply to a display value.
    pub fn apply(&self, y: [f32; 3]) -> [f32; 3] {
        let l = luma(y);
        let d = [y[0] - l, y[1] - l, y[2] - l];
        let chroma = d[0].max(d[1]).max(d[2]) - d[0].min(d[1]).min(d[2]);
        let mut out = y;
        if chroma > 1e-5 {
            let h = hue_deg(y);
            let (dh, sat, dl) = self.at_hue(h);
            let mut d2 = rotate_hue(d, dh);
            let mut s = sat * self.global_sat;
            if self.neutral_purity > 0.0 && chroma < 0.06 {
                s *= 1.0 - self.neutral_purity * (1.0 - chroma / 0.06);
            }
            d2 = d2.map(|v| v * s);
            let l2 = l + dl * chroma;
            out = [l2 + d2[0], l2 + d2[1], l2 + d2[2]];
        }
        if self.shadow_tint != [0.0; 3] {
            let w = (1.0 - l / 0.3).clamp(0.0, 1.0);
            for c in 0..3 {
                out[c] += self.shadow_tint[c] * w;
            }
        }
        out
    }
}

/// RGB hue angle in degrees (0 = red, 120 = green, 240 = blue).
pub fn hue_deg(p: [f32; 3]) -> f32 {
    let x = 2.0 * p[0] - p[1] - p[2];
    let y = 3f32.sqrt() * (p[1] - p[2]);
    y.atan2(x).to_degrees().rem_euclid(360.0)
}

/// Rotate a chroma vector about the neutral axis by `deg` (positive = increasing [`hue_deg`]: red → yellow).
pub fn rotate_hue(d: [f32; 3], deg: f32) -> [f32; 3] {
    if deg == 0.0 {
        return d;
    }
    // Rodrigues rotation about (1,1,1)/√3
    let (s, c) = deg.to_radians().sin_cos();
    let k = 1.0 / 3f32.sqrt();
    let kxv = [k * (d[2] - d[1]), k * (d[0] - d[2]), k * (d[1] - d[0])];
    // k·v term: d is (nearly) orthogonal to the axis, keep it anyway for exactness
    let kv = k * (d[0] + d[1] + d[2]);
    [0, 1, 2].map(|i| d[i] * c + kxv[i] * s + k * kv * (1.0 - c))
}

/// Opponent-axis channel deltas for the balance sliders: + is red / green / yellow.
pub fn balance_delta(cyan_red: f32, magenta_green: f32, blue_yellow: f32) -> [f32; 3] {
    [
        cyan_red - magenta_green * 0.5 + blue_yellow * 0.5,
        -cyan_red * 0.5 + magenta_green + blue_yellow * 0.5,
        -cyan_red * 0.5 - magenta_green * 0.5 - blue_yellow,
    ]
}

/// Highlight / shadow masks for a luminance with a Range (0..100; higher reaches further).
#[inline]
pub fn highs_mask(l: f32, range: f32) -> f32 {
    let r = 0.1 + 0.8 * (range / 100.0).clamp(0.0, 1.0);
    crate::tone::smoothstep((l - (1.0 - r)) / r)
}

#[inline]
pub fn shadows_mask(l: f32, range: f32) -> f32 {
    let r = 0.1 + 0.8 * (range / 100.0).clamp(0.0, 1.0);
    crate::tone::smoothstep((r - l) / r)
}

/// Bring a colour into [0, 1].
#[inline]
pub fn clip(y: [f32; 3], m: ClipMethod) -> [f32; 3] {
    match m {
        ClipMethod::Linear => y.map(|v| v.clamp(0.0, 1.0)),
        ClipMethod::ProtectColor => {
            if y.iter().all(|v| (0.0..=1.0).contains(v)) {
                return y;
            }
            let l = luma(y).clamp(0.0, 1.0);
            let mut k = 1.0f32;
            for &v in &y {
                let d = v - l;
                if v > 1.0 && d > 0.0 {
                    k = k.min((1.0 - l) / d);
                } else if v < 0.0 && d < 0.0 {
                    k = k.min(l / -d);
                }
            }
            let k = k.clamp(0.0, 1.0);
            y.map(|v| (l + (v - l) * k).clamp(0.0, 1.0))
        }
    }
}

/// Saturation slider level (1..10, 5 = unchanged) as a factor.
pub fn saturation_factor(level: f64) -> f64 {
    (1.0 + 0.1 * (level - 5.0)).max(0.0)
}

/// Pre-saturation (0..10, NLP-style default 3) as a factor on normalised-density deviations.
pub fn pre_saturation_factor(level: f64) -> f64 {
    (1.0 + 0.1 * level).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hue_rotation_keeps_neutral_and_turns() {
        let d = [0.2, -0.1, -0.1];
        let r = rotate_hue(d, 120.0);
        // red rotated by 120° lands on green
        assert!(
            (r[1] - 0.2).abs() < 1e-5 && (r[0] + 0.1).abs() < 1e-5,
            "{r:?}"
        );
        assert_eq!(rotate_hue([0.0; 3], 30.0), [0.0; 3]);
        assert!((hue_deg([1.0, 0.0, 0.0]) - 0.0).abs() < 1e-3);
        assert!((hue_deg([0.0, 0.0, 1.0]) - 240.0).abs() < 1e-3);
    }

    #[test]
    fn looks_keep_neutrals() {
        for l in [Look::Natural, Look::Lab, Look::Clean] {
            let Some(d) = l.def() else { continue };
            let y = d.apply([0.5, 0.5, 0.5]);
            assert!(y.iter().all(|v| (v - 0.5).abs() < 1e-6), "{l:?} {y:?}");
        }
    }

    #[test]
    fn temp_tint_round_trip() {
        let s = temp_tint_shift(25.0, -10.0);
        let (t, n) = shift_to_temp_tint(s);
        assert!(
            (t - 25.0).abs() < 1e-9 && (n + 10.0).abs() < 1e-9,
            "{t} {n}"
        );
    }

    #[test]
    fn protect_color_keeps_hue() {
        let y = clip([1.3, 0.6, 0.2], ClipMethod::ProtectColor);
        assert!(y.iter().all(|v| (0.0..=1.0).contains(v)));
        let h0 = hue_deg([1.3, 0.6, 0.2]);
        assert!((hue_deg(y) - h0).abs() < 0.5);
    }

    #[test]
    fn balance_axes() {
        let d = balance_delta(0.0, 0.0, 10.0);
        assert!(d[2] < 0.0 && d[0] > 0.0, "yellow lowers blue");
        let n = balance_delta(3.0, -2.0, 1.0);
        assert!(
            (n[0] + n[1] + n[2]).abs() < 1e-6,
            "balance is luminance-neutral in sum"
        );
    }
}
