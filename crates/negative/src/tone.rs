//! Tone: the profile families (Lab ×7, Linear ×3, Cinematic ×4) and the tone sliders.
//!
//! All curves are our own maths. A profile is a [`CurveParams`]: a power on normalised density, a
//! contrast slope around a pivot (optionally different in shadows and highlights), asymptotic
//! toe/shoulder knees (softplus) and a midtone S, mapped into soft output black/white points.
//! `LabStandard` is fitted to the author's reference B&W renders (refit for the 5 %
//! border buffer in D21).

use serde::{Deserialize, Serialize};

/// Tone profile (`ConvertOptions::tone_profile`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ToneProfile {
    /// Midtone contrast, slightly lifted blacks, slightly lowered whites (playhouse fit).
    #[default]
    LabStandard,
    LabSoft,
    LabHard,
    LabHighlightHard,
    LabHighlightSoft,
    LabShadowHard,
    LabShadowSoft,
    /// Straight line between the points with a paper-like midtone lift (B&W).
    LinearGamma,
    /// Straight line to full black and white (consumer film).
    LinearDeep,
    /// Straight, with headroom at both ends.
    LinearFlat,
    /// Log-style: low-contrast shadows and mids, steep highlights (cine film).
    Cinematic,
    CinematicLog,
    CinematicRich,
    CinematicFlat,
    /// The curve fields of `ConvertOptions` (gamma, pivot, contrast, s_curve, ...) as given.
    Custom,
}

impl ToneProfile {
    pub const ALL: [ToneProfile; 15] = [
        ToneProfile::LabStandard,
        ToneProfile::LabSoft,
        ToneProfile::LabHard,
        ToneProfile::LabHighlightHard,
        ToneProfile::LabHighlightSoft,
        ToneProfile::LabShadowHard,
        ToneProfile::LabShadowSoft,
        ToneProfile::LinearGamma,
        ToneProfile::LinearDeep,
        ToneProfile::LinearFlat,
        ToneProfile::Cinematic,
        ToneProfile::CinematicLog,
        ToneProfile::CinematicRich,
        ToneProfile::CinematicFlat,
        ToneProfile::Custom,
    ];

    pub fn name(self) -> &'static str {
        match self {
            ToneProfile::LabStandard => "lab-standard",
            ToneProfile::LabSoft => "lab-soft",
            ToneProfile::LabHard => "lab-hard",
            ToneProfile::LabHighlightHard => "lab-highlight-hard",
            ToneProfile::LabHighlightSoft => "lab-highlight-soft",
            ToneProfile::LabShadowHard => "lab-shadow-hard",
            ToneProfile::LabShadowSoft => "lab-shadow-soft",
            ToneProfile::LinearGamma => "linear-gamma",
            ToneProfile::LinearDeep => "linear-deep",
            ToneProfile::LinearFlat => "linear-flat",
            ToneProfile::Cinematic => "cinematic",
            ToneProfile::CinematicLog => "cinematic-log",
            ToneProfile::CinematicRich => "cinematic-rich",
            ToneProfile::CinematicFlat => "cinematic-flat",
            ToneProfile::Custom => "custom",
        }
    }

    pub fn parse(s: &str) -> Option<ToneProfile> {
        ToneProfile::ALL.into_iter().find(|p| p.name() == s)
    }

    /// The profile's curve. `Custom` returns `None` (the caller uses the option fields).
    pub fn params(self) -> Option<CurveParams> {
        let lab = CurveParams::LAB_STANDARD;
        let lin = CurveParams {
            auto_gamma: false,
            gamma: 1.0,
            pivot: 0.5,
            contrast: 1.0,
            shadow_contrast: 1.0,
            highlight_contrast: 1.0,
            s_curve: 0.0,
            k_lo: 60.0,
            k_hi: 60.0,
            black: 0.0,
            white: 1.0,
            brightness_target: 0.42,
        };
        Some(match self {
            ToneProfile::LabStandard => lab,
            ToneProfile::LabSoft => CurveParams {
                contrast: lab.contrast * 0.86,
                s_curve: 0.12,
                ..lab
            },
            ToneProfile::LabHard => CurveParams {
                contrast: lab.contrast * 1.15,
                s_curve: 0.40,
                ..lab
            },
            ToneProfile::LabHighlightHard => CurveParams {
                highlight_contrast: 1.2,
                ..lab
            },
            ToneProfile::LabHighlightSoft => CurveParams {
                highlight_contrast: 0.82,
                k_hi: 20.0,
                ..lab
            },
            ToneProfile::LabShadowHard => CurveParams {
                shadow_contrast: 1.2,
                ..lab
            },
            ToneProfile::LabShadowSoft => CurveParams {
                shadow_contrast: 0.82,
                k_lo: 20.0,
                ..lab
            },
            ToneProfile::LinearGamma => CurveParams {
                gamma: 1.15,
                black: 0.02,
                white: 0.98,
                ..lin
            },
            ToneProfile::LinearDeep => CurveParams {
                contrast: 1.12,
                pivot: 0.45,
                ..lin
            },
            ToneProfile::LinearFlat => CurveParams {
                contrast: 0.85,
                black: 0.06,
                white: 0.94,
                ..lin
            },
            ToneProfile::Cinematic => CurveParams {
                pivot: 0.40,
                contrast: lab.contrast * 0.95,
                shadow_contrast: 0.80,
                highlight_contrast: 1.25,
                s_curve: 0.10,
                black: 0.04,
                ..lab
            },
            ToneProfile::CinematicLog => CurveParams {
                pivot: 0.40,
                contrast: lab.contrast * 0.75,
                shadow_contrast: 0.85,
                highlight_contrast: 1.15,
                s_curve: 0.0,
                black: 0.08,
                white: 0.95,
                ..lab
            },
            ToneProfile::CinematicRich => CurveParams {
                pivot: 0.40,
                contrast: lab.contrast * 1.1,
                shadow_contrast: 0.85,
                highlight_contrast: 1.25,
                s_curve: 0.20,
                ..lab
            },
            ToneProfile::CinematicFlat => CurveParams {
                pivot: 0.40,
                contrast: lab.contrast * 0.8,
                shadow_contrast: 0.80,
                highlight_contrast: 1.10,
                s_curve: 0.0,
                black: 0.07,
                white: 0.93,
                ..lab
            },
            ToneProfile::Custom => return None,
        })
    }
}

/// One tone curve.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CurveParams {
    /// Median-anchored auto-brightness instead of the fixed `gamma`.
    pub auto_gamma: bool,
    pub gamma: f64,
    pub brightness_target: f64,
    pub pivot: f64,
    pub contrast: f64,
    /// Contrast multipliers below / above the pivot (1 = symmetric).
    pub shadow_contrast: f64,
    pub highlight_contrast: f64,
    pub s_curve: f64,
    /// Toe and shoulder knee sharpness (softplus k).
    pub k_lo: f64,
    pub k_hi: f64,
    /// Output black / white points.
    pub black: f64,
    pub white: f64,
}

impl CurveParams {
    /// Fitted (2026-10-08) to the author's reference B&W renders with the default 5 % border buffer
    /// (a pooled robust least-squares fit); knee k kept at 40.
    pub const LAB_STANDARD: CurveParams = CurveParams {
        auto_gamma: false,
        gamma: 0.9986,
        brightness_target: 0.42,
        pivot: 0.4250,
        contrast: 0.7503,
        shadow_contrast: 1.0,
        highlight_contrast: 1.0,
        s_curve: 0.2401,
        k_lo: 40.0,
        k_hi: 40.0,
        black: 10.0 / 255.0,
        white: 245.0 / 255.0,
    };
}

/// numpy float32 `logaddexp(0, y)`.
fn logaddexp0(y: f32) -> f32 {
    if y == 0.0 {
        return std::f32::consts::LN_2;
    }
    let tmp = -y; // x - y with x = 0
    if tmp > 0.0 {
        (-tmp).exp().ln_1p()
    } else {
        y + tmp.exp().ln_1p()
    }
}

#[inline]
pub(crate) fn softplus(x: f32, k: f32) -> f32 {
    logaddexp0(x * k) / k
}

/// A curve ready to evaluate (float32, the same arithmetic as `negconvert.soft_tone` when the
/// shadow/highlight contrasts are 1 and both knees are equal).
#[derive(Clone, Copy, Debug)]
pub struct Curve {
    pub pivot: f32,
    pub contrast: f32,
    pub sc: f32,
    pub hc: f32,
    pub s: f32,
    pub k_lo: f32,
    pub k_hi: f32,
    pub black: f32,
    pub white: f32,
}

impl Curve {
    pub fn eval(&self, t: f32) -> f32 {
        let d = t - self.pivot;
        let mut t = if self.sc == 1.0 && self.hc == 1.0 {
            0.5 + d * self.contrast
        } else {
            // smooth blend of the two slopes over ±0.1 around the pivot
            let w = smoothstep((d / 0.2) + 0.5);
            0.5 + d * self.contrast * (self.sc + (self.hc - self.sc) * w)
        };
        t = softplus(t, self.k_lo);
        t = 1.0 - softplus(1.0 - t, self.k_hi);
        t += self.s * t * (1.0 - t) * (t - 0.5) * 4.0;
        t = t.clamp(0.0, 1.0);
        self.black + t * (self.white - self.black)
    }
}

#[inline]
pub fn smoothstep(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// The tone sliders' range (NLP's Brightness slider max 30 maps to our 100).
pub const SLIDER_MAX: f64 = 100.0;
/// Brightness accepts typed values past the slider, like NLP (typed up to 50 against a slider max
/// of 30): 100 x 50 / 30. The power stays within 2^(±10/3), inside the Custom gamma range.
pub const BRIGHTNESS_TYPED_MAX: f64 = SLIDER_MAX * 50.0 / 30.0;

/// The tone sliders (all default 0). Ranges are ours: ±100 unless noted.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sliders {
    /// Stops, applied to the scan's light before analysis bounds (±5).
    pub exposure: f32,
    /// Midtone gamma: t^(2^(-b/50)). Slider ±30, typed ±50 (we accept ±100).
    pub brightness: f32,
    pub contrast: f32,
    pub lights: f32,
    pub darks: f32,
    pub whites: f32,
    pub blacks: f32,
    pub glow: f32,
    pub fade: f32,
    pub white_clip: f32,
    pub black_clip: f32,
    pub soft_highs: f32,
    pub soft_lows: f32,
}

impl Sliders {
    /// Brightness as an extra power on normalised density.
    pub fn brightness_power(&self) -> f64 {
        2f64.powf(-(self.brightness as f64) / 50.0)
    }

    /// Knee factors for soft highs/lows: k / 2^(soft/25).
    pub fn knees(&self, k_lo: f32, k_hi: f32) -> (f32, f32) {
        (
            k_lo / 2f32.powf(self.soft_lows / 25.0),
            k_hi / 2f32.powf(self.soft_highs / 25.0),
        )
    }

    /// Output black/white points after Whites/Blacks (never past 0 or 1: clipping protection).
    pub fn points(&self, black: f32, white: f32) -> (f32, f32) {
        let w = self.whites.clamp(-100.0, 100.0) / 100.0;
        let b = self.blacks.clamp(-100.0, 100.0) / 100.0;
        let white = if w >= 0.0 {
            white + (1.0 - white) * w
        } else {
            white * (1.0 + w * 0.5)
        };
        let black = if b >= 0.0 {
            black + 0.15 * b
        } else {
            black * (1.0 + b)
        };
        (black, white.max(black + 0.05))
    }

    /// Clip sliders as a change of the normalisation range: positive clips more, negative recovers.
    /// Returns (lo offset, hi offset) as fractions of the range.
    pub fn clip_offsets(&self) -> (f64, f64) {
        (
            self.black_clip.clamp(-100.0, 100.0) as f64 / 100.0 * 0.10,
            -(self.white_clip.clamp(-100.0, 100.0) as f64) / 100.0 * 0.10,
        )
    }

    pub fn is_identity_after_curve(&self) -> bool {
        self.contrast == 0.0
            && self.lights == 0.0
            && self.darks == 0.0
            && self.glow == 0.0
            && self.fade == 0.0
    }

    /// Contrast, Lights, Darks, Glow and Fade on a display value y in [0, 1]. Each step is monotonic
    /// for slider values within ±100.
    pub fn after_curve(&self, mut y: f32) -> f32 {
        if self.contrast != 0.0 {
            // logit-space slope around 0.5: no clipping at either end
            let g = 2f32.powf(self.contrast.clamp(-100.0, 100.0) / 100.0);
            let yc = y.clamp(1e-5, 1.0 - 1e-5);
            let l = (yc / (1.0 - yc)).ln() * g;
            y = 1.0 / (1.0 + (-l).exp());
        }
        if self.lights != 0.0 {
            y += self.lights.clamp(-100.0, 100.0) * 0.0012 * bump(y, 0.4, 1.0);
        }
        if self.darks != 0.0 {
            y += self.darks.clamp(-100.0, 100.0) * 0.0012 * bump(y, 0.0, 0.6);
        }
        if self.glow != 0.0 && y > 0.5 {
            // highlight compression: S(u) = u + a u^2 (1 - u), slope 1 at the midpoint, 1 - a at white
            let a = (self.glow / 100.0).clamp(-1.0, 1.0);
            let u = (y - 0.5) / 0.5;
            y = 0.5 + 0.5 * (u + a * u * u * (1.0 - u));
        }
        if self.fade != 0.0 && y < 0.5 {
            // lifts the black floor (no pure black); negative deepens
            let f = (self.fade / 100.0).clamp(-1.0, 1.0);
            let u = 1.0 - y / 0.5;
            y += f * 0.15 * u * u;
        }
        y.clamp(0.0, 1.0)
    }
}

/// sin² bump on [a, b], 0 outside; slope small enough that y + 0.12·bump stays monotonic.
fn bump(y: f32, a: f32, b: f32) -> f32 {
    if y <= a || y >= b {
        return 0.0;
    }
    let x = (y - a) / (b - a) * std::f32::consts::PI;
    x.sin() * x.sin()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curve(p: CurveParams) -> Curve {
        Curve {
            pivot: p.pivot as f32,
            contrast: p.contrast as f32,
            sc: p.shadow_contrast as f32,
            hc: p.highlight_contrast as f32,
            s: p.s_curve as f32,
            k_lo: p.k_lo as f32,
            k_hi: p.k_hi as f32,
            black: p.black as f32,
            white: p.white as f32,
        }
    }

    #[test]
    fn every_profile_is_monotonic_and_bounded() {
        for p in ToneProfile::ALL {
            let Some(params) = p.params() else { continue };
            let c = curve(params);
            let mut prev = -1.0f32;
            for i in 0..=1000 {
                let t = i as f32 / 1000.0 * 1.4 - 0.2;
                let y = c.eval(t);
                assert!((0.0..=1.0).contains(&y), "{p:?} out of range at {t}");
                assert!(y >= prev - 1e-6, "{p:?} not monotonic at {t}");
                prev = y;
            }
        }
    }

    #[test]
    fn sliders_are_monotonic() {
        for v in [-100.0, -50.0, 50.0, 100.0] {
            for which in 0..5 {
                let mut s = Sliders::default();
                match which {
                    0 => s.contrast = v,
                    1 => s.lights = v,
                    2 => s.darks = v,
                    3 => s.glow = v,
                    _ => s.fade = v,
                }
                let mut prev = -1.0f32;
                for i in 0..=1000 {
                    let y = s.after_curve(i as f32 / 1000.0);
                    assert!(y >= prev - 1e-5, "slider {which}={v} not monotonic at {i}");
                    prev = y;
                }
            }
        }
    }

    #[test]
    fn names_round_trip() {
        for p in ToneProfile::ALL {
            assert_eq!(ToneProfile::parse(p.name()), Some(p));
            assert_eq!(
                serde_json::to_string(&p).ok(),
                Some(format!("\"{}\"", p.name()))
            );
        }
    }
}
