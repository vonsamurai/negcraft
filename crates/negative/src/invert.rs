//! Conversion core, in two stages:
//!
//! 1. [`analyze`]: per-frame **analysis** ([`InvertInfo`]): film base, B&W decision, black/white points
//!    per channel (inside the border buffer), median, gray-world balance. This is what a roll
//!    analysis averages and what Match copies.
//! 2. [`Renderer`]: per-pixel **render** from an analysis plus [`ConvertOptions`]: log density, WB,
//!    colour model, pre-saturation, tone profile and sliders, colour balance, saturation, looks.
//!
//! [`invert_frame`] runs both. With [`ConvertOptions::negconvert_v4`] the arithmetic is exactly
//! `negconvert.invert_frame` + `soft_tone` (float32 densities, float64 bounds; golden tests).

use crate::color::{
    self, ClipMethod, ColorModel, ColorProcess, Look, ProcessOrder, Toning, WbDensity, WbType,
};
use crate::frame::sample_brightest;
use crate::print::{BwPaper, BwPrint, BwToner, CompiledPrint};
use crate::source::{InputGamma, SourceSetting};
use crate::stats::{median_mut, percentile_mut};
use crate::tone::{Curve, CurveParams, Sliders, ToneProfile};
use crate::{EPS, luma};
use lightcraft_raster::Rgb32f;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub use crate::color::WbMode;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// Decide B&W vs colour from the frame (orange mask, chroma of the density image).
    #[default]
    Auto,
    Bw,
    Color,
    /// negconvert's rule (median chroma only), for the `negconvert_v4` compatibility preset.
    #[serde(rename = "auto-median")]
    AutoMedian,
}

/// What kind of film the scan shows (`ConvertOptions::film_type`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FilmType {
    /// Colour or B&W negative: invert.
    #[default]
    Negative,
    /// Slide film / digital positive: same analysis, no inversion.
    Positive,
    /// No analysis: the edit controls only, on the image as it is.
    EditOnly,
}

/// How the frame is found (`ConvertOptions::crop`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CropMode {
    /// The photo (exposed image area only): the holder detector when it is confident on a camera
    /// raw, otherwise the frame detector. Also accepted as `photo`.
    #[default]
    #[serde(alias = "photo")]
    Auto,
    /// film-scan-pipeline's `detect_v3` holder/sprocket detector (tuned on a Nikon D3200 copy-stand setup).
    Holder,
    /// The generic frame detector ([`crate::autocrop`]): rebate and holder borders.
    Frame,
    /// Use the whole image.
    None,
    /// The full film width around the photo: sprocket holes and edge print included, holder or
    /// light table cut off; one frame along the strip (D57). Analysis still uses the photo.
    Sprockets,
}

impl CropMode {
    pub const ALL: [CropMode; 5] = [
        CropMode::Auto,
        CropMode::Holder,
        CropMode::Frame,
        CropMode::None,
        CropMode::Sprockets,
    ];
}

/// Mirror the frame (`ConvertOptions::flip`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FlipMode {
    #[default]
    Off,
    On,
    /// From the edge print: mirrored edge print means a mirrored scan (per roll, a frame overrides
    /// on strong evidence; none: not flipped, warning `flip_unknown`).
    Auto,
}

impl FlipMode {
    pub const ALL: [FlipMode; 3] = [FlipMode::Off, FlipMode::On, FlipMode::Auto];
}

/// Curve fidelity (`ConvertOptions::curve_fidelity`): how finely the tone curve is followed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CurveFidelity {
    /// The exact curve.
    #[default]
    Auto,
    /// 4 points, monotone spline.
    Smooth,
    /// 14 points.
    Precise,
    /// `curve_points` (2..14).
    Manual,
}

/// Conversion options: one flat, serde-friendly field per control (a settings table maps 1:1).
///
/// [`Default`] is NegCraft's default: Lab-Standard tone (the playhouse fit, D16), Auto-Neutral WB,
/// Basic colour model, pre-saturation 3, border buffer 5 %. [`ConvertOptions::negconvert_v4`]
/// reproduces film-scan-pipeline's `negconvert.py` exactly (golden tests).
///
/// The curve fields from `rotate` to `toe_shoulder_k` are the **Custom** tone profile; any other
/// `tone_profile` replaces them with its own curve (see [`ToneProfile::params`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ConvertOptions {
    pub rotate: u32,
    /// Auto rotate (D58): detect which way up the frame goes and apply it when confident; `rotate`
    /// is added after it.
    pub auto_rotate: bool,
    /// Let a folder's majority orientation break a tie on a frame auto rotate is not sure of (off by
    /// default; only between rotations the frame itself has some evidence for).
    pub roll_prior: bool,
    /// Mirror the frame (scanned from the wrong side, D59).
    pub flip: FlipMode,
    pub mode: Mode,
    pub wb: WbMode,
    /// % of pixels allowed below the black point (density percentile).
    pub clip_lo: f64,
    /// % of pixels allowed above the white point.
    pub clip_hi: f64,
    /// Slope of the tone curve around `pivot` (Custom profile).
    pub contrast: f64,
    /// Strength of the midtone S-curve (Custom profile).
    pub s_curve: f64,
    /// Saturation multiplier (1 = unchanged); combined with `saturation_level`.
    pub saturation: f64,
    /// `auto_gamma`: where the scene median lands (0..1).
    pub brightness_target: f64,
    /// Output black and white points (soft floor / ceiling, 0..1) (Custom profile).
    pub black_target: f64,
    pub white_target: f64,
    pub max_width: usize,
    /// Median-anchored auto-brightness (Custom profile); when false, `gamma` is applied as is.
    pub auto_gamma: bool,
    /// Fixed power on normalized density when `auto_gamma` is false (> 1 brightens midtones).
    pub gamma: f64,
    /// Normalized density mapped to mid-scale before contrast (negconvert: 0.5).
    pub pivot: f64,
    /// Sharpness of the asymptotic toe / shoulder (larger = harder knee; negconvert: 14).
    pub toe_shoulder_k: f64,

    // ---- conversion (phase 2) ----
    pub film_type: FilmType,
    pub source: SourceSetting,
    pub input_gamma: InputGamma,
    pub color_model: ColorModel,
    /// Saturation of the negative before the tone curve, 0..10 (default 3).
    pub pre_saturation: f64,
    /// % of each edge the analysis ignores (does not crop), 0..25.
    pub border_buffer: f64,
    /// Film-base eyedropper: (x, y) as fractions of the full (uncropped, unrotated) image. `None` =
    /// auto (rebate, else brightest in frame).
    pub base_point: Option<[f64; 2]>,
    pub crop: CropMode,
    /// Expand (+) or shrink (−) the detected frame, % of its short side.
    pub choke: f64,
    /// Straighten the detected frame (small rotations, Frame detector only).
    pub auto_level: bool,

    // ---- tone ----
    pub tone_profile: ToneProfile,
    /// Stops, applied to the scan's light (±5).
    pub exposure: f64,
    /// Midtone brightness: slider ±100; typed values up to ±166.7 (`tone::BRIGHTNESS_TYPED_MAX`),
    /// like NLP's slider ±30 / typed ±50.
    pub brightness: f64,
    /// Midtone contrast slider, ±100 (0 = profile as is).
    pub tone_contrast: f64,
    pub lights: f64,
    pub darks: f64,
    pub whites: f64,
    pub blacks: f64,
    pub glow: f64,
    pub fade: f64,
    pub white_clip: f64,
    pub black_clip: f64,
    pub soft_highs: f64,
    pub soft_lows: f64,

    // ---- colour ----
    pub temp: f64,
    pub tint: f64,
    pub shadows_cyan_red: f64,
    pub shadows_magenta_green: f64,
    pub shadows_blue_yellow: f64,
    /// 0..100 (higher reaches further into the midtones).
    pub shadows_range: f64,
    pub mids_cyan_red: f64,
    pub mids_magenta_green: f64,
    pub mids_blue_yellow: f64,
    pub highs_cyan_red: f64,
    pub highs_magenta_green: f64,
    pub highs_blue_yellow: f64,
    pub highs_range: f64,
    /// 1..10, 5 = unchanged.
    pub saturation_level: f64,
    pub look: Look,
    /// 0..2 (1 = 100 %).
    pub look_amount: f64,
    pub color_process: ColorProcess,
    /// B&W print paper (D79): none (the scan's grey scale, default), neutral, warm or cold.
    pub bw_paper: BwPaper,
    /// B&W toner (D80): none (default), sepia, selenium or split.
    pub bw_toner: BwToner,
    /// Toner strength, 0..100 % (default 100).
    pub bw_toner_strength: f64,

    // ---- advanced ----
    pub curve_fidelity: CurveFidelity,
    pub curve_points: u32,
    pub process_order: ProcessOrder,
    pub wb_density: WbDensity,
    pub wb_type: WbType,
    pub toning: Toning,
    pub clip_method: ClipMethod,
}

impl Default for ConvertOptions {
    /// NegCraft default: Lab-Standard (fitted to the author's reference B&W renders with the 5 % border
    /// buffer, D21), Auto-Neutral, Basic, pre-saturation 3, Refined process.
    fn default() -> Self {
        let c = CurveParams::LAB_STANDARD;
        ConvertOptions {
            auto_gamma: c.auto_gamma,
            gamma: c.gamma,
            pivot: c.pivot,
            contrast: c.contrast,
            toe_shoulder_k: c.k_lo,
            s_curve: c.s_curve,
            black_target: c.black,
            white_target: c.white,
            mode: Mode::Auto,
            tone_profile: ToneProfile::LabStandard,
            pre_saturation: 3.0,
            border_buffer: 5.0,
            crop: CropMode::Auto,
            color_process: ColorProcess::Refined,
            clip_method: ClipMethod::ProtectColor,
            ..ConvertOptions::negconvert_v4()
        }
    }
}

impl ConvertOptions {
    /// film-scan-pipeline `negconvert.py` v4 defaults (flat, median auto-brightness), every phase-2
    /// control neutral.
    pub fn negconvert_v4() -> ConvertOptions {
        ConvertOptions {
            rotate: 0,
            auto_rotate: false,
            roll_prior: false,
            flip: FlipMode::Off,
            mode: Mode::AutoMedian,
            wb: WbMode::Neutral,
            clip_lo: 0.25,
            clip_hi: 0.25,
            contrast: 1.12,
            s_curve: 0.15,
            saturation: 1.0,
            brightness_target: 0.42,
            black_target: 0.035,
            white_target: 0.965,
            max_width: 0,
            auto_gamma: true,
            gamma: 1.0,
            pivot: 0.5,
            toe_shoulder_k: 14.0,
            film_type: FilmType::Negative,
            source: SourceSetting::Auto,
            input_gamma: InputGamma::Auto,
            color_model: ColorModel::Basic,
            pre_saturation: 0.0,
            border_buffer: 0.0,
            base_point: None,
            crop: CropMode::Holder,
            choke: 0.0,
            auto_level: false,
            tone_profile: ToneProfile::Custom,
            exposure: 0.0,
            brightness: 0.0,
            tone_contrast: 0.0,
            lights: 0.0,
            darks: 0.0,
            whites: 0.0,
            blacks: 0.0,
            glow: 0.0,
            fade: 0.0,
            white_clip: 0.0,
            black_clip: 0.0,
            soft_highs: 0.0,
            soft_lows: 0.0,
            temp: 0.0,
            tint: 0.0,
            shadows_cyan_red: 0.0,
            shadows_magenta_green: 0.0,
            shadows_blue_yellow: 0.0,
            shadows_range: 30.0,
            mids_cyan_red: 0.0,
            mids_magenta_green: 0.0,
            mids_blue_yellow: 0.0,
            highs_cyan_red: 0.0,
            highs_magenta_green: 0.0,
            highs_blue_yellow: 0.0,
            highs_range: 30.0,
            saturation_level: 5.0,
            look: Look::None,
            look_amount: 1.0,
            color_process: ColorProcess::Classic,
            bw_paper: BwPaper::None,
            bw_toner: BwToner::None,
            bw_toner_strength: 100.0,
            curve_fidelity: CurveFidelity::Auto,
            curve_points: 14,
            process_order: ProcessOrder::ColorsFirst,
            wb_density: WbDensity::Neutral,
            wb_type: WbType::LinearFixed,
            toning: Toning::Standard,
            clip_method: ClipMethod::Linear,
        }
    }

    /// Phase-1 playhouse look (D16): fitted on the whole holder crop (border buffer 0, so the film
    /// rebate anchors the black point). Closest match to the reference renders (SSIM 0.93–0.97).
    pub fn playhouse() -> ConvertOptions {
        ConvertOptions {
            tone_profile: ToneProfile::Custom,
            auto_gamma: false,
            gamma: 1.2111,
            pivot: 0.3671,
            contrast: 1.3956,
            toe_shoulder_k: 40.0,
            s_curve: 0.3818,
            black_target: 10.0 / 255.0,
            white_target: 245.0 / 255.0,
            border_buffer: 0.0,
            ..ConvertOptions::default()
        }
    }

    /// Tone-only starter for an are-bure-boke look ("rough, blurred, out of focus"): gritty
    /// high-contrast B&W, crushed inky blacks, hot whites, a hard S. Grain and vignette are the
    /// host's effects (the app's "Are-Bure-Boke" preset adds them on top of this one).
    pub fn are_bure_boke() -> ConvertOptions {
        ConvertOptions {
            mode: Mode::Bw,
            color_model: ColorModel::Bw,
            tone_profile: ToneProfile::LabHard,
            // black and white points inside the histogram: 12 % of the frame may fall below black,
            // 1.2 % above white; then a steeper middle, crushed blacks, a little more white. On
            // six HP5 test frames: 8-17 % of pixels under 3 %, 2-8 % over 97 %.
            clip_lo: 12.0,
            clip_hi: 1.2,
            tone_contrast: 35.0,
            blacks: -85.0,
            whites: 10.0,
            ..ConvertOptions::default()
        }
    }

    /// A named preset: `default` (Lab-Standard), `playhouse` (phase-1 fit), `negconvert-v4` or
    /// `are-bure-boke`.
    pub fn preset(name: &str) -> Option<ConvertOptions> {
        match name {
            "default" | "lab-standard" => Some(ConvertOptions::default()),
            "playhouse" => Some(ConvertOptions::playhouse()),
            "are-bure-boke" => Some(ConvertOptions::are_bure_boke()),
            "negconvert-v4" | "negconvert" => Some(ConvertOptions::negconvert_v4()),
            _ => None,
        }
    }

    /// The tone curve in effect: the profile's, or the Custom fields.
    pub fn curve_params(&self) -> CurveParams {
        self.tone_profile.params().unwrap_or(CurveParams {
            auto_gamma: self.auto_gamma,
            gamma: self.gamma,
            brightness_target: self.brightness_target,
            pivot: self.pivot,
            contrast: self.contrast,
            shadow_contrast: 1.0,
            highlight_contrast: 1.0,
            s_curve: self.s_curve,
            k_lo: self.toe_shoulder_k,
            k_hi: self.toe_shoulder_k,
            black: self.black_target,
            white: self.white_target,
        })
    }

    /// Switch to the Custom profile, copying the current profile's curve into the curve fields (so
    /// editing `contrast`, `gamma`, ... starts from what was on screen). Shadow/highlight contrast
    /// and separate knees of a profile are not representable in the fields: they become symmetric.
    pub fn to_custom(&mut self) {
        if self.tone_profile == ToneProfile::Custom {
            return;
        }
        let c = self.curve_params();
        self.auto_gamma = c.auto_gamma;
        self.gamma = c.gamma;
        self.brightness_target = c.brightness_target;
        self.pivot = c.pivot;
        self.contrast = c.contrast;
        self.s_curve = c.s_curve;
        self.toe_shoulder_k = (c.k_lo + c.k_hi) / 2.0;
        self.black_target = c.black;
        self.white_target = c.white;
        self.tone_profile = ToneProfile::Custom;
    }

    pub fn sliders(&self) -> Sliders {
        Sliders {
            exposure: self.exposure as f32,
            brightness: self.brightness as f32,
            contrast: self.tone_contrast as f32,
            lights: self.lights as f32,
            darks: self.darks as f32,
            whites: self.whites as f32,
            blacks: self.blacks as f32,
            glow: self.glow as f32,
            fade: self.fade as f32,
            white_clip: self.white_clip as f32,
            black_clip: self.black_clip as f32,
            soft_highs: self.soft_highs as f32,
            soft_lows: self.soft_lows as f32,
        }
    }

    /// B&W by the colour model or the mode.
    pub fn forces_bw(&self) -> Option<bool> {
        if self.color_model == ColorModel::Bw {
            return Some(true);
        }
        match self.mode {
            Mode::Bw => Some(true),
            Mode::Color => Some(false),
            Mode::Auto | Mode::AutoMedian => None,
        }
    }

    /// Reject values Python would reject (`np.percentile` outside [0, 100]) or that make the maths
    /// meaningless, instead of silently clamping.
    pub fn validate(&self) -> crate::Result<()> {
        let bad = |m: &str| Err(crate::Error::Invalid(m.into()));
        let f = [
            self.clip_lo,
            self.clip_hi,
            self.contrast,
            self.s_curve,
            self.saturation,
            self.brightness_target,
            self.black_target,
            self.white_target,
            self.gamma,
            self.pivot,
            self.toe_shoulder_k,
            self.pre_saturation,
            self.border_buffer,
            self.choke,
            self.exposure,
            self.brightness,
            self.tone_contrast,
            self.lights,
            self.darks,
            self.whites,
            self.blacks,
            self.glow,
            self.fade,
            self.white_clip,
            self.black_clip,
            self.soft_highs,
            self.soft_lows,
            self.temp,
            self.tint,
            self.shadows_cyan_red,
            self.shadows_magenta_green,
            self.shadows_blue_yellow,
            self.shadows_range,
            self.mids_cyan_red,
            self.mids_magenta_green,
            self.mids_blue_yellow,
            self.highs_cyan_red,
            self.highs_magenta_green,
            self.highs_blue_yellow,
            self.highs_range,
            self.saturation_level,
            self.look_amount,
            self.bw_toner_strength,
        ];
        if f.iter().any(|v| !v.is_finite()) {
            return bad("options must be finite numbers");
        }
        if !(0.0..=100.0).contains(&self.clip_lo) || !(0.0..=100.0).contains(&self.clip_hi) {
            return bad("--clip-lo and --clip-hi must be between 0 and 100");
        }
        if !(self.brightness_target > 0.0 && self.brightness_target < 1.0) {
            return bad("--brightness-target must be between 0 and 1 (exclusive)");
        }
        if self.gamma <= 0.0 || self.toe_shoulder_k <= 0.0 {
            return bad("gamma and toe_shoulder_k must be positive");
        }
        // limits that keep the float32 tone maths finite
        if !(0.05..=20.0).contains(&self.gamma)
            || !(0.5..=1000.0).contains(&self.toe_shoulder_k)
            || !(0.0..=20.0).contains(&self.contrast)
            || !(-1.0..=2.0).contains(&self.pivot)
            || !(-2.0..=2.0).contains(&self.s_curve)
            || !(0.0..=1.0).contains(&self.black_target)
            || !(0.0..=1.0).contains(&self.white_target)
            || !(0.0..=10.0).contains(&self.saturation)
        {
            return bad(
                "curve fields out of range (gamma 0.05..20, toe_shoulder_k 0.5..1000, contrast 0..20, pivot -1..2, s_curve -2..2, targets 0..1, saturation 0..10)",
            );
        }
        if self.max_width > 1 << 20 {
            return bad("max_width too large");
        }
        if !matches!(self.rotate, 0 | 90 | 180 | 270) {
            return bad("rotate must be 0, 90, 180 or 270");
        }
        if !(0.0..=10.0).contains(&self.pre_saturation) {
            return bad("pre-saturation must be 0..10");
        }
        if !(0.0..=25.0).contains(&self.border_buffer) {
            return bad("border buffer must be 0..25 %");
        }
        if !(1.0..=10.0).contains(&self.saturation_level) {
            return bad("saturation level must be 1..10");
        }
        if !(0.0..=2.0).contains(&self.look_amount) {
            return bad("look amount must be 0..2");
        }
        if !(0.0..=100.0).contains(&self.bw_toner_strength) {
            return bad("toner strength must be 0..100 %");
        }
        if !(-5.0..=5.0).contains(&self.exposure) {
            return bad("exposure must be within ±5 stops");
        }
        if !(-50.0..=50.0).contains(&self.choke) {
            return bad("choke must be within ±50 %");
        }
        if self
            .base_point
            .is_some_and(|p| !p.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)))
        {
            return bad("base point must be fractions in 0..1");
        }
        let typed = crate::tone::BRIGHTNESS_TYPED_MAX;
        if !(-typed..=typed).contains(&self.brightness) {
            return bad("brightness must be within ±166.7 (slider ±100, typed values beyond it)");
        }
        let sliders = [
            self.tone_contrast,
            self.lights,
            self.darks,
            self.whites,
            self.blacks,
            self.glow,
            self.fade,
            self.white_clip,
            self.black_clip,
            self.soft_highs,
            self.soft_lows,
            self.shadows_range,
            self.highs_range,
        ];
        let max = crate::tone::SLIDER_MAX;
        if sliders.iter().any(|v| !(-max..=max).contains(v)) {
            return bad("tone sliders and ranges must be within ±100");
        }
        let balance = [
            self.shadows_cyan_red,
            self.shadows_magenta_green,
            self.shadows_blue_yellow,
            self.mids_cyan_red,
            self.mids_magenta_green,
            self.mids_blue_yellow,
            self.highs_cyan_red,
            self.highs_magenta_green,
            self.highs_blue_yellow,
        ];
        if balance.iter().any(|v| v.abs() > 100.0)
            || self.temp.abs() > 200.0
            || self.tint.abs() > 200.0
        {
            return bad("colour balance must be within ±100, temp/tint within ±200");
        }
        if self.curve_fidelity == CurveFidelity::Manual && !(2..=14).contains(&self.curve_points) {
            return bad("curve points must be 2..14");
        }
        Ok(())
    }
}

/// The analysis of one frame (`info` dict of `negconvert.invert_frame`, plus phase-2 fields). Serde,
/// so a roll library or a Match can store and reuse it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InvertInfo {
    /// "rebate", "in-frame", "point", "roll" or "none".
    pub base_source: String,
    pub film_base_rgb: [f64; 3],
    pub is_bw: bool,
    pub base_spread: f64,
    pub chroma_ratio: f64,
    /// Black / white points (normalisation bounds) per channel, in density (negative) or log
    /// transmission (positive).
    pub density_lo: [f64; 3],
    pub density_hi: [f64; 3],
    pub median_t: f64,
    /// Gamma applied to normalized density (auto-brightness result, or the fixed `gamma`).
    pub auto_gamma: f64,
    pub rotation: u32,
    pub film_type: FilmType,
    /// Gray-world balance (t units) the AVG / Mix WB modes use.
    pub gray_world: [f64; 3],
    /// Luminance bounds of the same region (roll analysis normalises to them).
    pub luma_lo: f64,
    pub luma_hi: f64,
    /// Analysed region inside the frame (x0, y0, x1, y1), after the border buffer.
    pub analysis_rect: [usize; 4],
    /// No usable tonal range (blank or fully clipped frame).
    pub blank: bool,
    /// Per-channel points (colour frames) and shared luminance points, each with the statistics
    /// measured against them, so the renderer can follow a WB-mode change without re-analysis.
    /// `None` (e.g. after a roll is applied): the renderer uses `density_lo` / `density_hi`,
    /// `gray_world` and `median_t` as they are.
    pub channel_points: Option<PointSet>,
    pub shared_points: Option<PointSet>,
    /// Bare backlight measured in the sprocket holes (linear scan values), when they were found
    /// and not clipped ([`crate::sprocket`]).
    pub backlight_rgb: Option<[f64; 3]>,
    /// Confidence of the sprocket-hole detection (0..1).
    pub backlight_confidence: f64,
    /// With `wb: sprocket` and no usable sprocket light: the WB mode used instead (Base when a
    /// rebate base was sampled, else Neutral).
    pub wb_fallback: Option<WbMode>,
}

/// Black/white points and the statistics that depend on them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PointSet {
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    /// Gray-world correction (mean level minus channel mean of the clamped `t`).
    pub gray_world: [f64; 3],
    /// Median of the clamped `t` (auto-brightness).
    pub median_t: f64,
}

/// Normalise with `lo`/`hi` and measure gray world (colour only) and the median `t`.
fn point_stats(d: &[[f32; 3]], lo: [f64; 3], hi: [f64; 3], is_bw: bool) -> PointSet {
    let rng = [0, 1, 2].map(|c| (hi[c] - lo[c]).max(1e-3));
    // t in float64 (numpy promotes with the float64 bounds)
    let tval = |v: f32, c: usize| (v as f64 - lo[c]) / rng[c];
    let mut clipped: Vec<f32> = Vec::with_capacity(d.len() * 3);
    clipped.par_extend(
        d.par_iter()
            .flat_map_iter(|p| (0..3).map(move |c| tval(p[c], c).clamp(0.0, 1.0) as f32)),
    );
    // gray world: channel means of the clamped t
    let mut gray_world = [0.0; 3];
    if !is_bw {
        let n = (clipped.len() / 3).max(1) as f64;
        let mut sums = [0f64; 3];
        for (i, v) in clipped.iter().enumerate() {
            sums[i % 3] += *v as f64;
        }
        let m = sums.map(|s| s / n);
        let ml = (m[0] + m[1] + m[2]) / 3.0;
        gray_world = m.map(|v| ml - v);
    }
    // np.median over float64 values: our f32 copy is exact enough for the 0.005..0.995 test and the gamma
    let median_t = median_mut(&mut clipped).unwrap_or(0.5);
    PointSet {
        lo,
        hi,
        gray_world,
        median_t,
    }
}

/// `soft_tone` (float32, like numpy on `t.astype(float32)`), generalised with `pivot` and
/// `toe_shoulder_k` (negconvert: 0.5 and 14). The Custom-profile curve.
pub fn soft_tone(t: f32, o: &ConvertOptions) -> f32 {
    let k = o.toe_shoulder_k as f32;
    Curve {
        pivot: o.pivot as f32,
        contrast: o.contrast as f32,
        sc: 1.0,
        hc: 1.0,
        s: o.s_curve as f32,
        k_lo: k,
        k_hi: k,
        black: o.black_target as f32,
        white: o.white_target as f32,
    }
    .eval(t)
}

fn channel(d: &[[f32; 3]], c: usize) -> Vec<f32> {
    d.par_iter().map(|p| p[c]).collect()
}

/// Log density (negative) or log transmission (positive) of one pixel: increases with scene light.
#[inline]
fn density(p: [f32; 3], base: [f32; 3], ft: FilmType) -> [f32; 3] {
    match ft {
        FilmType::Negative => [0, 1, 2].map(|c| (base[c] / p[c].max(EPS)).log10()),
        FilmType::Positive => [0, 1, 2].map(|c| p[c].max(EPS).log10()),
        FilmType::EditOnly => p.map(lightcraft_color::transfer::linear_to_srgb),
    }
}

/// Analysis region: the frame inset by `border_buffer` % on every side (never empty).
pub fn analysis_rect(w: usize, h: usize, border_buffer: f64) -> [usize; 4] {
    let f = (border_buffer / 100.0).clamp(0.0, 0.45);
    let (dx, dy) = ((w as f64 * f) as usize, (h as f64 * f) as usize);
    let (x1, y1) = (
        w.saturating_sub(dx).max(dx + 1),
        h.saturating_sub(dy).max(dy + 1),
    );
    [
        dx.min(w.saturating_sub(1)),
        dy.min(h.saturating_sub(1)),
        x1.min(w),
        y1.min(h),
    ]
}

fn region_pixels(frame: &Rgb32f, r: [usize; 4]) -> Vec<[f32; 3]> {
    if r == [0, 0, frame.width, frame.height] {
        return frame.data.clone();
    }
    let mut v = Vec::with_capacity((r[2] - r[0]) * (r[3] - r[1]));
    for y in r[1]..r[3] {
        v.extend_from_slice(&frame.data[y * frame.width + r[0]..y * frame.width + r[2]]);
    }
    v
}

/// Analyse a cropped linear frame (stage 1).
pub fn analyze(frame: &Rgb32f, base_rgb: Option<[f64; 3]>, o: &ConvertOptions) -> InvertInfo {
    let mut info = InvertInfo {
        film_type: o.film_type,
        rotation: o.rotate,
        ..Default::default()
    };
    let rect = analysis_rect(frame.width, frame.height, o.border_buffer);
    info.analysis_rect = rect;
    if o.film_type == FilmType::EditOnly {
        info.base_source = "none".into();
        info.density_lo = [0.0; 3];
        info.density_hi = [1.0; 3];
        info.auto_gamma = 1.0;
        info.luma_hi = 1.0;
        info.is_bw = o.forces_bw().unwrap_or(false);
        return info;
    }
    let px = &frame.data;
    let base: [f32; 3] = if o.film_type == FilmType::Negative {
        let base_rgb = match base_rgb {
            Some(b) => {
                info.base_source = "rebate".into();
                b
            }
            None => {
                info.base_source = "in-frame".into();
                sample_brightest(px, 0.02, 50).unwrap_or_else(|| {
                    [0, 1, 2].map(|c| percentile_mut(&mut channel(px, c), 99.9).unwrap_or(1.0))
                })
            }
        };
        base_rgb.map(|v| (v as f32).max(EPS))
    } else {
        info.base_source = "none".into();
        [1.0; 3]
    };
    info.film_base_rgb = base.map(|v| v as f64);

    let region = region_pixels(frame, rect);
    // log density relative to base (float32)
    let mut d: Vec<[f32; 3]> = region
        .par_iter()
        .map(|&p| density(p, base, o.film_type))
        .collect();
    drop(region);

    let (bmax, bmin) = (
        base.iter().cloned().fold(f32::MIN, f32::max),
        base.iter().cloned().fold(f32::MAX, f32::min),
    );
    let spread = (bmax - bmin) as f64 / bmax as f64;
    let d_lum: Vec<f32> = d.par_iter().map(|&p| luma(p)).collect();
    let mut tmp = d_lum.clone();
    let tonal_range = percentile_mut(&mut tmp, 99.0).unwrap_or(0.0)
        - percentile_mut(&mut tmp, 1.0).unwrap_or(0.0);
    let ch_med: [f32; 3] = [0, 1, 2].map(|c| median_mut(&mut channel(&d, c)).unwrap_or(0.0) as f32);
    let mut chroma: Vec<f32> = d
        .par_iter()
        .map(|p| {
            let dc = [p[0] - ch_med[0], p[1] - ch_med[1], p[2] - ch_med[2]];
            dc[0].max(dc[1]).max(dc[2]) - dc[0].min(dc[1]).min(dc[2])
        })
        .collect();
    let pixel_chroma = median_mut(&mut chroma).unwrap_or(0.0);
    // negconvert's rule is the median alone; a mostly neutral colour scene (a chart on gray, an
    // overcast street) has a low median, so colour also counts when a tenth of the frame is chromatic
    let p90_chroma = percentile_mut(&mut chroma, 90.0).unwrap_or(0.0);
    drop(chroma);
    let chroma_ratio = pixel_chroma / tonal_range.max(1e-3);
    let p90_ratio = p90_chroma / tonal_range.max(1e-3);
    // an orange-masked base (C-41) is colour film whatever the scene's chroma
    let is_bw = o.forces_bw().unwrap_or(if o.mode == Mode::AutoMedian {
        chroma_ratio < 0.10
    } else {
        spread < 0.35 && chroma_ratio < 0.10 && p90_ratio < 0.20
    });
    info.is_bw = is_bw;
    info.base_spread = spread;
    info.chroma_ratio = chroma_ratio;
    info.blank = tonal_range < 0.02;

    if is_bw {
        d.par_iter_mut().zip(&d_lum).for_each(|(p, &l)| *p = [l; 3]);
    }

    {
        let mut dl = d_lum;
        info.luma_lo = percentile_mut(&mut dl, o.clip_lo).unwrap_or(0.0);
        info.luma_hi = percentile_mut(&mut dl, 100.0 - o.clip_hi).unwrap_or(1.0);
    }
    // both kinds of points, so a later WB change (per-channel vs shared) needs no re-analysis
    let channel_pts = (!is_bw).then(|| {
        let lo = [0, 1, 2].map(|c| percentile_mut(&mut channel(&d, c), o.clip_lo).unwrap_or(0.0));
        let hi = [0, 1, 2]
            .map(|c| percentile_mut(&mut channel(&d, c), 100.0 - o.clip_hi).unwrap_or(1.0));
        [lo, hi]
    });
    let shared_pts = {
        let mut dl: Vec<f32> = d.par_iter().map(|&p| luma(p)).collect();
        let lo1 = percentile_mut(&mut dl, o.clip_lo).unwrap_or(0.0);
        let hi1 = percentile_mut(&mut dl, 100.0 - o.clip_hi).unwrap_or(1.0);
        [[lo1; 3], [hi1; 3]]
    };
    let per_channel = channel_pts.map(|[lo, hi]| point_stats(&d, lo, hi, is_bw));
    let shared = point_stats(&d, shared_pts[0], shared_pts[1], is_bw);
    let used = match per_channel {
        Some(c) if o.wb.per_channel_points() => c,
        _ => shared,
    };
    info.channel_points = per_channel;
    info.shared_points = Some(shared);
    info.density_lo = used.lo;
    info.density_hi = used.hi;
    if !is_bw {
        info.gray_world = used.gray_world;
    }
    info.median_t = used.median_t;
    info.auto_gamma = gamma_for(&o.curve_params(), used.median_t);
    info
}

/// Gamma on normalised density: the median auto-brightness result or the fixed gamma.
pub fn gamma_for(c: &CurveParams, median_t: f64) -> f64 {
    let med = median_t;
    if !c.auto_gamma {
        c.gamma
    } else if 0.005 < med && med < 0.995 {
        (c.brightness_target.ln() / med.max(1e-3).ln()).clamp(0.65, 1.5)
    } else {
        1.0
    }
}

/// Per-pixel renderer (stage 2): everything decided from an analysis plus options.
pub struct Renderer {
    film_type: FilmType,
    base: [f32; 3],
    is_bw: bool,
    lo: [f64; 3],
    rng: [f64; 3],
    exposure_dv: f32,
    gamma: f64,
    curve: Curve,
    lut: Option<MonoSpline>,
    sliders: Sliders,
    sliders_after: bool,
    separation: Option<[[f32; 3]; 3]>,
    shift: [f32; 3],
    shift_after: bool,
    wb_type: WbType,
    presat: f32,
    process: ColorProcess,
    mids: Option<[f32; 3]>,
    highs: [f32; 3],
    shadows: [f32; 3],
    highs_range: f32,
    shadows_range: f32,
    toning: Toning,
    model_print: Option<CompiledPrint>,
    look: Option<CompiledPrint>,
    bw_print: Option<BwPrint>,
    look_amount: f32,
    sat: f32,
    legacy_sat: bool,
    clip: ClipMethod,
}

impl Renderer {
    pub fn new(info: &InvertInfo, o: &ConvertOptions) -> Renderer {
        let ft = o.film_type;
        let sl = o.sliders();
        let edit_only = ft == FilmType::EditOnly;
        let cp = o.curve_params();
        // the points (and their statistics) that match the WB mode in effect
        // `sprocket` without usable holes renders with its fallback
        let wb = match (o.wb, info.wb_fallback) {
            (WbMode::Sprocket, Some(f)) => f,
            (w, _) => w,
        };
        let pts = match (
            wb.per_channel_points() && !info.is_bw,
            info.channel_points,
            info.shared_points,
        ) {
            (true, Some(c), _) => c,
            (false, _, Some(s)) => s,
            _ => PointSet {
                lo: info.density_lo,
                hi: info.density_hi,
                gray_world: info.gray_world,
                median_t: info.median_t,
            },
        };
        let (mut lo, mut hi) = (pts.lo, pts.hi);
        let (off_lo, off_hi) = sl.clip_offsets();
        if off_lo != 0.0 || off_hi != 0.0 {
            for c in 0..3 {
                let r = hi[c] - lo[c];
                lo[c] += off_lo * r;
                hi[c] += off_hi * r;
            }
        }
        let rng = [0, 1, 2].map(|c| (hi[c] - lo[c]).max(1e-3));
        let mut gamma = if edit_only {
            1.0
        } else {
            gamma_for(&cp, pts.median_t)
        };
        if sl.brightness != 0.0 {
            gamma *= sl.brightness_power();
        }
        let (black, white) = if edit_only {
            sl.points(0.0, 1.0)
        } else {
            sl.points(cp.black as f32, cp.white as f32)
        };
        let (k_lo, k_hi) = sl.knees(cp.k_lo as f32, cp.k_hi as f32);
        // positives already carry the slide's contrast: a gentler curve keeps highlights and range
        let type_contrast = if ft == FilmType::Positive { 0.8 } else { 1.0 };
        let curve = if edit_only {
            Curve {
                pivot: 0.5,
                contrast: 1.0,
                sc: 1.0,
                hc: 1.0,
                s: 0.0,
                k_lo: 200.0,
                k_hi: 200.0,
                black,
                white,
            }
        } else {
            Curve {
                pivot: cp.pivot as f32,
                contrast: (cp.contrast * type_contrast) as f32,
                sc: cp.shadow_contrast as f32,
                hc: cp.highlight_contrast as f32,
                s: cp.s_curve as f32,
                k_lo,
                k_hi,
                black,
                white,
            }
        };
        let points = match o.curve_fidelity {
            CurveFidelity::Auto => None,
            CurveFidelity::Smooth => Some(4),
            CurveFidelity::Precise => Some(14),
            CurveFidelity::Manual => Some(o.curve_points.clamp(2, 14) as usize),
        };
        let lut = points.map(|n| MonoSpline::sample(|t| curve.eval(t), n));
        let is_bw = info.is_bw;
        let colour = !is_bw;
        let model = o.color_model;
        let mut shift = [0f64; 3];
        if colour {
            let fixed = wb.fixed_shift();
            let tt = color::temp_tint_shift(o.temp, o.tint);
            let mt = if edit_only { [0.0; 3] } else { model.tint() };
            for c in 0..3 {
                shift[c] = fixed[c] + wb.avg_weight() * pts.gray_world[c] + tt[c] + mt[c] as f64;
            }
            shift = o.wb_density.apply(shift);
            if o.wb_type == WbType::LinearDynamic {
                let mr = (rng[0] + rng[1] + rng[2]) / 3.0;
                for c in 0..3 {
                    shift[c] *= rng[c] / mr;
                }
            }
        }
        let presat = if colour && model != ColorModel::None && !edit_only {
            color::pre_saturation_factor(o.pre_saturation) as f32
        } else {
            1.0
        };
        let mids_d = color::balance_delta(
            o.mids_cyan_red as f32,
            o.mids_magenta_green as f32,
            o.mids_blue_yellow as f32,
        );
        let mids = (mids_d != [0.0; 3]).then(|| mids_d.map(|v| 1.1f32.powf(-v)));
        let sat = if colour {
            (o.saturation * color::saturation_factor(o.saturation_level)) as f32
        } else {
            1.0
        };
        Renderer {
            film_type: ft,
            base: info.film_base_rgb.map(|v| (v as f32).max(EPS)),
            is_bw,
            lo,
            rng,
            exposure_dv: (sl.exposure as f64 * 2f64.log10()) as f32,
            gamma,
            curve,
            lut,
            sliders: sl,
            sliders_after: !sl.is_identity_after_curve(),
            separation: if colour && !edit_only {
                model.separation()
            } else {
                None
            },
            shift: shift.map(|v| v as f32),
            shift_after: o.process_order == ProcessOrder::TonesFirst,
            wb_type: o.wb_type,
            presat,
            process: if is_bw {
                ColorProcess::Classic
            } else {
                o.color_process
            },
            mids: if colour {
                mids
            } else {
                mids.map(|m| [m[1]; 3])
            },
            highs: color::balance_delta(
                o.highs_cyan_red as f32,
                o.highs_magenta_green as f32,
                o.highs_blue_yellow as f32,
            ),
            shadows: color::balance_delta(
                o.shadows_cyan_red as f32,
                o.shadows_magenta_green as f32,
                o.shadows_blue_yellow as f32,
            ),
            highs_range: o.highs_range as f32,
            shadows_range: o.shadows_range as f32,
            toning: o.toning,
            model_print: if colour && !edit_only {
                model.print().map(|p| p.compile())
            } else {
                None
            },
            look: if colour {
                o.look.print().map(|p| p.compile())
            } else {
                None
            },
            bw_print: if is_bw {
                BwPrint::new(o.bw_paper, o.bw_toner, o.bw_toner_strength)
            } else {
                None
            },
            look_amount: o.look_amount as f32,
            sat,
            legacy_sat: o.saturation != 1.0,
            clip: o.clip_method,
        }
    }

    #[inline]
    fn tone(&self, t: f64) -> f32 {
        let t = if t > 0.0 { t.powf(self.gamma) } else { t };
        match &self.lut {
            None => self.curve.eval(t as f32),
            Some(s) => s.eval(t as f32),
        }
    }

    /// The pre-saturation factor in effect (1 for B&W and the None model).
    pub fn pre_saturation(&self) -> f64 {
        self.presat as f64
    }

    /// Normalised density of one linear pixel (before the tone curve), after WB / model / pre-sat.
    pub fn normalised(&self, p: [f32; 3]) -> [f64; 3] {
        let mut v = density(p, self.base, self.film_type);
        if self.is_bw {
            v = [luma(v); 3];
        }
        if self.exposure_dv != 0.0 {
            v = v.map(|x| x + self.exposure_dv);
        }
        let mut t = [0, 1, 2].map(|c| (v[c] as f64 - self.lo[c]) / self.rng[c]);
        if let Some(m) = &self.separation {
            let tf = t.map(|x| x as f32);
            t = [0, 1, 2].map(|r| (m[r][0] * tf[0] + m[r][1] * tf[1] + m[r][2] * tf[2]) as f64);
        }
        if !self.shift_after && self.shift != [0.0; 3] {
            for c in 0..3 {
                t[c] += (self.shift[c] * self.wb_type.weight(t[c] as f32)) as f64;
            }
        }
        if self.toning == Toning::Vintage && (self.highs != [0.0; 3] || self.shadows != [0.0; 3]) {
            let l = luma(t.map(|x| x as f32));
            let (wh, ws) = (
                color::highs_mask(l, self.highs_range),
                color::shadows_mask(l, self.shadows_range),
            );
            for c in 0..3 {
                t[c] += (0.004 * (self.highs[c] * wh + self.shadows[c] * ws)) as f64;
            }
        }
        if self.presat != 1.0 {
            let m = (t[0] + t[1] + t[2]) / 3.0;
            t = t.map(|x| m + self.presat as f64 * (x - m));
        }
        t
    }

    /// Render one linear pixel to a display value in [0, 1].
    pub fn pixel(&self, p: [f32; 3]) -> [f32; 3] {
        let t = self.normalised(p);
        let mut q = [0f32; 3];
        match self.process {
            ColorProcess::Classic => {
                for c in 0..3 {
                    q[c] = self.tone(t[c]);
                }
                if self.sliders_after {
                    q = q.map(|y| self.sliders.after_curve(y));
                }
            }
            ColorProcess::Refined => {
                let l = (t[0] * crate::LUMA[0] as f64)
                    + (t[1] * crate::LUMA[1] as f64)
                    + (t[2] * crate::LUMA[2] as f64);
                let h = 2e-3;
                let yl = self.tone(l);
                let slope = (self.tone(l + h) - self.tone(l - h)) / (2.0 * h) as f32;
                // keep some chroma where the curve flattens (toe/shoulder), like a print
                let slope =
                    slope.max(0.25 * (self.tone(0.5 + h) - self.tone(0.5 - h)) / (2.0 * h) as f32);
                for c in 0..3 {
                    q[c] = yl + slope * (t[c] - l) as f32;
                }
                if self.sliders_after {
                    let d = self.sliders.after_curve(yl) - yl;
                    q = q.map(|y| y + d);
                }
            }
        }
        if self.shift_after && self.shift != [0.0; 3] {
            for c in 0..3 {
                q[c] += self.shift[c] * 0.6 * self.wb_type.weight(q[c]);
            }
        }
        if let Some(m) = &self.mids {
            for c in 0..3 {
                if q[c] > 0.0 {
                    q[c] = q[c].powf(m[c]);
                }
            }
        }
        if let Some(bp) = &self.bw_print {
            q = bp.apply(q[1]);
        }
        if self.toning == Toning::Standard && (self.highs != [0.0; 3] || self.shadows != [0.0; 3]) {
            let l = luma(q);
            let (wh, ws) = (
                color::highs_mask(l, self.highs_range),
                color::shadows_mask(l, self.shadows_range),
            );
            for c in 0..3 {
                q[c] += 0.0025 * (self.highs[c] * wh + self.shadows[c] * ws);
            }
        }
        if let Some(mp) = &self.model_print {
            q = mp.apply(q);
        }
        if let Some(lk) = &self.look {
            let a = self.look_amount;
            let r = lk.apply(q);
            q = [0, 1, 2].map(|c| q[c] + a * (r[c] - q[c]));
        }
        if !self.is_bw && self.legacy_sat_or_level() {
            let l = luma(q);
            q = q.map(|v| l + self.sat * (v - l));
        }
        color::clip(q, self.clip)
    }

    #[inline]
    fn legacy_sat_or_level(&self) -> bool {
        self.legacy_sat || self.sat != 1.0
    }

    /// [`Renderer::render`], with the film outside `inside` (x0, y0, x1, y1: the photo in a
    /// `crop: sprockets` frame) rendered as film: a negative's sprocket holes are bare light, which
    /// would invert past the film base; they come out as the clear base does, the darkest film
    /// value (D57). The photo renders exactly as [`Renderer::render`] does.
    pub fn render_film(&self, frame: &Rgb32f, inside: (usize, usize, usize, usize)) -> Rgb32f {
        let (x0, y0, x1, y1) = inside;
        let w = frame.width;
        Rgb32f {
            width: w,
            height: frame.height,
            data: frame
                .data
                .par_iter()
                .enumerate()
                .map(|(i, &p)| {
                    let (x, y) = (i % w, i / w);
                    let outside = x < x0 || x >= x1 || y < y0 || y >= y1;
                    if outside && self.film_type == FilmType::Negative {
                        self.pixel([0, 1, 2].map(|c| p[c].min(self.base[c])))
                    } else {
                        self.pixel(p)
                    }
                })
                .collect(),
        }
    }

    pub fn render(&self, frame: &Rgb32f) -> Rgb32f {
        Rgb32f {
            width: frame.width,
            height: frame.height,
            data: frame.data.par_iter().map(|&p| self.pixel(p)).collect(),
        }
    }
}

/// Monotone cubic (Fritsch–Carlson) through `n` samples of a curve on t ∈ [−0.25, 1.25].
#[derive(Clone, Debug)]
pub struct MonoSpline {
    x: Vec<f32>,
    y: Vec<f32>,
    m: Vec<f32>,
}

impl MonoSpline {
    pub fn sample(f: impl Fn(f32) -> f32, n: usize) -> MonoSpline {
        let n = n.max(2);
        // interior points on [0, 1]; the ends hold the curve's floor and ceiling
        let mut x: Vec<f32> = (0..n).map(|i| i as f32 / (n - 1) as f32).collect();
        x.insert(0, -0.25);
        x.push(1.25);
        let y: Vec<f32> = x.iter().map(|&v| f(v)).collect();
        let k = x.len();
        let d: Vec<f32> = (0..k - 1)
            .map(|i| (y[i + 1] - y[i]) / (x[i + 1] - x[i]))
            .collect();
        let mut m = vec![0f32; k];
        m[0] = d[0];
        m[k - 1] = d[k - 2];
        for i in 1..k - 1 {
            m[i] = if d[i - 1] * d[i] <= 0.0 {
                0.0
            } else {
                (d[i - 1] + d[i]) / 2.0
            };
        }
        for i in 0..k - 1 {
            if d[i] == 0.0 {
                m[i] = 0.0;
                m[i + 1] = 0.0;
                continue;
            }
            let (a, b) = (m[i] / d[i], m[i + 1] / d[i]);
            let s = a * a + b * b;
            if s > 9.0 {
                let tau = 3.0 / s.sqrt();
                m[i] = tau * a * d[i];
                m[i + 1] = tau * b * d[i];
            }
        }
        MonoSpline { x, y, m }
    }

    pub fn eval(&self, t: f32) -> f32 {
        let k = self.x.len();
        if t <= self.x[0] {
            return self.y[0];
        }
        if t >= self.x[k - 1] {
            return self.y[k - 1];
        }
        let i = self
            .x
            .partition_point(|&v| v <= t)
            .saturating_sub(1)
            .min(k - 2);
        let h = self.x[i + 1] - self.x[i];
        let s = (t - self.x[i]) / h;
        let (h00, h10, h01, h11) = (
            (1.0 + 2.0 * s) * (1.0 - s) * (1.0 - s),
            s * (1.0 - s) * (1.0 - s),
            s * s * (3.0 - 2.0 * s),
            s * s * (s - 1.0),
        );
        h00 * self.y[i] + h10 * h * self.m[i] + h01 * self.y[i + 1] + h11 * h * self.m[i + 1]
    }
}

/// Convert a cropped linear frame to a display-referred positive in [0, 1]: [`analyze`] then
/// [`Renderer`].
pub fn invert_frame(
    frame: &Rgb32f,
    base_rgb: Option<[f64; 3]>,
    o: &ConvertOptions,
) -> (Rgb32f, InvertInfo) {
    let info = analyze(frame, base_rgb, o);
    let out = Renderer::new(&info, o).render(frame);
    (out, info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spline_follows_and_stays_monotonic() {
        let o = ConvertOptions::default();
        let cp = o.curve_params();
        let c = Curve {
            pivot: cp.pivot as f32,
            contrast: cp.contrast as f32,
            sc: 1.0,
            hc: 1.0,
            s: cp.s_curve as f32,
            k_lo: 40.0,
            k_hi: 40.0,
            black: cp.black as f32,
            white: cp.white as f32,
        };
        let s = MonoSpline::sample(|t| c.eval(t), 14);
        let mut prev = -1.0;
        let mut maxerr = 0f32;
        for i in 0..=200 {
            let t = i as f32 / 200.0;
            let v = s.eval(t);
            assert!(v >= prev - 1e-6);
            prev = v;
            maxerr = maxerr.max((v - c.eval(t)).abs());
        }
        assert!(maxerr < 0.03, "14-point spline error {maxerr}");
    }

    #[test]
    fn lab_standard_equals_the_custom_fields_of_default() {
        let mut o = ConvertOptions::default();
        let a = o.curve_params();
        o.tone_profile = ToneProfile::Custom;
        assert_eq!(a, o.curve_params());
    }

    #[test]
    fn analysis_rect_insets() {
        assert_eq!(analysis_rect(100, 50, 5.0), [5, 2, 95, 48]);
        assert_eq!(analysis_rect(100, 50, 0.0), [0, 0, 100, 50]);
        let r = analysis_rect(3, 3, 25.0);
        assert!(r[2] > r[0] && r[3] > r[1]);
    }

    #[test]
    fn blank_frame_renders_without_panic() {
        let f = Rgb32f {
            width: 40,
            height: 30,
            data: vec![[0.5; 3]; 1200],
        };
        let (pos, info) = invert_frame(&f, None, &ConvertOptions::default());
        assert!(info.blank);
        assert!(pos.data.iter().all(|p| p.iter().all(|v| v.is_finite())));
    }
}
