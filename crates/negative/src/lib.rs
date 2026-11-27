//! Film negative → positive conversion, a Rust port of film-scan-pipeline's `negconvert.py` (v4) and the
//! geometry half of `detect_v3.py`.
//!
//! Colour space decision (2026-10-08, "option (a)"): all film maths runs on **white-balanced camera RGB**
//! (no colour matrix), the physically right space for a per-channel film-base divide. The Python
//! reference is re-baselined the same way (the author's golden-data script: rawpy `output_color=raw`,
//! `adjust_maximum_thr=0`), and the golden tests compare against it.
//!
//! Stages: [`raw`] (decode with `lightcraft-raw`, rawpy-compatible linear / half-size / 8-bit preview)
//! → [`frame`] (frame bbox + film base, using [`detect`] and the OpenCV-compatible primitives in [`cv`])
//! → [`invert`] (log density, percentile black/white points, auto-gamma, soft tone)
//! → [`output`] (rotation, JPEG with sRGB ICC, 16-bit TIFF). [`convert`] strings them together.
#![forbid(unsafe_code)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]

pub mod autocrop;
pub mod color;
pub mod convert;
pub mod cv;
pub mod detect;
pub mod edgeframe;
pub mod edgeprint;
pub mod filmcrop;
pub mod frame;
pub mod invert;
pub mod metadata;
pub mod npy;
pub mod ocr;
pub mod orient;
pub mod output;
pub mod person;
pub mod print;
pub mod raw;
#[cfg(feature = "lgpl-raw")]
pub mod rawfallback;
pub mod roll;
pub mod settings;
pub mod source;
pub mod sprocket;
pub mod stats;
pub mod tone;
pub mod upright;
pub mod warnings;

pub use convert::{Converted, Job, analyze_file, convert, convert_file, find_inputs, find_nefs};
pub use frame::FrameInfo;
pub use invert::{
    ConvertOptions, CropMode, FilmType, FlipMode, InvertInfo, Mode, Renderer, WbMode, analyze,
    invert_frame,
};
pub use lightcraft_raster::Rgb32f;

/// Rec.709 luma weights, as `negconvert.LUMA`.
pub const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];
/// `negconvert.EPS`.
pub const EPS: f32 = 1e-4;
/// Linear values above this are treated as clipped (`negconvert.SAT_LINEAR`).
pub const SAT_LINEAR: f32 = 0.98;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("raw decode: {0}")]
    Raw(#[from] lightcraft_raw::RawError),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("jpeg: {0}")]
    Jpeg(String),
    #[error("tiff: {0}")]
    Tiff(String),
    #[error("{0}")]
    Invalid(String),
    /// Another program holds the roll library's lock (it is changing the library); try again.
    #[error("roll library {0} is busy (another program is changing it); try again")]
    RollLibraryBusy(std::path::PathBuf),
    /// Another program holds the preset file's lock (it is saving it); try again.
    #[error("preset {0} is busy (another program is saving it); try again")]
    PresetBusy(std::path::PathBuf),
    /// The preset file is not the revision the caller read ([`settings::save_preset_checked`]):
    /// another program saved it in between. Read it again before saving.
    #[error("preset {0} changed since it was read (another program saved it); reload it first")]
    PresetChanged(std::path::PathBuf),
}

pub type Result<T> = std::result::Result<T, Error>;

/// `p @ LUMA` in float32, left to right like numpy's 3-element dot.
#[inline]
pub fn luma(p: [f32; 3]) -> f32 {
    p[0] * LUMA[0] + p[1] * LUMA[1] + p[2] * LUMA[2]
}
