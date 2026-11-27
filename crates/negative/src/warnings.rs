//! Capture-guide checks: exposure drift across a roll (Roll Analysis assumes one light, one manual
//! exposure) and non-raw inputs (a camera JPEG/TIFF loses the latitude a raw scan keeps).

use crate::source::SourceKind;
use serde::{Deserialize, Serialize};

/// What one frame contributes to the roll checks.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameCapture {
    pub file: String,
    /// Film base luminance (linear) when a rebate or the brightest film was sampled.
    pub base_luma: Option<f64>,
    /// Camera exposure settings, when the file carries them.
    pub exposure_time: Option<f64>,
    pub f_number: Option<f64>,
    pub iso: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Warning {
    /// "exposure-drift", "settings-changed", "non-raw", "8-bit".
    pub code: String,
    pub file: Option<String>,
    pub message: String,
}

/// Film-base brightness varying more than this (stops) across a roll is flagged.
pub const DRIFT_STOPS: f64 = 1.0 / 3.0;

/// Roll checks: base brightness drift (stops) and changed camera settings.
pub fn roll_checks(frames: &[FrameCapture]) -> Vec<Warning> {
    let mut out = vec![];
    let lum: Vec<(&str, f64)> = frames
        .iter()
        .filter_map(|f| {
            f.base_luma
                .filter(|v| *v > 0.0)
                .map(|v| (f.file.as_str(), v))
        })
        .collect();
    if lum.len() >= 2 {
        let mut v: Vec<f64> = lum.iter().map(|x| x.1).collect();
        v.sort_by(f64::total_cmp);
        let med = v[v.len() / 2];
        for (file, l) in &lum {
            let stops = (l / med).log2();
            if stops.abs() > DRIFT_STOPS {
                out.push(Warning {
                    code: "exposure-drift".into(),
                    file: Some(file.to_string()),
                    message: format!(
                        "film base is {:+.2} stops from the roll median: light or exposure changed; roll analysis may be off for this frame",
                        stops
                    ),
                });
            }
        }
    }
    // the roll's usual settings: the most common (shutter, aperture, ISO) combination
    let key = |f: &FrameCapture| {
        (
            f.exposure_time.map(f64::to_bits),
            f.f_number.map(f64::to_bits),
            f.iso,
        )
    };
    let with: Vec<&FrameCapture> = frames
        .iter()
        .filter(|f| f.exposure_time.is_some() || f.f_number.is_some() || f.iso.is_some())
        .collect();
    let usual = with
        .iter()
        .max_by_key(|f| with.iter().filter(|g| key(g) == key(f)).count())
        .copied();
    if let Some(r) = usual {
        let fmt = |f: &FrameCapture| {
            format!(
                "{} s, f/{}, ISO {}",
                f.exposure_time
                    .map_or("?".into(), |t| if t > 0.0 && t < 1.0 {
                        format!("1/{:.0}", 1.0 / t)
                    } else {
                        format!("{t}")
                    }),
                f.f_number.map_or("?".into(), |v| format!("{v}")),
                f.iso.map_or("?".into(), |v| v.to_string())
            )
        };
        for f in &with {
            if key(f) != key(r) {
                out.push(Warning {
                    code: "settings-changed".into(),
                    file: Some(f.file.clone()),
                    message: format!(
                        "camera settings {} differ from the roll's usual {}; use one manual exposure for the whole roll",
                        fmt(f),
                        fmt(r)
                    ),
                });
            }
        }
    }
    out
}

/// Input checks for one file.
pub fn input_checks(file: &str, kind: SourceKind, bits: u8, camera: Option<&str>) -> Vec<Warning> {
    let mut out = vec![];
    if matches!(kind, SourceKind::Jpeg | SourceKind::Tiff) && camera.is_some() {
        out.push(Warning {
            code: "non-raw".into(),
            file: Some(file.into()),
            message: format!(
                "camera {} capture ({}): shoot RAW for camera scanning; a processed file has less latitude and a baked-in curve",
                if kind == SourceKind::Jpeg { "JPEG" } else { "TIFF" },
                camera.unwrap_or("")
            ),
        });
    }
    if bits <= 8 && kind != SourceKind::CameraRaw {
        out.push(Warning {
            code: "8-bit".into(),
            file: Some(file.into()),
            message: "8-bit input: inversion stretches the tones and may band; use a 16-bit scan"
                .into(),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drift_and_settings() {
        let f = |n: &str, l: f64, t: f64| FrameCapture {
            file: n.into(),
            base_luma: Some(l),
            exposure_time: Some(t),
            f_number: Some(8.0),
            iso: Some(100),
        };
        let w = roll_checks(&[f("a", 0.50, 0.01), f("b", 0.51, 0.01), f("c", 0.30, 0.02)]);
        assert!(
            w.iter()
                .any(|x| x.code == "exposure-drift" && x.file.as_deref() == Some("c"))
        );
        assert!(
            w.iter()
                .any(|x| x.code == "settings-changed" && x.file.as_deref() == Some("c"))
        );
        assert!(!w.iter().any(|x| x.file.as_deref() == Some("b")));
    }

    #[test]
    fn non_raw() {
        assert_eq!(
            input_checks("x.jpg", SourceKind::Jpeg, 8, Some("Sony A7")).len(),
            2
        );
        assert!(input_checks("x.tif", SourceKind::Tiff, 16, None).is_empty());
        assert!(input_checks("x.nef", SourceKind::CameraRaw, 14, Some("Nikon")).is_empty());
    }
}
