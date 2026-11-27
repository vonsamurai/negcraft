//! Input reading: camera raws, scanner raw DNGs (LinearRaw / monochrome), 16-bit TIFF (gamma 1.0,
//! 1.8, 2.2 or ICC-tagged) and 8-bit JPEG, with source auto-detection.
//!
//! Every source ends up as **linear RGB** in the scan's own channel space (camera RGB for raws, the
//! scanner's RGB for scans): that is the space the film-base divide is physically right in.

use crate::raw::Negative;
use crate::{Error, Result};
use lightcraft_codecs::{DecodeOptions, Format, SpaceOrigin, Trc};
use lightcraft_raster::Rgb32f;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// What the file is (detected).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SourceKind {
    /// Bayer camera raw (DSLR / mirrorless scan).
    CameraRaw,
    /// Scanner raw DNG: LinearRaw RGB or monochrome (VueScan / SilverFast style).
    ScannerDng,
    /// TIFF scan.
    Tiff,
    /// JPEG.
    Jpeg,
}

/// How to read the input (`ConvertOptions::source`). `Auto` picks from the file itself.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SourceSetting {
    #[default]
    Auto,
    /// Digital camera scan (raw).
    Camera,
    /// Scanner raw DNG.
    ScannerDng,
    /// TIFF or JPEG scan.
    TiffJpeg,
}

/// Encoding of a TIFF/JPEG scan's values (`ConvertOptions::input_gamma`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum InputGamma {
    /// Embedded ICC profile if any; otherwise 16-bit → linear (1.0), 8-bit → sRGB.
    #[default]
    #[serde(rename = "auto")]
    Auto,
    #[serde(rename = "1.0")]
    Linear,
    #[serde(rename = "1.8")]
    G18,
    #[serde(rename = "2.2")]
    G22,
}

impl InputGamma {
    pub fn parse(s: &str) -> Option<InputGamma> {
        Some(match s {
            "auto" => InputGamma::Auto,
            "1" | "1.0" | "linear" => InputGamma::Linear,
            "1.8" => InputGamma::G18,
            "2.2" => InputGamma::G22,
            _ => return None,
        })
    }
}

/// A loaded scan.
pub struct Loaded {
    pub kind: SourceKind,
    /// Full-resolution linear RGB, clamped to [0, 1].
    pub image: Rgb32f,
    /// Bits per sample in the file.
    pub bits: u8,
    /// The camera raw, for the D3200 holder detector (`frame::analyze`) and its rawpy-exact previews.
    pub negative: Option<Negative>,
    /// EXIF/TIFF Make + Model when the file carries them (a camera capture saved as JPEG/TIFF).
    pub camera: Option<String>,
    /// EXIF/TIFF Software tag.
    pub software: Option<String>,
    /// How the values were linearised ("camera raw", "icc", "gamma 2.2", ...).
    pub linearised_by: String,
    /// Camera exposure settings from the file's metadata (camera raws).
    pub capture: Capture,
    /// Linear file primaries to linear sRGB, when a tagged TIFF/JPEG is not sRGB (Adobe RGB,
    /// ProPhoto, ...) or an RGB scanner DNG carries a colour matrix (white-balanced as shot).
    /// Applied to positives and Edit Only; a negative keeps the scanner values.
    pub to_srgb: Option<[[f32; 3]; 3]>,
}

/// Camera exposure settings of a capture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Capture {
    pub exposure_time: Option<f64>,
    pub f_number: Option<f64>,
    pub iso: Option<u32>,
    /// When the frame was shot (the scan's camera clock, seconds from 1970 as written, no zone):
    /// frames shot close together were scanned in one sitting (D85).
    #[serde(skip)]
    pub taken: Option<i64>,
}

/// Seconds from 1970-01-01 of a calendar date and time (proleptic Gregorian, no zone).
pub fn seconds(year: i64, month: i64, day: i64, hour: i64, minute: i64, second: i64) -> i64 {
    // days from civil (H. Hinnant)
    let (m, d) = (month, day);
    let y = year - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * ((m + 9) % 12) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    days * 86_400 + hour * 3600 + minute * 60 + second
}

/// Detect the source kind from the file bytes (magic numbers and TIFF/DNG tags), not the extension.
pub fn detect(bytes: &[u8]) -> Option<SourceKind> {
    match lightcraft_codecs::sniff(bytes)? {
        Format::Jpeg => Some(SourceKind::Jpeg),
        Format::Tiff => Some(SourceKind::Tiff),
        Format::RawTiffLike | Format::RawOther => {
            let info = lightcraft_raw::probe_info(bytes).ok()?;
            if info.cfa.as_ref().is_some_and(|c| c.is_bayer()) {
                Some(SourceKind::CameraRaw)
            } else {
                Some(SourceKind::ScannerDng)
            }
        }
        _ => None,
    }
}

/// Load a scan as linear RGB.
pub fn load(path: &Path, setting: SourceSetting, gamma: InputGamma) -> Result<Loaded> {
    let bytes = std::fs::read(path)?;
    load_bytes(&bytes, setting, gamma)
}

pub fn load_bytes(bytes: &[u8], setting: SourceSetting, gamma: InputGamma) -> Result<Loaded> {
    match load_lightcraft(bytes, setting, gamma) {
        // lightcraft-raw does not know the file or its variant (Fuji compressed RAF): the LGPL
        // fallback decoder, when built in (feature `lgpl-raw`, O8); its own failure reports the
        // original error
        Err(e) if fallback_applies(&e, setting) => fallback(bytes).ok_or(e),
        r => r,
    }
}

/// Whether a lightcraft failure is one the fallback decoder may take: an unrecognised file, or a
/// raw variant lightcraft-raw reports as unsupported or not a raw; never for TIFF/JPEG settings.
fn fallback_applies(e: &Error, setting: SourceSetting) -> bool {
    if !cfg!(feature = "lgpl-raw") || setting == SourceSetting::TiffJpeg {
        return false;
    }
    match e {
        Error::Raw(lightcraft_raw::RawError::Unsupported(_) | lightcraft_raw::RawError::NotRaw) => {
            true
        }
        Error::Invalid(m) => m == UNRECOGNISED,
        _ => false,
    }
}

const UNRECOGNISED: &str = "unrecognised input format";

/// Whether this file needs the fallback raw decoder: lightcraft-raw does not recognise it, or
/// reports its raw variant unsupported (TIFF and JPEG never do). What `negcraft to-dng` converts.
pub fn needs_fallback(bytes: &[u8]) -> bool {
    match detect(bytes) {
        None => true,
        Some(SourceKind::CameraRaw | SourceKind::ScannerDng) => matches!(
            lightcraft_raw::decode(bytes),
            Err(lightcraft_raw::RawError::Unsupported(_) | lightcraft_raw::RawError::NotRaw)
        ),
        Some(_) => false,
    }
}

/// The fallback decode as a camera raw (`None` when it fails too, or is not built in).
#[cfg(feature = "lgpl-raw")]
fn fallback(bytes: &[u8]) -> Option<Loaded> {
    let f = crate::rawfallback::decode(bytes).ok()?;
    Some(Loaded {
        kind: SourceKind::CameraRaw,
        image: f.image,
        bits: f.bits,
        negative: None,
        camera: f.camera,
        software: None,
        linearised_by: "camera raw (rawler)".into(),
        capture: Capture::default(),
        to_srgb: None,
    })
}

#[cfg(not(feature = "lgpl-raw"))]
fn fallback(_: &[u8]) -> Option<Loaded> {
    None
}

/// The lightcraft decoders (every input but the fallback's).
fn load_lightcraft(bytes: &[u8], setting: SourceSetting, gamma: InputGamma) -> Result<Loaded> {
    let kind = detect(bytes).ok_or_else(|| Error::Invalid(UNRECOGNISED.into()))?;
    // An explicit setting must agree with the file; it changes interpretation, not the decoder.
    let ok = match setting {
        SourceSetting::Auto => true,
        SourceSetting::Camera => kind == SourceKind::CameraRaw,
        SourceSetting::ScannerDng => kind == SourceKind::ScannerDng,
        SourceSetting::TiffJpeg => matches!(kind, SourceKind::Tiff | SourceKind::Jpeg),
    };
    if !ok {
        return Err(Error::Invalid(format!(
            "source {setting:?} does not match the file ({kind:?})"
        )));
    }
    match kind {
        SourceKind::CameraRaw => {
            let neg = Negative::from_bytes(bytes)?;
            let image = neg.linear_full()?;
            let m = &neg.raw.metadata;
            let camera = join_make_model(m.make.clone(), m.model.clone());
            let capture = Capture {
                exposure_time: m.exposure_time,
                f_number: m.f_number,
                iso: m.iso,
                taken: m.capture_time.as_ref().map(|t| {
                    seconds(
                        t.year.into(),
                        t.month.into(),
                        t.day.into(),
                        t.hour.into(),
                        t.minute.into(),
                        t.second.into(),
                    )
                }),
            };
            Ok(Loaded {
                kind,
                image,
                bits: neg.raw.bits as u8,
                camera,
                software: None,
                negative: Some(neg),
                linearised_by: "camera raw".into(),
                capture,
                to_srgb: None,
            })
        }
        SourceKind::ScannerDng => load_scanner_dng(bytes),
        SourceKind::Tiff | SourceKind::Jpeg => load_scan(bytes, kind, gamma),
    }
}

fn load_scanner_dng(bytes: &[u8]) -> Result<Loaded> {
    let raw = lightcraft_raw::decode(bytes)?;
    let n = raw.normalized()?;
    if !(n.cpp == 1 || n.cpp == 3) || n.cfa.is_some() {
        return Err(Error::Invalid(format!(
            "unsupported scanner DNG layout ({} samples per pixel)",
            n.cpp
        )));
    }
    let crop = raw.crop;
    let mut data = Vec::with_capacity(n.width * n.height);
    for i in 0..n.width * n.height {
        let p = if n.cpp == 3 {
            [n.data[i * 3], n.data[i * 3 + 1], n.data[i * 3 + 2]]
        } else {
            [n.data[i]; 3]
        };
        data.push(p.map(|v| v.clamp(0.0, 1.0)));
    }
    let mut image = Rgb32f {
        width: n.width,
        height: n.height,
        data,
    };
    // DNG DefaultCrop (relative to the active area), when it is a real sub-rectangle
    if crop.width > 0
        && crop.height > 0
        && crop.x + crop.width <= image.width
        && crop.y + crop.height <= image.height
        && (crop.width, crop.height) != (image.width, image.height)
    {
        image = image.into_crop(crop.x, crop.y, crop.width, crop.height);
    }
    let software = raw.metadata.software.clone();
    // an RGB scanner DNG with a colour matrix: its as-shot white-balanced camera RGB to linear sRGB
    // (used for positives and Edit Only; a negative keeps the scanner values, like a TIFF)
    let to_srgb = (n.cpp == 3 && lightcraft_raw::color::has_matrix(&raw.color)).then(|| {
        use lightcraft_color::{Mat3, REC2020, SRGB};
        let white = lightcraft_raw::color::as_shot_white_xy(&raw);
        let t = lightcraft_raw::color::camera_transform(&raw, white);
        let wb = t.wb.map(|v| v as f64);
        REC2020
            .to_space(&SRGB)
            .mul(&t.matrix)
            .mul(&Mat3::diag(wb[0], wb[1], wb[2]))
            .0
            .map(|r| r.map(|v| v as f32))
    });
    Ok(Loaded {
        kind: SourceKind::ScannerDng,
        image,
        bits: raw.bits as u8,
        camera: None,
        software,
        negative: None,
        linearised_by: if to_srgb.is_some() {
            "dng (colour matrix)".into()
        } else {
            "dng".into()
        },
        capture: Capture::default(),
        to_srgb,
    })
}

fn load_scan(bytes: &[u8], kind: SourceKind, gamma: InputGamma) -> Result<Loaded> {
    let d = lightcraft_codecs::decode(bytes, DecodeOptions::default())
        .map_err(|e| Error::Invalid(format!("decode: {e}")))?;
    let tagged = matches!(
        d.space.origin,
        SpaceOrigin::IccMatrixTrc | SpaceOrigin::IccCms | SpaceOrigin::Container
    );
    // The decoder linearised with the file's curve (sRGB when untagged). Undo it to get the stored
    // values back, then apply the curve we decide on.
    let stored_trc = d.space.trc.clone();
    let target: Option<f32> = match gamma {
        InputGamma::Linear => Some(1.0),
        InputGamma::G18 => Some(1.8),
        InputGamma::G22 => Some(2.2),
        InputGamma::Auto if tagged => None,
        InputGamma::Auto if d.bit_depth >= 16 => Some(1.0),
        InputGamma::Auto => None, // 8-bit untagged: the decoder's sRGB assumption
    };
    let to_srgb = {
        let m = d.space.to_space(&lightcraft_color::SRGB).0;
        let id =
            (0..3).all(|r| (0..3).all(|c| (m[r][c] - if r == c { 1.0 } else { 0.0 }).abs() < 1e-4));
        (tagged && !id).then(|| m.map(|r| r.map(|v| v as f32)))
    };
    let mut image = orient(d.image, d.orientation);
    let linearised_by = match (target, &stored_trc) {
        (None, _) => {
            if tagged {
                "icc".to_string()
            } else {
                "srgb (untagged 8-bit)".to_string()
            }
        }
        (Some(g), Some(trc)) => {
            let trc: [Trc; 3] = trc.clone();
            use rayon::prelude::*;
            image.data.par_iter_mut().for_each(|p| {
                for c in 0..3 {
                    let enc = trc[c].from_linear(p[c]).clamp(0.0, 1.0);
                    p[c] = if g == 1.0 { enc } else { enc.powf(g) };
                }
            });
            format!("gamma {g:.1}")
        }
        (Some(_), None) => {
            return Err(Error::Invalid(
                "cannot reinterpret the encoding of this file (unknown curve)".into(),
            ));
        }
    };
    use rayon::prelude::*;
    image
        .data
        .par_iter_mut()
        .for_each(|p| *p = p.map(|v| v.clamp(0.0, 1.0)));
    let (camera, software) = d
        .exif
        .as_deref()
        .map(exif_make_model_software)
        .or_else(|| (kind == SourceKind::Tiff).then(|| exif_make_model_software(bytes)))
        .unwrap_or((None, None));
    Ok(Loaded {
        kind,
        image,
        bits: d.bit_depth,
        camera,
        software,
        negative: None,
        linearised_by,
        capture: Capture::default(),
        to_srgb,
    })
}

/// Apply an EXIF orientation (1..=8) so the image is upright as displayed.
pub fn orient(img: Rgb32f, o: u16) -> Rgb32f {
    let (w, h) = (img.width, img.height);
    let src = |x: usize, y: usize| img.data[y * w + x];
    match o {
        2 => Rgb32f::from_fn(w, h, |x, y| src(w - 1 - x, y)),
        3 => Rgb32f::from_fn(w, h, |x, y| src(w - 1 - x, h - 1 - y)),
        4 => Rgb32f::from_fn(w, h, |x, y| src(x, h - 1 - y)),
        5 => Rgb32f::from_fn(h, w, |x, y| src(y, x)),
        6 => Rgb32f::from_fn(h, w, |x, y| src(y, h - 1 - x)),
        7 => Rgb32f::from_fn(h, w, |x, y| src(w - 1 - y, h - 1 - x)),
        8 => Rgb32f::from_fn(h, w, |x, y| src(w - 1 - y, x)),
        _ => img,
    }
}

/// Make + Model and Software from a TIFF structure (a TIFF file or a JPEG's EXIF block).
fn exif_make_model_software(tiff: &[u8]) -> (Option<String>, Option<String>) {
    let Ok(t) = lightcraft_tiff_lite::read_ifd0_strings(tiff) else {
        return (None, None);
    };
    (join_make_model(t.make, t.model), t.software)
}

fn join_make_model(make: Option<String>, model: Option<String>) -> Option<String> {
    match (make, model) {
        // "NIKON CORPORATION" + "NIKON D3200" reads better as the model alone
        (Some(a), Some(b))
            if b.to_lowercase()
                .starts_with(&a.split_whitespace().next().unwrap_or("").to_lowercase()) =>
        {
            Some(b)
        }
        (Some(a), Some(b)) => Some(format!("{a} {b}")),
        (Some(a), None) | (None, Some(a)) => Some(a),
        _ => None,
    }
}

/// Minimal IFD0 ASCII-tag reader (Make 271, Model 272, Software 305). Enough for source detection and
/// the capture-guide warning; no dependency on a full EXIF parser.
mod lightcraft_tiff_lite {
    pub struct Strings {
        pub make: Option<String>,
        pub model: Option<String>,
        pub software: Option<String>,
    }

    pub fn read_ifd0_strings(b: &[u8]) -> Result<Strings, ()> {
        if b.len() < 8 {
            return Err(());
        }
        let le = match &b[0..2] {
            b"II" => true,
            b"MM" => false,
            _ => return Err(()),
        };
        let u16a = |o: usize| -> Option<u16> {
            let s = b.get(o..o + 2)?;
            Some(if le {
                u16::from_le_bytes([s[0], s[1]])
            } else {
                u16::from_be_bytes([s[0], s[1]])
            })
        };
        let u32a = |o: usize| -> Option<u32> {
            let s = b.get(o..o + 4)?;
            Some(if le {
                u32::from_le_bytes([s[0], s[1], s[2], s[3]])
            } else {
                u32::from_be_bytes([s[0], s[1], s[2], s[3]])
            })
        };
        let ifd = u32a(4).ok_or(())? as usize;
        let n = u16a(ifd).ok_or(())? as usize;
        let mut out = Strings {
            make: None,
            model: None,
            software: None,
        };
        for i in 0..n.min(512) {
            let e = ifd + 2 + i * 12;
            let (Some(tag), Some(typ), Some(cnt)) = (u16a(e), u16a(e + 2), u32a(e + 4)) else {
                break;
            };
            if typ != 2 || !matches!(tag, 271 | 272 | 305) {
                continue;
            }
            let cnt = cnt as usize;
            let off = if cnt <= 4 {
                e + 8
            } else {
                u32a(e + 8).ok_or(())? as usize
            };
            let Some(raw) = b.get(off..off.saturating_add(cnt)) else {
                continue;
            };
            let s = String::from_utf8_lossy(raw)
                .trim_end_matches('\0')
                .trim()
                .to_string();
            if s.is_empty() {
                continue;
            }
            match tag {
                271 => out.make = Some(s),
                272 => out.model = Some(s),
                _ => out.software = Some(s),
            }
        }
        Ok(out)
    }
}

/// Raw-ish extensions a folder scan picks up (case-insensitive).
pub const INPUT_EXTENSIONS: &[&str] = &[
    "nef", "nrw", "cr2", "arw", "raf", "rw2", "pef", "dng", "tif", "tiff", "jpg", "jpeg",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fallback_takes_only_unknown_or_unsupported_raws() {
        use lightcraft_raw::RawError;
        let on = cfg!(feature = "lgpl-raw");
        let unsupported = Error::Raw(RawError::Unsupported("Fujifilm compressed RAF".into()));
        let unknown = Error::Invalid(UNRECOGNISED.into());
        assert_eq!(fallback_applies(&unsupported, SourceSetting::Auto), on);
        assert_eq!(fallback_applies(&unknown, SourceSetting::Camera), on);
        assert_eq!(
            fallback_applies(&Error::Raw(RawError::NotRaw), SourceSetting::Auto),
            on
        );
        // a raw lightcraft-raw knows but finds damaged, other errors, a TIFF/JPEG setting: never
        let corrupt = Error::Raw(RawError::Corrupt("short strip".into()));
        assert!(!fallback_applies(&corrupt, SourceSetting::Auto));
        assert!(!fallback_applies(
            &Error::Invalid("only Bayer raws are supported".into()),
            SourceSetting::Auto
        ));
        assert!(!fallback_applies(&unknown, SourceSetting::TiffJpeg));
    }

    #[test]
    fn exif_orientation() {
        // 3x2 image, pixel value = index; check where the stored top-left lands
        let img = Rgb32f::from_fn(3, 2, |x, y| [(y * 3 + x) as f32; 3]);
        let at = |o: u16, x: usize, y: usize| {
            let r = orient(img.clone(), o);
            r.data[y * r.width + x][0] as usize
        };
        // 6 = rotate 90 CW: stored top-left goes to the top-right; width becomes 2
        assert_eq!(orient(img.clone(), 6).width, 2);
        assert_eq!(at(6, 1, 0), 0);
        assert_eq!(at(6, 0, 0), 3);
        // 8 = rotate 90 CCW: stored top-left goes to the bottom-left
        assert_eq!(at(8, 0, 2), 0);
        assert_eq!(at(3, 2, 1), 0);
        assert_eq!(at(2, 2, 0), 0);
        assert_eq!(at(4, 0, 1), 0);
        assert_eq!(at(5, 0, 0), 0);
        assert_eq!(at(5, 1, 0), 3);
        assert_eq!(at(7, 1, 2), 0);
    }

    #[test]
    fn ifd0_strings() {
        // little-endian TIFF, IFD0 at 8 with Make "Nikon" (inline is 4 bytes max, so offset) + Software "VS"
        let mut b = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        b.extend_from_slice(&2u16.to_le_bytes());
        // Make, ASCII, count 6, offset 38
        b.extend_from_slice(&271u16.to_le_bytes());
        b.extend_from_slice(&2u16.to_le_bytes());
        b.extend_from_slice(&6u32.to_le_bytes());
        b.extend_from_slice(&38u32.to_le_bytes());
        // Software, ASCII, count 3 inline "VS\0"
        b.extend_from_slice(&305u16.to_le_bytes());
        b.extend_from_slice(&2u16.to_le_bytes());
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(b"VS\0\0");
        b.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(b.len(), 38);
        b.extend_from_slice(b"Nikon\0");
        let (cam, sw) = exif_make_model_software(&b);
        assert_eq!(cam.as_deref(), Some("Nikon"));
        assert_eq!(sw.as_deref(), Some("VS"));
    }

    #[test]
    fn gamma_names() {
        assert_eq!(InputGamma::parse("1.8"), Some(InputGamma::G18));
        assert_eq!(
            serde_json::to_string(&InputGamma::G22).ok().as_deref(),
            Some("\"2.2\"")
        );
    }
}
