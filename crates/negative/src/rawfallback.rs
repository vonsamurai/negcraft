//! Fallback raw decoding with `rawler` (dnglab, LGPL-2.1; feature `lgpl-raw`, O8) for raws
//! `lightcraft-raw` rejects as unsupported or unrecognised: Fuji compressed RAF.
//!
//! Only the decode (unpacking, black and white levels, CFA layout, as-shot white balance) is
//! rawler's. The rest is the camera-raw contract of [`crate::raw::Negative::linear_full`]: the mosaic
//! is white-balanced with multipliers of minimum 1 and clipped before the demosaic, the demosaic is
//! `lightcraft-raw`'s (X-Trans: its directional method; Bayer: AHD), and the result is linear camera
//! RGB clipped to [0, 1].

use crate::{Error, Result};
use lightcraft_raster::Rgb32f;
use lightcraft_raw::{Cfa, Method, Normalized};
use rawler::rawimage::{RawImageData, RawPhotometricInterpretation};

/// A raw decoded by rawler, as linear camera RGB.
pub struct Fallback {
    pub image: Rgb32f,
    pub bits: u8,
    /// "Make Model", when the file names them.
    pub camera: Option<String>,
    /// The as-shot multipliers applied (minimum 1).
    pub wb: [f32; 3],
    /// Exif orientation code of the capture (1 = as stored).
    pub orientation: u16,
    /// rawler's colour matrices (XYZ to camera RGB), with their Exif illuminant codes.
    pub matrices: Vec<(u16, [[f64; 3]; 3])>,
}

/// Decode `bytes` with rawler (a CFA raw: Bayer or X-Trans), white-balance and demosaic as the
/// camera-raw path does.
pub fn decode(bytes: &[u8]) -> Result<Fallback> {
    let src = rawler::rawsource::RawSource::new_from_slice(bytes);
    let mut raw = rawler::decode(&src, &rawler::decoders::RawDecodeParams::default())
        .map_err(|e| Error::Invalid(format!("rawler: {e}")))?;
    let RawPhotometricInterpretation::Cfa(cfg) = raw.photometric.clone() else {
        return Err(Error::Invalid("rawler: not a CFA raw".into()));
    };
    if raw.cpp != 1 {
        return Err(Error::Invalid(format!(
            "rawler: {} samples per pixel, expected a mosaic",
            raw.cpp
        )));
    }
    let bits = raw.bps.min(255) as u8;
    // black and white levels: values 0..1 (rawler's per-CFA-position levels)
    raw.apply_scaling()
        .map_err(|e| Error::Invalid(format!("rawler: {e}")))?;
    let RawImageData::Float(data) = &raw.data else {
        return Err(Error::Invalid("rawler: scaling left integer data".into()));
    };
    let (fw, fh) = (raw.width, raw.height);
    // the usable area: the recommended crop, else the active area, else the whole sensor
    let (x0, y0, w, h) = match raw.crop_area.or(raw.active_area) {
        Some(r) if r.p.x + r.d.w <= fw && r.p.y + r.d.h <= fh && r.d.w > 0 && r.d.h > 0 => {
            (r.p.x, r.p.y, r.d.w, r.d.h)
        }
        _ => (0, 0, fw, fh),
    };
    if w < 64 || h < 64 {
        return Err(Error::Invalid("image too small (< 64 px)".into()));
    }
    let cfa = cfg.cfa;
    if cfa.width == 0 || cfa.height == 0 {
        return Err(Error::Invalid("rawler: empty CFA pattern".into()));
    }
    // the pattern anchored at the crop's origin (rawler: 0 R, 1 G, 2 B, as lightcraft-raw)
    let mut pattern = Vec::with_capacity(cfa.width * cfa.height);
    for y in 0..cfa.height {
        for x in 0..cfa.width {
            let c = cfa.color_at(y0 + y, x0 + x);
            if c > 2 {
                return Err(Error::Invalid(format!(
                    "rawler: CFA colour {c} (four-colour sensors are not supported)"
                )));
            }
            pattern.push(c as u8);
        }
    }
    let cfa = Cfa {
        width: cfa.width,
        height: cfa.height,
        pattern,
    };
    // as-shot white balance, normalised to a minimum of 1 (as the camera-raw path's multipliers)
    let c = raw.wb_coeffs;
    let wb = if c[..3].iter().all(|v| v.is_finite() && *v > 0.0) {
        let m = c[0].min(c[1]).min(c[2]);
        [c[0] / m, c[1] / m, c[2] / m]
    } else {
        [1.0; 3]
    };
    let mut mosaic = Vec::with_capacity(w * h);
    for y in 0..h {
        let row = &data[(y0 + y) * fw + x0..(y0 + y) * fw + x0 + w];
        for (x, v) in row.iter().enumerate() {
            mosaic.push((v * wb[cfa.color_at(x, y) as usize]).clamp(0.0, 1.0));
        }
    }
    let n = Normalized {
        width: w,
        height: h,
        cpp: 1,
        data: mosaic,
        cfa: Some(cfa),
    };
    let mut image = lightcraft_raw::demosaic(&n, Method::Ahd);
    drop(n);
    {
        use rayon::prelude::*;
        image
            .data
            .par_iter_mut()
            .for_each(|p| *p = p.map(|v| v.clamp(0.0, 1.0)));
    }
    let mut matrices: Vec<(u16, [[f64; 3]; 3])> = raw
        .color_matrix
        .iter()
        .filter(|(_, m)| m.len() >= 9 && m.iter().all(|v| v.is_finite()))
        .map(|(i, m)| {
            let row = |r: usize| [0, 1, 2].map(|c| m[r * 3 + c] as f64);
            (*i as u16, [row(0), row(1), row(2)])
        })
        .collect();
    matrices.sort_by_key(|m| m.0);
    let orientation = raw.orientation.to_u16();
    let camera = [raw.clean_make.trim(), raw.clean_model.trim()]
        .iter()
        .filter(|s| !s.is_empty())
        .cloned()
        .collect::<Vec<_>>()
        .join(" ");
    Ok(Fallback {
        image,
        bits,
        camera: (!camera.is_empty()).then_some(camera),
        wb,
        orientation: if (1..=8).contains(&orientation) {
            orientation
        } else {
            1
        },
        matrices,
    })
}

/// The `Software` tag of [`to_dng`]'s files.
pub const DNG_SOFTWARE: &str = "NegCraft to-dng (rawler)";

/// A raw lightcraft-raw cannot read (Fuji compressed RAF), as a LinearRaw DNG that the camera-raw
/// contract reads the same way through the scanner-DNG path: the demosaiced linear camera RGB of
/// [`decode`], white-balanced as shot (16-bit, lossless JPEG tiles). So that DNG readers still render it
/// right, `AsShotNeutral` is 1, 1, 1 and each colour matrix is rawler's with the white balance
/// applied (XYZ to the balanced camera RGB); no matrix when rawler has none. Orientation, make,
/// model, exposure, f-number and ISO travel with it (Exif in the XMP packet).
///
/// The bridge for programs that must not link LGPL code (the LightCraft fork, O9): they run
/// `negcraft to-dng` as a separate executable and read the DNG.
pub fn to_dng(bytes: &[u8]) -> Result<Vec<u8>> {
    let f = decode(bytes)?;
    let src = rawler::rawsource::RawSource::new_from_slice(bytes);
    let params = rawler::decoders::RawDecodeParams::default();
    let exif = rawler::get_decoder(&src)
        .and_then(|d| d.raw_metadata(&src, &params))
        .map(|m| m.exif)
        .ok();
    let rat = |r: Option<rawler::formats::tiff::Rational>| {
        r.filter(|r| r.d != 0).map(|r| r.n as f64 / r.d as f64)
    };
    let (make, model) = match f.camera.as_deref().and_then(|c| c.split_once(' ')) {
        Some((a, b)) => (Some(a.to_string()), Some(b.to_string())),
        None => (f.camera.clone(), None),
    };
    let orientation = lightcraft_raw::Orientation::from_exif(f.orientation);
    let metadata = lightcraft_raw::Metadata {
        make,
        model,
        software: Some(DNG_SOFTWARE.into()),
        exposure_time: exif.as_ref().and_then(|e| rat(e.exposure_time)),
        f_number: exif.as_ref().and_then(|e| rat(e.fnumber)),
        iso: exif
            .as_ref()
            .and_then(|e| e.iso_speed.or(e.iso_speed_ratings.map(u32::from))),
        orientation: Some(orientation),
        ..Default::default()
    };
    // the matrices for the balanced data: diag(wb) x (XYZ to camera)
    let wb = f.wb.map(|v| v as f64);
    let mut color = lightcraft_raw::ColorData {
        as_shot_neutral: Some([1.0; 3]),
        ..Default::default()
    };
    for (k, (illuminant, m)) in f.matrices.iter().take(2).enumerate() {
        color.illuminant[k] = *illuminant;
        color.color_matrix[k] = Some(lightcraft_raw::Mat3(
            [0, 1, 2].map(|r| m[r].map(|v| v * wb[r])),
        ));
    }
    let (w, h) = (f.image.width, f.image.height);
    let all = lightcraft_raw::Rect {
        x: 0,
        y: 0,
        width: w,
        height: h,
    };
    let raw = lightcraft_raw::RawImage {
        format: lightcraft_raw::RawFormat::Dng,
        width: w,
        height: h,
        cpp: 3,
        // 16-bit (white 65535: four times finer than a 14-bit sensor's steps)
        data: lightcraft_raw::RawData::U16(
            f.image
                .data
                .iter()
                .flatten()
                .map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16)
                .collect(),
        ),
        cfa: None,
        bits: 16,
        black: lightcraft_raw::BlackLevel::default(),
        white: vec![65535.0; 3],
        active_area: all,
        crop: all,
        orientation,
        color,
        wb_multipliers: None,
        linearized: false,
        opcodes: Default::default(),
        metadata,
    };
    let opts = lightcraft_raw::DngWriteOptions {
        compression: lightcraft_raw::DngCompression::Lj92 { tile: 256 },
        ..Default::default()
    };
    let mut dng = lightcraft_raw::write_dng(&raw, &opts)?;
    // lightcraft-raw's writer names itself in `Software` ("LightCraft", NUL-terminated); this file
    // is ours: the same-length NegCraft name, padded with NULs (valid TIFF ASCII)
    let theirs = b"LightCraft\0";
    let at: Vec<usize> = dng
        .windows(theirs.len())
        .enumerate()
        .filter(|(_, w)| w == theirs)
        .map(|(i, _)| i)
        .collect();
    if let [i] = at[..] {
        dng[i..i + theirs.len()].copy_from_slice(b"NegCraft\0\0\0");
    }
    Ok(dng)
}
