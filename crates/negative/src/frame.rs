//! `negconvert.analyze_frame`: frame bbox (on the 8-bit preview) and film-base sample (on the half-size
//! linear image), plus `_sample_brightest`.

use crate::cv::Gray;
use crate::detect::{self, BBox, StripOrient};
use crate::stats::{median_mut, median_u8, percentile_mut};
use crate::{Error, Result, SAT_LINEAR, luma};
use lightcraft_raster::Rgb32f;
use serde::{Deserialize, Serialize};

/// Frame geometry and film base for one scan (`negconvert.FrameInfo`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameInfo {
    pub file: String,
    /// left, top, right, bottom as fractions of the image.
    pub crop_frac: [f64; 4],
    pub confidence: f64,
    pub is_full_bleed: bool,
    pub strip_orient: Option<StripOrient>,
    /// Film base colour (linear camera RGB), when a rebate could be sampled.
    pub film_base_rgb: Option<[f64; 3]>,
    /// The photo inside `crop_frac` when they differ (`crop: sprockets`, D57): what the analysis
    /// reads. `None`: the crop is the photo.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub photo_frac: Option<[f64; 4]>,
    /// The area the analysis reads when it is larger than the crop (D74): a holder frame trimmed to
    /// the frame's edges is analysed whole, the `playhouse` look being anchored on it (D47).
    /// `None`: the analysis reads the photo.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analysed_frac: Option<[f64; 4]>,
    /// Intermediate boxes (half-size pixels), for debugging and tests.
    #[serde(default)]
    pub debug: FrameDebug,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameDebug {
    pub gray_median: f64,
    pub holder_bbox: Option<BBox>,
    pub holder_conf: f64,
    /// Masked-holder scans: the negative after sprocket-slot trimming.
    pub negative_bbox: Option<BBox>,
    /// Full-bleed strips: the centre photo.
    pub full_bleed_bbox: Option<BBox>,
}

/// `_sample_brightest`: per-channel median of the brightest `top_frac` (by luma) of the pixels with no
/// channel at or above [`SAT_LINEAR`].
pub fn sample_brightest(pixels: &[[f32; 3]], top_frac: f64, min_px: usize) -> Option<[f64; 3]> {
    if pixels.len() < min_px {
        return None;
    }
    let ok: Vec<[f32; 3]> = pixels
        .iter()
        .copied()
        .filter(|p| p.iter().all(|&v| v < SAT_LINEAR))
        .collect();
    if ok.len() < min_px {
        return None;
    }
    let lum: Vec<f32> = ok.iter().map(|&p| luma(p)).collect();
    let thresh = percentile_mut(&mut lum.clone(), 100.0 * (1.0 - top_frac))?;
    let cluster: Vec<[f32; 3]> = ok
        .iter()
        .zip(&lum)
        .filter(|(_, l)| **l as f64 >= thresh)
        .map(|(p, _)| *p)
        .collect();
    if cluster.len() < min_px / 2 {
        return None;
    }
    let mut med = [0f64; 3];
    for (c, m) in med.iter_mut().enumerate() {
        let mut ch: Vec<f32> = cluster.iter().map(|p| p[c]).collect();
        *m = median_mut(&mut ch)?;
    }
    Some(med)
}

/// Pixels of `img[y0..y1, x0..x1]` (clamped, Python-slice style: empty when reversed).
fn region(img: &Rgb32f, x0: usize, y0: usize, x1: usize, y1: usize, out: &mut Vec<[f32; 3]>) {
    let (x1, y1) = (x1.min(img.width), y1.min(img.height));
    for y in y0..y1 {
        if x0 < x1 {
            out.extend_from_slice(&img.data[y * img.width + x0..y * img.width + x1]);
        }
    }
}

/// Python `int(v)` for non-negative products, as `usize`.
fn trunc(v: f64) -> usize {
    v.max(0.0) as usize
}

/// `analyze_frame` on the half-size preview and linear image (same size).
pub fn analyze(file: &str, gray: &Gray, lin_half: &Rgb32f) -> Result<FrameInfo> {
    if gray.w != lin_half.width || gray.h != lin_half.height {
        return Err(Error::Invalid(format!(
            "preview {}×{} vs linear {}×{}",
            gray.w, gray.h, lin_half.width, lin_half.height
        )));
    }
    let (w, h) = (lin_half.width, lin_half.height);
    let gray_median = median_u8(&gray.data).unwrap_or(0.0);
    let is_full_bleed = gray_median > 20.0;
    let (holder, mut confidence) = detect::find_holder_bbox(gray);
    let mut debug = FrameDebug {
        gray_median,
        holder_bbox: holder,
        holder_conf: confidence,
        ..Default::default()
    };
    let Some(holder) = holder else {
        return Ok(FrameInfo {
            file: file.into(),
            crop_frac: [0.0, 0.0, 1.0, 1.0],
            confidence: 0.0,
            is_full_bleed,
            strip_orient: None,
            film_base_rgb: None,
            photo_frac: None,
            analysed_frac: None,
            debug,
        });
    };
    let mut strip_orient = None;
    let crop: (i64, i64, i64, i64);
    let base;
    if is_full_bleed {
        let (nb, orient) = detect::detect_full_bleed_photo(gray);
        debug.full_bleed_bbox = Some(nb);
        strip_orient = Some(orient);
        let (nx0, ny0, nx1, ny1) = (nb.0 as i64, nb.1 as i64, nb.2 as i64, nb.3 as i64);
        let inset_x = 4.max(((nx1 - nx0) as f64 * 0.015) as i64);
        let inset_y = 4.max(((ny1 - ny0) as f64 * 0.015) as i64);
        crop = (nx0 + inset_x, ny0 + inset_y, nx1 - inset_x, ny1 - inset_y);
        let (px0, py0, px1, py1) = nb;
        let mut flat = Vec::new();
        match orient {
            StripOrient::Horizontal => {
                if py0 > 20 {
                    region(lin_half, px0, 0, px1, py0, &mut flat);
                }
                if py1 + 20 < h {
                    region(lin_half, px0, py1, px1, h, &mut flat);
                }
            }
            StripOrient::Vertical => {
                if px0 > 20 {
                    region(lin_half, 0, py0, px0, py1, &mut flat);
                }
                if px1 + 20 < w {
                    region(lin_half, px1, py0, w, py1, &mut flat);
                }
            }
        }
        base = if flat.is_empty() {
            None
        } else {
            sample_brightest(&flat, 0.08, 100)
        };
        confidence = confidence.max(0.55);
    } else {
        let nb = detect::subtract_sprocket_region(gray, holder);
        debug.negative_bbox = Some(nb);
        let (nx0, ny0, nx1, ny1) = (nb.0 as i64, nb.1 as i64, nb.2 as i64, nb.3 as i64);
        let (nw, nh) = (nx1 - nx0, ny1 - ny0);
        let cx0 = 0.max(nx0 + (nw as f64 * 0.015) as i64);
        let cy0 = 0.max(ny0 + (nh as f64 * 0.015) as i64);
        let cx1 = (w as i64).min(nx1 - (nw as f64 * 0.015) as i64);
        let cy1 = (h as i64).min(ny1 - (nh as f64 * 0.015) as i64);
        crop = (cx0, cy0, cx1, cy1);
        let ix = 8.max((nw as f64 * 0.05) as i64) as usize;
        let iy = 8.max((nh as f64 * 0.05) as i64) as usize;
        let (x0, y0, x1, y1) = (nb.0, nb.1, nb.2.min(w), nb.3.min(h));
        let mut b = None;
        if x1.saturating_sub(x0) >= 60 && y1.saturating_sub(y0) >= 60 {
            let mut flat = Vec::new();
            region(lin_half, x0, y0, x1, y0 + iy, &mut flat);
            region(lin_half, x0, y1.saturating_sub(iy), x1, y1, &mut flat);
            region(
                lin_half,
                x0,
                y0 + iy,
                x0 + ix,
                y1.saturating_sub(iy),
                &mut flat,
            );
            region(
                lin_half,
                x1.saturating_sub(ix),
                y0 + iy,
                x1,
                y1.saturating_sub(iy),
                &mut flat,
            );
            b = sample_brightest(&flat, 0.30, 100);
        }
        base = b;
    }
    let (cx0, cy0, cx1, cy1) = crop;
    if cx1 <= cx0 || cy1 <= cy0 || cx0 < 0 || cy0 < 0 || cx1 > w as i64 || cy1 > h as i64 {
        return Err(Error::Invalid(format!(
            "detected crop {crop:?} is invalid for a {w}×{h} preview"
        )));
    }
    let (wf, hf) = (w as f64, h as f64);
    Ok(FrameInfo {
        file: file.into(),
        crop_frac: [
            cx0 as f64 / wf,
            cy0 as f64 / hf,
            cx1 as f64 / wf,
            cy1 as f64 / hf,
        ],
        confidence,
        is_full_bleed,
        strip_orient,
        film_base_rgb: base,
        photo_frac: None,
        analysed_frac: None,
        debug,
    })
}

impl FrameInfo {
    /// Crop in pixels of a `w × h` image (`int(frac * size)` as in `process_nef`).
    pub fn crop_px(&self, w: usize, h: usize) -> (usize, usize, usize, usize) {
        let [l, t, r, b] = self.crop_frac;
        let x0 = trunc(l * w as f64).min(w);
        let y0 = trunc(t * h as f64).min(h);
        (
            x0,
            y0,
            trunc(r * w as f64).clamp(x0, w),
            trunc(b * h as f64).clamp(y0, h),
        )
    }
}
