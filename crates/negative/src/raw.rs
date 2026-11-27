//! Decoding with `lightcraft-raw`, reproducing what film-scan-pipeline gets from rawpy (camera space):
//!
//! - [`Negative::linear_full`] ≈ `postprocess(gamma=(1,1), no_auto_bright, output_bps=16, use_camera_wb,
//!   output_color=raw, adjust_maximum_thr=0)`: AHD demosaic, camera white balance (multipliers with a
//!   minimum of 1), clipped to [0, 1].
//! - [`Negative::linear_half`] ≈ the same with `half_size=True`: one pixel per 2 × 2 CFA block, the two
//!   greens averaged after clipping, dcraw's integer scaling reproduced.
//! - [`preview_gray`] ≈ `cvtColor(postprocess(output_bps=8, half_size, default BT.709 gamma), RGB2GRAY)`,
//!   the 8-bit preview `detect_v3` geometry is tuned on.
//!
//! Trailing pedestal columns (Nikon D3200: 46 flat columns at ~256 DN right of the image, which
//! LightCraft keeps and LibRaw crops) are trimmed by [`visible_width`].

use crate::cv::Gray;
use crate::{Error, Result};
use lightcraft_raster::Rgb32f;
use lightcraft_raw::{Method, RawFormat, RawImage, color};
use std::path::Path;

/// A decoded negative scan.
pub struct Negative {
    pub raw: RawImage,
    /// White-balance multipliers (camera as-shot, minimum 1).
    pub wb: [f32; 3],
    /// Image width after trimming pedestal columns (≤ the active-area width).
    pub width: usize,
    pub height: usize,
}

impl Negative {
    pub fn open(path: &Path) -> Result<Negative> {
        let bytes = std::fs::read(path)?;
        Negative::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Negative> {
        let raw = lightcraft_raw::decode(bytes)?;
        if raw.cpp != 1 || raw.cfa.as_ref().is_none_or(|c| !c.is_bayer()) {
            return Err(Error::Invalid("only Bayer raws are supported".into()));
        }
        // Not reproduced in the half-size path (rawpy/LibRaw semantics unverified): reject instead of
        // letting detection and conversion disagree.
        let o = &raw.opcodes;
        if !(o.list1.is_empty() && o.list2.is_empty() && o.list3.is_empty()) {
            return Err(Error::Invalid(
                "raws with DNG opcode lists are not supported yet".into(),
            ));
        }
        if raw.active_area.x % 2 != 0 || raw.active_area.y % 2 != 0 {
            return Err(Error::Invalid(
                "odd active-area origin is not supported yet (LibRaw realigns it)".into(),
            ));
        }
        if raw.active_area.width < 64 || raw.active_area.height < 64 {
            return Err(Error::Invalid("image too small (< 64 px)".into()));
        }
        let t = color::camera_transform(&raw, color::as_shot_white_xy(&raw));
        let wb = t.wb;
        let a = raw.active_area;
        let width = if matches!(raw.format, RawFormat::Nef | RawFormat::Nrw) {
            visible_width(&raw)
        } else {
            raw.active_area.width
        };
        Ok(Negative {
            wb,
            width,
            height: a.height,
            raw,
        })
    }

    /// Full-resolution linear camera RGB, white-balanced, clipped to [0, 1]. As dcraw does, the mosaic is
    /// white-balanced and clipped *before* the AHD demosaic (closer to rawpy than balancing afterwards).
    pub fn linear_full(&self) -> Result<Rgb32f> {
        let mut n = self.raw.normalized()?;
        let cfa = n
            .cfa
            .clone()
            .ok_or_else(|| Error::Invalid("no CFA".into()))?;
        let (nw, wb) = (n.width, self.wb);
        use rayon::prelude::*;
        n.data.par_chunks_mut(nw).enumerate().for_each(|(y, row)| {
            for (x, v) in row.iter_mut().enumerate() {
                *v = (*v * wb[cfa.color_at(x, y) as usize]).clamp(0.0, 1.0);
            }
        });
        let mut rgb = lightcraft_raw::demosaic(&n, Method::Ahd);
        drop(n);
        lightcraft_raw::opcodes::apply_list3(&self.raw.opcodes.list3, &mut rgb);
        if rgb.width > self.width {
            let h = rgb.height;
            rgb = rgb.into_crop(0, 0, self.width, h);
        }
        rgb.data
            .par_iter_mut()
            .for_each(|p| *p = p.map(|v| v.clamp(0.0, 1.0)));
        Ok(rgb)
    }

    /// Half-size linear camera RGB (rawpy `half_size=True`), plus the dcraw 16-bit values it came from.
    pub fn half_u16(&self) -> Result<(usize, usize, Vec<[u16; 3]>)> {
        let raw = &self.raw;
        let cfa = raw
            .cfa
            .as_ref()
            .ok_or_else(|| Error::Invalid("no CFA".into()))?;
        let a = raw.active_area;
        let (w, h) = (self.width, self.height);
        let (hw, hh) = (w.div_ceil(2), h.div_ceil(2));
        let range = raw.white_at(0) - raw.black.mean();
        if range <= 0.0 {
            return Err(Error::Invalid("white level not above black".into()));
        }
        // dcraw scale_colors: float scale_mul = pre_mul * 65535 / (maximum - black); val = (int)(val * scale_mul)
        let scale: [f32; 3] =
            [0, 1, 2].map(|c| (self.wb[c] as f64 * 65535.0 / range as f64) as f32);
        let mut out = vec![[0u16; 3]; hw * hh];
        use rayon::prelude::*;
        out.par_chunks_mut(hw).enumerate().for_each(|(by, row)| {
            for (bx, px) in row.iter_mut().enumerate() {
                let mut acc = [0u32; 3];
                for dy in 0..2 {
                    for dx in 0..2 {
                        let (x, y) = (bx * 2 + dx, by * 2 + dy);
                        if x >= w || y >= h {
                            continue;
                        }
                        let c = cfa.color_at(a.x + x, a.y + y) as usize;
                        let i = (a.y + y) * raw.width + a.x + x;
                        let v = raw.data.get(i) - raw.black.at(x, y, 0, 1);
                        let s = ((v.max(0.0) * scale[c]) as i64).clamp(0, 65535) as u32;
                        if c == 1 {
                            acc[1] += s;
                        } else {
                            acc[c] = s;
                        }
                    }
                }
                // mix_green: (g1 + g2) >> 1, a missing green (partial block at an odd edge) counting as 0
                *px = [acc[0] as u16, (acc[1] >> 1) as u16, acc[2] as u16];
            }
        });
        Ok((hw, hh, out))
    }

    /// Half-size linear camera RGB in [0, 1].
    pub fn linear_half(&self) -> Result<Rgb32f> {
        let (w, h, v) = self.half_u16()?;
        Ok(Rgb32f {
            width: w,
            height: h,
            data: v.iter().map(|p| p.map(|c| c as f32 / 65535.0)).collect(),
        })
    }

    /// Both half-size products at once: the linear image and the 8-bit detection preview.
    pub fn half_and_preview(&self) -> Result<(Rgb32f, Gray)> {
        let (w, h, v) = self.half_u16()?;
        let lin = Rgb32f {
            width: w,
            height: h,
            data: v.iter().map(|p| p.map(|c| c as f32 / 65535.0)).collect(),
        };
        Ok((lin, preview_gray(w, h, &v)))
    }
}

/// Active-area width without a trailing pedestal band (Nikon NEF only; the caller checks the format).
/// Nikon D3200 files carry 46 flat columns at ~256 DN right of the image that LibRaw crops and
/// LightCraft keeps. A band is trimmed only when all of these hold, so flat or clipped scene edges stay:
/// the last column is a clean pedestal (sd < 1 DN) at least 64 DN above black (a noise-free level real
/// scene content does not reach; flat dark scene edges sit at black) and below 10 % of white; every band
/// column is flat (sd < 2.5 DN) and within 2 DN of it; the band ends (a differing column) within 64
/// columns. Kept even. D3200: pedestal 256 DN, 6080 → 6034.
pub fn visible_width(raw: &RawImage) -> usize {
    let a = raw.active_area;
    let (w, h) = (a.width, a.height);
    if w < 128 || h < 16 {
        return w;
    }
    let step = (h / 512).max(1);
    let stats = |x: usize| {
        let (mut s, mut s2, mut n) = (0f64, 0f64, 0f64);
        for y in (0..h).step_by(step) {
            let v = raw.data.get((a.y + y) * raw.width + a.x + x) as f64;
            s += v;
            s2 += v * v;
            n += 1.0;
        }
        let m = s / n;
        (m, (s2 / n - m * m).max(0.0).sqrt())
    };
    let (last_mean, last_sd) = stats(w - 1);
    let range = (raw.white_at(0) - raw.black.mean()) as f64;
    let above_black = last_mean - raw.black.mean() as f64;
    if last_sd >= 1.0 || above_black < 64.0 || above_black >= 0.1 * range {
        return w;
    }
    let mut vw = w;
    while vw > w - 64 {
        let (m, sd) = stats(vw - 1);
        if sd >= 2.5 || (m - last_mean).abs() > 2.0 {
            // band ended at a differing column: trim it
            return vw & !1;
        }
        vw -= 1;
    }
    // no edge within 64 columns: flat image content, not a pedestal band
    w
}

/// dcraw `gamma_curve(pwr, ts, mode=2, imax=0x10000)` → 8-bit lookup (`curve[v] >> 8`) for 16-bit values,
/// with rawpy's default `gamma=(2.222, 4.5)` and `no_auto_bright` (white = 0x2000 << 3).
pub fn gamma_lut_8bit() -> Vec<u8> {
    let p = 1.0 / 2.222f64;
    let ts = 4.5f64;
    // Continuity of value and slope at the breakpoint b: ts·b = (1+a)·b^p − a and ts = (1+a)·p·b^(p−1)
    // ⇒ 1 + ts·b·(1/p − 1) = ts·b^(1−p)/p. Bisection on b ∈ (0, 1).
    let f = |b: f64| 1.0 + ts * b * (1.0 / p - 1.0) - ts * b.powf(1.0 - p) / p;
    let (mut lo, mut hi) = (1e-9f64, 0.5f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(lo).signum() == f(mid).signum() {
            lo = mid
        } else {
            hi = mid
        }
    }
    let b = 0.5 * (lo + hi);
    let a = ts * b * (1.0 / p - 1.0);
    (0..65536u32)
        .map(|i| {
            let r = i as f64 / 65536.0;
            let y = if r < b {
                r * ts
            } else {
                r.powf(p) * (1.0 + a) - a
            };
            let curve = ((65536.0 * y) as i64).clamp(0, 0xffff) as u32;
            (curve >> 8) as u8
        })
        .collect()
}

/// The 8-bit detection preview: dcraw gamma curve per channel, then OpenCV `RGB2GRAY` fixed point.
pub fn preview_gray(w: usize, h: usize, half: &[[u16; 3]]) -> Gray {
    let lut = gamma_lut_8bit();
    let data = half
        .iter()
        .map(|p| {
            let [r, g, b] = p.map(|c| lut[c as usize] as u32);
            ((r * 4899 + g * 9617 + b * 1868 + (1 << 13)) >> 14) as u8
        })
        .collect();
    Gray { w, h, data }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lightcraft_raw::{BlackLevel, Cfa, RawData, Rect};

    /// A synthetic 12-bit RGGB NEF-like raw: `f(x, y)` gives each sample.
    fn raw(w: usize, h: usize, f: impl Fn(usize, usize) -> u16) -> RawImage {
        let data = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| f(x, y))
            .collect();
        RawImage {
            format: RawFormat::Nef,
            width: w,
            height: h,
            cpp: 1,
            data: RawData::U16(data),
            cfa: Cfa::bayer("RGGB"),
            bits: 12,
            black: BlackLevel::uniform(0.0),
            white: vec![4095.0],
            active_area: Rect::new(0, 0, w, h),
            crop: Rect::new(0, 0, w, h),
            orientation: Default::default(),
            color: Default::default(),
            wb_multipliers: Some([1.0, 1.0, 1.0]),
            linearized: false,
            opcodes: Default::default(),
            metadata: Default::default(),
        }
    }

    /// Deterministic "noise" with an amplitude of about ±`a` DN.
    fn noise(x: usize, y: usize, a: u16) -> u16 {
        ((x * 7919 + y * 104729) % (2 * a as usize + 1)) as u16
    }

    #[test]
    fn pedestal_band_is_trimmed_like_libraw() {
        // D3200-like: noisy image, then 46 flat columns at 256
        let r = raw(
            300,
            64,
            |x, y| if x >= 254 { 256 } else { 40 + noise(x, y, 6) },
        );
        assert_eq!(visible_width(&r), 254);
    }

    #[test]
    fn flat_or_clipped_edges_are_kept() {
        // uniform image: no band edge within 64 columns
        assert_eq!(visible_width(&raw(256, 64, |_, _| 256)), 256);
        // clipped (bright) flat edge: above 10 % of white
        assert_eq!(
            visible_width(&raw(300, 64, |x, y| if x >= 280 {
                4095
            } else {
                40 + noise(x, y, 6)
            })),
            300
        );
        // noisy last column: nothing to trim
        assert_eq!(
            visible_width(&raw(300, 64, |x, y| 40 + noise(x, y, 6))),
            300
        );
    }

    #[test]
    fn half_size_lone_green_is_halved_like_dcraw() {
        // odd width: the last 2×2 block has R and one G only; dcraw mixes (g1 + 0) >> 1
        let r = raw(129, 64, |_, _| 1000);
        let neg = Negative {
            width: 129,
            height: 64,
            wb: [1.0; 3],
            raw: r,
        };
        let (w, _, v) = neg.half_u16().unwrap();
        assert_eq!(w, 65);
        let s = (1000.0f32 * (65535.0f64 / 4095.0) as f32) as u16;
        assert_eq!(v[0], [s, s, s]);
        assert_eq!(v[64], [s, s / 2, 0]);
    }
}
