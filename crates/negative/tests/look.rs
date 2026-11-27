//! Look-match test: the default (playhouse) positive vs the author's reference renders of seven frames (private data, not in the repo).
//! Targets come from the author's fitting scripts (not published): they register our render onto each
//! reference JPEG and write golden/look/. Here: render with ConvertOptions::default(), luma, 2× box downscale, rotate,
//! warp with the stored similarity transform (bilinear), then masked MAE and SSIM (Gaussian σ = 1.5,
//! as skimage). Skips (passes with a note) when golden/look or the NEFs are missing.
//! The transform was fitted to a render of the holder's whole frame (`crop_px` in the target); a
//! render trimmed to the frame's edges (D74) is placed at its offset in that frame, so the
//! comparison covers the trimmed photo only and measures look, not framing. With
//! `NEGCRAFT_LOOK_BEFORE` set, the untrimmed render (the target's crop given as the frame) is also
//! measured on the same region.

use negative::npy::{self, NpyData};
use negative::{ConvertOptions, luma};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// Minimum per-frame SSIM, maximum MAE (8-bit levels) and minimum mean SSIM vs May.
/// `playhouse` preset (phase-1 fit, border buffer 0), measured 2026-10-08: SSIM 0.931–0.965,
/// MAE 2.8–13.7 (old negconvert default: SSIM 0.885–0.915, MAE 23–43).
const PLAYHOUSE: (f64, f64, f64) = (0.92, 16.0, 0.945);
/// Default (Lab-Standard refit for the 5 % border buffer, D21): fit SSIM 0.931–0.961, MAE 2.1–17.6.
const DEFAULT: (f64, f64, f64) = (0.92, 20.0, 0.945);

struct Plane {
    w: usize,
    h: usize,
    v: Vec<f64>,
}

fn rot90(p: &Plane, k: usize) -> Plane {
    let (w, h) = (p.w, p.h);
    let at = |x: usize, y: usize| p.v[y * w + x];
    match k % 4 {
        1 => Plane {
            w: h,
            h: w,
            v: (0..w)
                .flat_map(|y| (0..h).map(move |x| (x, y)))
                .map(|(x, y)| at(w - 1 - y, x))
                .collect(),
        },
        2 => Plane {
            w,
            h,
            v: (0..h)
                .flat_map(|y| (0..w).map(move |x| (x, y)))
                .map(|(x, y)| at(w - 1 - x, h - 1 - y))
                .collect(),
        },
        3 => Plane {
            w: h,
            h: w,
            v: (0..w)
                .flat_map(|y| (0..h).map(move |x| (x, y)))
                .map(|(x, y)| at(y, h - 1 - x))
                .collect(),
        },
        _ => Plane {
            w,
            h,
            v: p.v.clone(),
        },
    }
}

/// `cv2.warpAffine(src, M, (gw, gh))` with bilinear sampling; NaN outside.
fn warp(src: &Plane, m: [[f64; 3]; 2], gw: usize, gh: usize) -> Vec<f64> {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let inv = [
        [m[1][1] / det, -m[0][1] / det],
        [-m[1][0] / det, m[0][0] / det],
    ];
    let mut out = vec![f64::NAN; gw * gh];
    for y in 0..gh {
        for x in 0..gw {
            let (dx, dy) = (x as f64 - m[0][2], y as f64 - m[1][2]);
            let sx = inv[0][0] * dx + inv[0][1] * dy;
            let sy = inv[1][0] * dx + inv[1][1] * dy;
            if sx < 0.0 || sy < 0.0 || sx > (src.w - 1) as f64 || sy > (src.h - 1) as f64 {
                continue;
            }
            let (x0, y0) = (sx.floor() as usize, sy.floor() as usize);
            let (x1, y1) = ((x0 + 1).min(src.w - 1), (y0 + 1).min(src.h - 1));
            let (fx, fy) = (sx - x0 as f64, sy - y0 as f64);
            let g = |xx: usize, yy: usize| src.v[yy * src.w + xx];
            out[y * gw + x] = (g(x0, y0) * (1.0 - fx) + g(x1, y0) * fx) * (1.0 - fy)
                + (g(x0, y1) * (1.0 - fx) + g(x1, y1) * fx) * fy;
        }
    }
    out
}

/// Separable Gaussian (σ = 1.5, radius 5, reflect borders) as skimage's SSIM filter.
fn gauss(v: &[f64], w: usize, h: usize) -> Vec<f64> {
    let k: Vec<f64> = (-5i32..=5)
        .map(|i| (-(i * i) as f64 / (2.0 * 1.5 * 1.5)).exp())
        .collect();
    let s: f64 = k.iter().sum();
    let k: Vec<f64> = k.iter().map(|x| x / s).collect();
    let refl = |i: isize, n: usize| -> usize {
        let n = n as isize;
        let i = if i < 0 {
            -i - 1
        } else if i >= n {
            2 * n - i - 1
        } else {
            i
        };
        i.clamp(0, n - 1) as usize
    };
    let mut t = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            t[y * w + x] = (0..11)
                .map(|j| k[j] * v[y * w + refl(x as isize + j as isize - 5, w)])
                .sum();
        }
    }
    let mut o = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            o[y * w + x] = (0..11)
                .map(|j| k[j] * t[refl(y as isize + j as isize - 5, h) * w + x])
                .sum();
        }
    }
    o
}

fn ssim_mae(a: &[f64], b: &[f64], mask: &[bool], w: usize, h: usize) -> (f64, f64) {
    let (c1, c2) = ((0.01f64 * 255.0).powi(2), (0.03f64 * 255.0).powi(2));
    let ma = gauss(a, w, h);
    let mb = gauss(b, w, h);
    let aa = gauss(&a.iter().map(|x| x * x).collect::<Vec<_>>(), w, h);
    let bb = gauss(&b.iter().map(|x| x * x).collect::<Vec<_>>(), w, h);
    let ab = gauss(
        &a.iter().zip(b).map(|(x, y)| x * y).collect::<Vec<_>>(),
        w,
        h,
    );
    let (mut s, mut e, mut n) = (0.0, 0.0, 0.0);
    for i in 0..w * h {
        if !mask[i] {
            continue;
        }
        let (va, vb, cov) = (
            aa[i] - ma[i] * ma[i],
            bb[i] - mb[i] * mb[i],
            ab[i] - ma[i] * mb[i],
        );
        s += ((2.0 * ma[i] * mb[i] + c1) * (2.0 * cov + c2))
            / ((ma[i] * ma[i] + mb[i] * mb[i] + c1) * (va + vb + c2));
        e += (a[i] - b[i]).abs();
        n += 1.0;
    }
    (s / n, e / n)
}

#[test]
fn playhouse_preset_matches_may_renders() {
    let o = ConvertOptions::preset("playhouse").unwrap();
    check(&o, PLAYHOUSE, "playhouse");
}

#[test]
fn default_lab_standard_matches_may_renders() {
    check(&ConvertOptions::default(), DEFAULT, "default");
}

fn check(opts: &ConvertOptions, (min_ssim, max_mae, min_mean): (f64, f64, f64), label: &str) {
    let dir = std::env::var_os("NEGCRAFT_GOLDEN")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../golden"))
        .join("look");
    let Ok(rd) = std::fs::read_dir(&dir) else {
        eprintln!("golden/look missing: skipped");
        return;
    };
    let mut metas: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    metas.sort();
    let mut ssims = vec![];
    let mut fails = vec![];
    for mp in metas {
        let meta: Value = serde_json::from_slice(&std::fs::read(&mp).unwrap()).unwrap();
        let nef = PathBuf::from(meta["nef"].as_str().unwrap());
        if !nef.exists() {
            eprintln!("{nef:?} missing: skipped");
            continue;
        }
        let stem = mp.file_stem().unwrap().to_string_lossy().into_owned();
        let may = npy::read(&dir.join(format!("{stem}_may.npy"))).unwrap();
        let NpyData::U8(mayv) = may.data else {
            panic!()
        };
        let NpyData::U8(maskv) = npy::read(&dir.join(format!("{stem}_mask.npy")))
            .unwrap()
            .data
        else {
            panic!()
        };
        let (gh, gw) = (may.shape[0], may.shape[1]);
        let c = negative::convert_file(&nef, opts, None, None).unwrap();
        let registered = meta["crop_px"].as_array().map(|a| {
            let v: Vec<usize> = a.iter().map(|x| x.as_u64().unwrap() as usize).collect();
            (v[0], v[1], v[2], v[3])
        });
        let k = meta["rot90_k"].as_u64().unwrap() as usize;
        let mm = &meta["M"];
        let m = [0, 1].map(|i| [0, 1, 2].map(|j| mm[i][j].as_f64().unwrap()));
        let ours = registered_luma(&c, registered.unwrap_or(c.crop_px), k, m, gw, gh);
        let mask = inside(&maskv, &ours, gw, gh);
        let mayf: Vec<f64> = mayv.iter().map(|v| *v as f64).collect();
        let (ssim, mae) = ssim_mae(&mayf, &zeroed(&ours), &mask, gw, gh);
        if std::env::var_os("NEGCRAFT_LOOK_BEFORE").is_some()
            && let Some(r) = registered
        {
            let fwh = &meta["full_wh"];
            let (fw, fh) = (fwh[0].as_f64().unwrap(), fwh[1].as_f64().unwrap());
            let mut f = c.frame.clone();
            f.crop_frac = [
                (r.0 as f64 + 0.5) / fw,
                (r.1 as f64 + 0.5) / fh,
                (r.2 as f64 + 0.5) / fw,
                (r.3 as f64 + 0.5) / fh,
            ];
            f.photo_frac = None;
            let b = negative::convert_file(&nef, opts, None, Some(f)).unwrap();
            assert_eq!(b.crop_px, r, "{stem}: untrimmed render");
            let before = registered_luma(&b, r, k, m, gw, gh);
            let whole = inside(&maskv, &before, gw, gh);
            let (s0, e0) = ssim_mae(&mayf, &zeroed(&before), &whole, gw, gh);
            let (s1, e1) = ssim_mae(&mayf, &zeroed(&before), &mask, gw, gh);
            eprintln!(
                "{stem}: untrimmed SSIM {s0:.3} MAE {e0:.1} on its whole frame, {s1:.3} / {e1:.1} on the trimmed region ({:.1} % of it) ({label})",
                100.0 * mask.iter().filter(|x| **x).count() as f64
                    / whole.iter().filter(|x| **x).count().max(1) as f64
            );
        }
        eprintln!("{stem}: SSIM {ssim:.3} MAE {mae:.1} (May vs Rust {label})");
        ssims.push(ssim);
        if ssim < min_ssim || mae > max_mae {
            fails.push(format!("{stem}: ssim {ssim:.3} mae {mae:.1}"));
        }
    }
    if !ssims.is_empty() {
        let mean = ssims.iter().sum::<f64>() / ssims.len() as f64;
        eprintln!("mean SSIM {mean:.3}");
        if mean < min_mean {
            fails.push(format!("mean ssim {mean:.3}"));
        }
    }
    assert!(fails.is_empty(), "{fails:?}");
}

/// The target's mask where the render reaches the whole SSIM window (radius 5): a window across the
/// render's edge would measure the edge, not the look.
fn inside(mask: &[u8], ours: &[f64], w: usize, h: usize) -> Vec<bool> {
    let r = 5;
    let mut row = vec![true; w * h];
    for y in 0..h {
        for x in 0..w {
            row[y * w + x] =
                (x.saturating_sub(r)..(x + r + 1).min(w)).all(|xx| ours[y * w + xx].is_finite());
        }
    }
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            mask[i] != 0 && (y.saturating_sub(r)..(y + r + 1).min(h)).all(|yy| row[yy * w + x])
        })
        .collect()
}

/// NaN outside the render: 0 for the filter (the mask leaves those pixels out).
fn zeroed(v: &[f64]) -> Vec<f64> {
    v.iter()
        .map(|x| if x.is_nan() { 0.0 } else { *x })
        .collect()
}

/// The render's luma on the May grid: placed at its offset in the `registered` crop (full-resolution
/// pixels; NaN where the render does not reach), 2× box downscale, rotated and warped with the
/// target's transform, as 8-bit levels.
fn registered_luma(
    c: &negative::Converted,
    registered: (usize, usize, usize, usize),
    k: usize,
    m: [[f64; 3]; 2],
    gw: usize,
    gh: usize,
) -> Vec<f64> {
    let p = &c.positive;
    let (x0, y0, x1, y1) = c.crop_px;
    assert_eq!((p.width, p.height), (x1 - x0, y1 - y0), "render resized");
    let (r0, s0, r1, s1) = registered;
    assert!(
        x0 >= r0 && y0 >= s0 && x1 <= r1 && y1 <= s1,
        "crop outside the registered frame"
    );
    let (w, h) = (r1 - r0, s1 - s0);
    let mut l = vec![f64::NAN; w * h];
    for y in 0..p.height {
        for x in 0..p.width {
            l[(y + y0 - s0) * w + x + x0 - r0] = luma(p.data[y * p.width + x]) as f64;
        }
    }
    let (hw, hh) = (w / 2, h / 2);
    let half = Plane {
        w: hw,
        h: hh,
        v: (0..hh)
            .flat_map(|y| (0..hw).map(move |x| (x, y)))
            .map(|(x, y)| {
                0.25 * (l[2 * y * w + 2 * x]
                    + l[2 * y * w + 2 * x + 1]
                    + l[(2 * y + 1) * w + 2 * x]
                    + l[(2 * y + 1) * w + 2 * x + 1])
            })
            .collect(),
    };
    warp(&rot90(&half, k), m, gw, gh)
        .iter()
        .map(|v| {
            if v.is_nan() {
                f64::NAN
            } else {
                (v * 255.0 + 0.5).clamp(0.0, 255.0).floor()
            }
        })
        .collect()
}
