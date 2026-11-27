//! Golden tests against the Python reference (film-scan-pipeline negconvert.py/detect_v3.py, re-baselined
//! to camera space by the author's golden-data script, which is not published). Data: `$NEGCRAFT_GOLDEN` or `<repo>/golden`; the tests skip
//! (pass with a note) when it is missing. Run: `cargo test --release -p negative --test golden -- --nocapture`.

use negative::cv::Gray;
use negative::npy::{self, NpyData};
use negative::raw::Negative;
use negative::{ConvertOptions, Mode, WbMode, detect, frame, invert_frame};
use serde_json::Value;
use std::path::{Path, PathBuf};

fn golden_dir() -> Option<PathBuf> {
    let d = std::env::var_os("NEGCRAFT_GOLDEN")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../golden"));
    if d.join("synthetic").is_dir() {
        Some(d)
    } else {
        None
    }
}

/// (stem dir, frame.json) for every NEF in the golden set whose source file is present.
fn cases() -> Vec<(PathBuf, Value)> {
    let Some(g) = golden_dir() else {
        eprintln!("golden data missing: skipped");
        return vec![];
    };
    let mut v: Vec<(PathBuf, Value)> = std::fs::read_dir(&g)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("frame.json").is_file())
        .map(|p| {
            let j: Value =
                serde_json::from_slice(&std::fs::read(p.join("frame.json")).unwrap()).unwrap();
            (p, j)
        })
        .filter(|(_, j)| Path::new(j["file"].as_str().unwrap()).exists())
        .collect();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}

fn f32s(p: &Path) -> (Vec<usize>, Vec<f32>) {
    let n = npy::read(p).unwrap();
    match n.data {
        NpyData::F32(v) => (n.shape, v),
        _ => panic!("{p:?}: expected f4"),
    }
}

/// Strip scans whose crop is placed by the 135 layout (D69), not detect_v3's: crop parity is replaced
/// by overlap with the Python crop, the rest checked on the Python crop.
const STRIP_LAYOUT: [&str; 2] = ["DSC_0282", "DSC_0288"];

fn bbox(v: &Value) -> Option<(usize, usize, usize, usize)> {
    let a = v.as_array()?;
    Some((
        a[0].as_u64()? as usize,
        a[1].as_u64()? as usize,
        a[2].as_u64()? as usize,
        a[3].as_u64()? as usize,
    ))
}

fn pct(mut v: Vec<f64>, q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q / 100.0).round() as usize]
}

#[test]
fn half_size_linear_and_preview() {
    for (dir, j) in cases() {
        let neg = Negative::open(Path::new(j["file"].as_str().unwrap())).unwrap();
        let (lin, gray) = neg.half_and_preview().unwrap();
        let g = npy::read(&dir.join("gray_half.npy")).unwrap();
        let NpyData::U8(gd) = g.data else { panic!() };
        assert_eq!(g.shape, vec![gray.h, gray.w], "{dir:?} preview shape");
        let diffs: Vec<i32> = gd
            .iter()
            .zip(&gray.data)
            .map(|(a, b)| *a as i32 - *b as i32)
            .collect();
        let exact = diffs.iter().filter(|d| **d == 0).count() as f64 / diffs.len() as f64;
        let max = diffs.iter().map(|d| d.abs()).max().unwrap();
        let (shape, ld) = f32s(&dir.join("lin_half.npy"));
        assert_eq!(shape, vec![lin.height, lin.width, 3]);
        let lmax = ld
            .iter()
            .zip(lin.data.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "{:?}: preview exact {:.5} max|d| {max}; half linear max|d| {:.2e} ({}x{})",
            dir.file_name().unwrap(),
            exact,
            lmax,
            lin.width,
            lin.height
        );
        assert!(exact >= 0.999 && max <= 1, "preview mismatch");
        assert!(lmax <= 1.5 / 65535.0, "half linear mismatch {lmax}");
    }
}

fn u8s(p: &Path) -> Gray {
    let n = npy::read(p).unwrap();
    let NpyData::U8(data) = n.data else {
        panic!("{p:?}: expected u1")
    };
    Gray {
        w: n.shape[1],
        h: n.shape[0],
        data,
    }
}

fn mismatches(a: &Gray, b: &Gray) -> (usize, i32) {
    let n = a.data.iter().zip(&b.data).filter(|(x, y)| x != y).count();
    let m = a
        .data
        .iter()
        .zip(&b.data)
        .map(|(x, y)| (*x as i32 - *y as i32).abs())
        .max()
        .unwrap_or(0);
    (n, m)
}

#[test]
fn opencv_primitives_match_on_python_preview() {
    for (dir, j) in cases() {
        let gray = u8s(&dir.join("gray_half.npy"));
        let blur = negative::cv::gaussian_blur(&gray, 15);
        let (nb, mb) = mismatches(&blur, &u8s(&dir.join("blur_half.npy")));
        let t = negative::cv::otsu_threshold(&blur);
        let mask = negative::cv::threshold_binary(&blur, t);
        let closed = negative::cv::close_rect(&mask, 31);
        let (nc, _) = mismatches(&closed, &u8s(&dir.join("closed_half.npy")));
        let opened = negative::cv::open_rect(&closed, 31);
        let (no, _) = mismatches(&opened, &u8s(&dir.join("opened_half.npy")));
        // morphology checked on Python's own blur too, to separate blur from morphology errors
        let pb = u8s(&dir.join("blur_half.npy"));
        let pmask = negative::cv::threshold_binary(&pb, negative::cv::otsu_threshold(&pb));
        let (npc, _) = mismatches(
            &negative::cv::close_rect(&pmask, 31),
            &u8s(&dir.join("closed_half.npy")),
        );
        eprintln!(
            "{:?}: blur mismatches {nb} (max {mb}); otsu {t} vs {}; closed {nc} (from python blur: {npc}); opened {no}",
            dir.file_name().unwrap(),
            j["debug"]["otsu"]
        );
        assert_eq!((nb, nc, no), (0, 0, 0));
        assert_eq!(t as f64, j["debug"]["otsu"].as_f64().unwrap());
    }
}

#[test]
fn detection_on_python_preview_is_exact() {
    for (dir, j) in cases() {
        let g = npy::read(&dir.join("gray_half.npy")).unwrap();
        let NpyData::U8(data) = g.data else { panic!() };
        let gray = Gray {
            w: g.shape[1],
            h: g.shape[0],
            data,
        };
        let dbg = &j["debug"];
        let (hb, conf) = detect::find_holder_bbox(&gray);
        assert_eq!(hb, bbox(&dbg["holder_bbox"]), "{dir:?} holder bbox");
        assert!(
            (conf - dbg["holder_conf"].as_f64().unwrap()).abs() < 1e-9,
            "{dir:?} conf {conf} vs {}",
            dbg["holder_conf"]
        );
        assert_eq!(
            negative::stats::median_u8(&gray.data).unwrap(),
            dbg["gray_median"].as_f64().unwrap()
        );
        if let Some(nb) = bbox(&dbg["negative_bbox"]) {
            assert_eq!(
                detect::subtract_sprocket_region(&gray, hb.unwrap()),
                nb,
                "{dir:?} negative bbox"
            );
        }
        if let Some(fb) = bbox(&dbg["full_bleed_bbox"]) {
            let (b, o) = detect::detect_full_bleed_photo(&gray);
            assert_eq!(b, fb, "{dir:?} full-bleed bbox");
            assert_eq!(serde_json::to_value(o).unwrap(), dbg["strip_orient"]);
        }
        eprintln!(
            "{:?}: detection identical (holder {:?})",
            dir.file_name().unwrap(),
            hb
        );
    }
}

#[test]
fn frame_analysis_end_to_end() {
    for (dir, j) in cases() {
        let path = Path::new(j["file"].as_str().unwrap());
        let neg = Negative::open(path).unwrap();
        let (lin, gray) = neg.half_and_preview().unwrap();
        let f = frame::analyze(j["file"].as_str().unwrap(), &gray, &lin).unwrap();
        let cf: Vec<f64> = j["crop_frac"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let dpx = (0..4)
            .map(|i| {
                (f.crop_frac[i] - cf[i]).abs()
                    * if i % 2 == 0 { lin.width } else { lin.height } as f64
            })
            .fold(0f64, f64::max);
        assert_eq!(f.is_full_bleed, j["is_full_bleed"].as_bool().unwrap());
        assert_eq!(
            serde_json::to_value(f.strip_orient).unwrap(),
            j["strip_orient"]
        );
        let base_ref: Vec<f64> = j["film_base_rgb"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let base = f.film_base_rgb.unwrap();
        let brel = (0..3)
            .map(|c| (base[c] / base_ref[c] - 1.0).abs())
            .fold(0f64, f64::max);
        eprintln!(
            "{:?}: crop max {:.2} half-px, base rel {:.2e}, conf {:.4} vs {:.4}",
            dir.file_name().unwrap(),
            dpx,
            brel,
            f.confidence,
            j["confidence"].as_f64().unwrap()
        );
        assert!(dpx <= 1.0 + 1e-9, "crop differs by {dpx} px");
        assert!(brel <= 0.005, "film base differs by {brel}");
        assert!((f.confidence - j["confidence"].as_f64().unwrap()).abs() < 1e-9);
    }
}

#[test]
fn invert_matches_python_on_synthetic_negative() {
    let Some(g) = golden_dir() else {
        eprintln!("golden data missing: skipped");
        return;
    };
    let syn = g.join("synthetic");
    let (shape, nd) = f32s(&syn.join("neg.npy"));
    let neg = negative::Rgb32f {
        width: shape[1],
        height: shape[0],
        data: nd.as_chunks::<3>().0.to_vec(),
    };
    let cases: Value =
        serde_json::from_slice(&std::fs::read(syn.join("cases.json")).unwrap()).unwrap();
    for (name, c) in cases.as_object().unwrap() {
        let o = &c["opts"];
        let opts = ConvertOptions {
            mode: match o["mode"].as_str().unwrap() {
                "bw" => Mode::Bw,
                "color" => Mode::Color,
                _ => Mode::AutoMedian,
            },
            wb: if o["wb"] == "base" {
                WbMode::Base
            } else {
                WbMode::Neutral
            },
            clip_lo: o["clip_lo"].as_f64().unwrap(),
            clip_hi: o["clip_hi"].as_f64().unwrap(),
            contrast: o["contrast"].as_f64().unwrap(),
            s_curve: o["s_curve"].as_f64().unwrap(),
            saturation: o["saturation"].as_f64().unwrap(),
            brightness_target: o["brightness_target"].as_f64().unwrap(),
            black_target: o["black_target"].as_f64().unwrap(),
            white_target: o["white_target"].as_f64().unwrap(),
            ..ConvertOptions::negconvert_v4()
        };
        let base = c["base"]
            .as_array()
            .map(|a| [0, 1, 2].map(|i| a[i].as_f64().unwrap()));
        let (pos, info) = invert_frame(&neg, base, &opts);
        let (_, pd) = f32s(&syn.join(format!("pos_{name}.npy")));
        let max = pd
            .iter()
            .zip(pos.data.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let ri = &c["info"];
        eprintln!(
            "synthetic {name}: max|d| {max:.2e}; bw {} vs {}; gamma {:.4} vs {}; lo {:?} vs {}",
            info.is_bw,
            ri["is_bw"],
            info.auto_gamma,
            ri["auto_gamma"],
            info.density_lo,
            ri["density_lo"]
        );
        assert_eq!(info.is_bw, ri["is_bw"].as_bool().unwrap(), "{name}");
        assert_eq!(info.base_source, ri["base_source"].as_str().unwrap());
        assert!(
            (info.auto_gamma - ri["auto_gamma"].as_f64().unwrap()).abs() <= 6e-5,
            "{name} gamma"
        );
        for k in 0..3 {
            assert!(
                (info.density_lo[k] - ri["density_lo"][k].as_f64().unwrap()).abs() <= 6e-5,
                "{name} lo"
            );
            assert!(
                (info.density_hi[k] - ri["density_hi"][k].as_f64().unwrap()).abs() <= 6e-5,
                "{name} hi"
            );
        }
        assert!(max <= 2e-4, "{name}: positive differs by {max}");
    }
}

/// End-to-end tolerances, set from measurement (2026-10-08). Everything before the full-resolution
/// demosaic is exact; the remaining difference is LightCraft's clean-room AHD vs LibRaw's AHD. It shows in
/// the darkest scan pixels (positive highlights), where log density and auto-gamma amplify grain-level
/// demosaic differences: measured mean 0.09–0.22, p99 2.0–5.0 8-bit levels, ≤ 0.005 % of pixels > 20.
const TOL_DENSITY: f64 = 0.002;
const TOL_MEAN_8BIT: f64 = 0.3;
const TOL_P99_8BIT: f64 = 6.0;
const TOL_FRAC_OVER_20: f64 = 1e-4;

#[test]
fn positive_end_to_end() {
    let mut failures = vec![];
    for (dir, j) in cases() {
        let path = Path::new(j["file"].as_str().unwrap());
        let o = ConvertOptions::negconvert_v4();
        let mut c = negative::convert_file(path, &o, None, None).unwrap();
        let crop_ref = bbox(&j["crop_px_full"]).unwrap();
        let stem = dir.file_name().unwrap().to_string_lossy().to_string();
        if STRIP_LAYOUT.contains(&stem.as_str()) {
            // D69: on these strip scans the photo is placed by the 135 layout (hole rows, frame
            // gaps), not taken from detect_v3, whose crop holds rebate or an inter-frame strip; the
            // two must still largely agree. The rest of the pipeline is held to parity on the
            // Python crop, given as the frame.
            let area = |(a, b, c, d): (usize, usize, usize, usize)| ((c - a) * (d - b)) as f64;
            let (x0, y0, x1, y1) = c.crop_px;
            let (r0, s0, r1, s1) = crop_ref;
            let inter = (x1.min(r1).saturating_sub(x0.max(r0))
                * y1.min(s1).saturating_sub(y0.max(s0))) as f64;
            let iou = inter / (area(c.crop_px) + area(crop_ref) - inter);
            assert!(
                iou >= 0.85,
                "{stem}: crop {:?} vs the Python crop {crop_ref:?}: IoU {iou:.3}",
                c.crop_px
            );
            let (fw, fh) = (
                j["full_wh"][0].as_f64().unwrap(),
                j["full_wh"][1].as_f64().unwrap(),
            );
            let mut f = c.frame.clone();
            f.crop_frac = [
                (r0 as f64 + 0.5) / fw,
                (s0 as f64 + 0.5) / fh,
                (r1 as f64 + 0.5) / fw,
                (s1 as f64 + 0.5) / fh,
            ];
            f.photo_frac = None;
            c = negative::convert_file(path, &o, None, Some(f)).unwrap();
        }
        let g = npy::read(&dir.join("positive_u16.npy")).unwrap();
        let NpyData::U16(gd) = g.data else { panic!() };
        let ri: Value =
            serde_json::from_slice(&std::fs::read(dir.join("info.json")).unwrap()).unwrap();
        let ours: Vec<u16> = c
            .positive
            .data
            .iter()
            .flat_map(|p| p.map(negative::output::to_u16))
            .collect();
        let diffs: Vec<f64> = gd
            .iter()
            .zip(&ours)
            .map(|(a, b)| (*a as f64 - *b as f64).abs() / 65535.0 * 255.0)
            .collect();
        let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
        let p99 = pct(diffs.clone(), 99.0);
        let max = diffs.iter().cloned().fold(0f64, f64::max);
        let over20 = diffs.iter().filter(|d| **d > 20.0).count() as f64 / diffs.len() as f64;
        eprintln!(
            "{:?}: crop {:?} vs {:?}; |d| in 8-bit levels mean {mean:.3} p99 {p99:.3} max {max:.2} >20: {:.4}%; gamma {:.4} vs {}; lo {:.4} vs {}; hi {:.4} vs {}",
            dir.file_name().unwrap(),
            c.crop_px,
            crop_ref,
            over20 * 100.0,
            c.info.auto_gamma,
            ri["auto_gamma"],
            c.info.density_lo[0],
            ri["density_lo"][0],
            c.info.density_hi[0],
            ri["density_hi"][0]
        );
        let mut bad = vec![];
        if c.crop_px != crop_ref {
            bad.push("crop");
        }
        if g.shape != vec![c.positive.height, c.positive.width, 3] {
            bad.push("shape");
        }
        if c.info.is_bw != ri["is_bw"].as_bool().unwrap() {
            bad.push("is_bw");
        }
        if (c.info.auto_gamma - ri["auto_gamma"].as_f64().unwrap()).abs() > TOL_DENSITY {
            bad.push("gamma");
        }
        for k in 0..3 {
            if (c.info.density_lo[k] - ri["density_lo"][k].as_f64().unwrap()).abs() > TOL_DENSITY
                || (c.info.density_hi[k] - ri["density_hi"][k].as_f64().unwrap()).abs()
                    > TOL_DENSITY
            {
                bad.push("density bounds");
            }
        }
        if mean > TOL_MEAN_8BIT || p99 > TOL_P99_8BIT || over20 > TOL_FRAC_OVER_20 {
            bad.push("pixels");
        }
        if !bad.is_empty() {
            failures.push(format!("{:?}: {bad:?}", dir.file_name().unwrap()));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}
