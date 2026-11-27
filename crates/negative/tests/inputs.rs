//! Phase-2 inputs and controls on generated files (no external data): scanner DNG (LinearRaw and
//! monochrome), TIFF gamma, JPEG, Edit Only, colour balance, the base eyedropper.

use lightcraft_codecs::{EncodeImage, EncodeMeta, Samples, TiffCompression, encode_tiff};
use lightcraft_raw::{BlackLevel, RawData, RawFormat, RawImage, Rect};
use negative::output::{CopyFormat, CopySpace, PositiveCopy, save_positive};
use negative::source::{InputGamma, SourceKind, SourceSetting};
use negative::{ConvertOptions, FilmType, Job, Rgb32f};
use std::path::{Path, PathBuf};

fn dir() -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp/inputs");
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Linear scan of a colour negative: orange rebate around textured, coloured patches.
fn negative_scan(w: usize, h: usize) -> Rgb32f {
    let base = [0.85f32, 0.45, 0.25];
    Rgb32f::from_fn(w, h, |x, y| {
        let (bx, by) = (w / 10, h / 10);
        if x < bx || y < by || x >= w - bx || y >= h - by {
            return base;
        }
        let k = ((x / 13) * 7 + (y / 11) * 3) % 9;
        let d = [
            0.3 + 0.12 * (k % 3) as f32,
            0.4 + 0.1 * ((k / 3) % 3) as f32,
            0.5 + 0.08 * (k % 4) as f32,
        ];
        let n = ((x * 31 + y * 17) % 7) as f32 * 0.002;
        [0, 1, 2].map(|c| base[c] * 10f32.powf(-d[c]) + n)
    })
}

fn linear_dng(img: &Rgb32f, mono: bool) -> Vec<u8> {
    linear_dng_with(img, mono, Default::default())
}

fn linear_dng_with(img: &Rgb32f, mono: bool, color: lightcraft_raw::ColorData) -> Vec<u8> {
    let cpp = if mono { 1 } else { 3 };
    let data: Vec<u16> = img
        .data
        .iter()
        .flat_map(|p| {
            let v: Vec<u16> = if mono {
                vec![(negative::luma(*p) * 65535.0) as u16]
            } else {
                p.iter().map(|v| (v * 65535.0) as u16).collect()
            };
            v
        })
        .collect();
    let raw = RawImage {
        format: RawFormat::Dng,
        width: img.width,
        height: img.height,
        cpp,
        data: RawData::U16(data),
        cfa: None,
        bits: 16,
        black: BlackLevel::default(),
        white: vec![65535.0; cpp],
        active_area: Rect::new(0, 0, img.width, img.height),
        crop: Rect::new(0, 0, img.width, img.height),
        orientation: Default::default(),
        color,
        wb_multipliers: None,
        linearized: false,
        opcodes: Default::default(),
        metadata: Default::default(),
    };
    let o = lightcraft_raw::dngwrite::DngWriteOptions {
        compression: lightcraft_raw::dngwrite::DngCompression::Uncompressed,
        ..Default::default()
    };
    lightcraft_raw::dngwrite::write_dng(&raw, &o).unwrap()
}

#[test]
fn scanner_dng_linear_and_mono() {
    let img = negative_scan(400, 300);
    for mono in [false, true] {
        let p = dir().join(if mono { "mono.dng" } else { "linear.dng" });
        std::fs::write(&p, linear_dng(&img, mono)).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        assert_eq!(
            negative::source::detect(&bytes),
            Some(SourceKind::ScannerDng)
        );
        let l = negative::source::load(&p, SourceSetting::Auto, InputGamma::Auto).unwrap();
        assert_eq!((l.image.width, l.image.height), (400, 300));
        let want = if mono {
            negative::luma(img.data[0])
        } else {
            img.data[0][0]
        };
        assert!(
            (l.image.data[0][0] - want).abs() < 1e-3,
            "{mono}: {:?}",
            l.image.data[0]
        );
        // an explicit source that does not match the file is refused
        assert!(negative::source::load(&p, SourceSetting::Camera, InputGamma::Auto).is_err());
        let c = negative::convert(&p, &ConvertOptions::default(), &Job::default()).unwrap();
        assert_eq!(c.source, SourceKind::ScannerDng);
        assert_eq!(c.detector, "frame");
        assert_eq!(
            c.info.is_bw, mono,
            "mono DNG is B&W, RGB with an orange base is colour"
        );
        // the rebate is found and cropped away (frame starts near 10 % in)
        let x0 = c.crop_px.0 as f64 / 400.0;
        assert!((0.09..0.14).contains(&x0), "crop {:?}", c.crop_px);
    }
}

#[test]
fn tiff_gamma_is_honoured() {
    // stored values = linear^(1/2.2), no ICC: input_gamma 2.2 must give the linear values back
    let (w, h) = (64usize, 32usize);
    let lin: Vec<f32> = (0..w * h * 3)
        .map(|i| ((i % 251) as f32 / 250.0).powf(1.5))
        .collect();
    let enc: Vec<u16> = lin
        .iter()
        .map(|v| (v.powf(1.0 / 2.2) * 65535.0 + 0.5) as u16)
        .collect();
    let e = EncodeImage::new(w as u32, h as u32, 3, Samples::U16(&enc));
    let p = dir().join("g22.tif");
    std::fs::write(
        &p,
        encode_tiff(&e, TiffCompression::None, &EncodeMeta::default()).unwrap(),
    )
    .unwrap();
    let l = negative::source::load(&p, SourceSetting::Auto, InputGamma::G22).unwrap();
    assert_eq!(l.linearised_by, "gamma 2.2");
    for i in [0usize, 100, 777, 2000] {
        let got = l.image.data[i / 3][i % 3];
        assert!((got - lin[i]).abs() < 2e-3, "{i}: {got} vs {}", lin[i]);
    }
    // auto on an untagged 16-bit file is linear (gamma 1.0)
    let a = negative::source::load(&p, SourceSetting::Auto, InputGamma::Auto).unwrap();
    assert_eq!(a.linearised_by, "gamma 1.0");
    assert!((a.image.data[300][0] - enc[900] as f32 / 65535.0).abs() < 1e-4);
}

#[test]
fn jpeg_input_and_edit_only() {
    let img = Rgb32f::from_fn(120, 80, |x, y| [x as f32 / 120.0, y as f32 / 80.0, 0.4]);
    let p = dir().join("pos.jpg");
    let c = PositiveCopy {
        format: CopyFormat::Jpeg,
        quality: 98,
        ..Default::default()
    };
    save_positive(&img, &p, &c, None).unwrap();
    let o = ConvertOptions {
        film_type: FilmType::EditOnly,
        ..Default::default()
    };
    let out = negative::convert(&p, &o, &Job::default()).unwrap();
    assert_eq!(out.source, SourceKind::Jpeg);
    assert_eq!(out.detector, "none");
    // no edits: the display values come back (JPEG q98 noise only)
    let mut worst = 0f32;
    for (a, b) in out.positive.data.iter().zip(&img.data) {
        for k in 0..3 {
            worst = worst.max((a[k] - b[k]).abs());
        }
    }
    assert!(worst < 0.03, "edit-only changed the image by {worst}");
    // an edit does something
    let o2 = ConvertOptions {
        brightness: 40.0,
        ..o
    };
    let br = negative::convert(&p, &o2, &Job::default()).unwrap();
    let m = |c: &negative::Converted| {
        c.positive
            .data
            .iter()
            .map(|p| negative::luma(*p))
            .sum::<f32>()
    };
    assert!(m(&br) > m(&out) * 1.05);
}

#[test]
fn highlight_toning_and_base_eyedropper() {
    let img = negative_scan(300, 200);
    let p = dir().join("neg.tif");
    let c = PositiveCopy {
        format: CopyFormat::Tiff,
        bits: 16,
        ..Default::default()
    };
    // stored as an sRGB-tagged TIFF: decoding through the ICC gives the linear values back
    save_positive(
        &Rgb32f {
            width: img.width,
            height: img.height,
            data: img
                .data
                .iter()
                .map(|p| p.map(lightcraft_color::transfer::linear_to_srgb))
                .collect(),
        },
        &p,
        &c,
        None,
    )
    .unwrap();
    let base = ConvertOptions::default();
    let warm = ConvertOptions {
        highs_blue_yellow: 60.0,
        highs_range: 60.0,
        ..base.clone()
    };
    let a = negative::convert(&p, &base, &Job::default()).unwrap();
    let b = negative::convert(&p, &warm, &Job::default()).unwrap();
    // in the light tones, yellow toning lowers blue relative to red and green
    let lights = |c: &negative::Converted| {
        let v: Vec<f32> = c
            .positive
            .data
            .iter()
            .filter(|p| (0.55..0.85).contains(&negative::luma(**p)))
            .map(|p| (p[0] + p[1]) / 2.0 - p[2])
            .collect();
        assert!(v.len() > 100, "{} light pixels", v.len());
        v.iter().sum::<f32>() / v.len() as f32
    };
    assert!(
        lights(&b) > lights(&a) + 0.02,
        "{} vs {}",
        lights(&b),
        lights(&a)
    );
    // eyedropper on the rebate returns the base; on a clipped spot it falls back (None)
    let s = negative::convert::sample_point(&img, [0.02, 0.5]).unwrap();
    assert!(
        (s[0] - 0.85).abs() < 0.01 && (s[2] - 0.25).abs() < 0.01,
        "{s:?}"
    );
    let blown = Rgb32f::from_fn(50, 50, |_, _| [1.0; 3]);
    assert!(negative::convert::sample_point(&blown, [0.5, 0.5]).is_none());
}

#[test]
fn wide_gamut_positive_keeps_its_colours() {
    // a ProPhoto 16-bit TIFF and an Adobe RGB JPEG (ICC embedded) of the same sRGB picture come
    // back as that picture in Edit Only: the file's primaries are honoured, not read as sRGB
    let img = Rgb32f::from_fn(90, 60, |x, y| {
        [0.9 * x as f32 / 90.0, 0.2 + 0.6 * y as f32 / 60.0, 0.15]
    });
    // (JPEG: chroma noise near a zero channel is steep in sRGB, so the worst pixel is loose)
    for (name, format, space, tol, mean_tol) in [
        ("pp.tif", CopyFormat::Tiff, CopySpace::ProPhoto, 0.01, 0.001),
        (
            "argb.jpg",
            CopyFormat::Jpeg,
            CopySpace::AdobeRgb,
            0.1,
            0.006,
        ),
    ] {
        let p = dir().join(name);
        let c = PositiveCopy {
            format,
            bits: 16,
            quality: 98,
            space,
            ..Default::default()
        };
        save_positive(&img, &p, &c, None).unwrap();
        let o = ConvertOptions {
            film_type: FilmType::EditOnly,
            ..Default::default()
        };
        let out = negative::convert(&p, &o, &Job::default()).unwrap();
        let (mut worst, mut at, mut sum) = (0f32, 0, 0f32);
        for (i, (a, b)) in out.positive.data.iter().zip(&img.data).enumerate() {
            for k in 0..3 {
                let d = (a[k] - b[k]).abs();
                sum += d;
                if d > worst {
                    (worst, at) = (d, i);
                }
            }
        }
        let mean = sum / (3 * img.data.len()) as f32;
        assert!(
            worst < tol && mean < mean_tol,
            "{name}: worst {worst} at {:?} vs {:?}, mean {mean}",
            out.positive.data[at],
            img.data[at]
        );
    }
}

#[test]
fn wb_change_after_analysis_matches_a_fresh_analysis() {
    // analyse under one WB mode, render under another: same pixels as analysing under the second
    use negative::{Renderer, WbMode, analyze};
    let img = negative_scan(240, 160);
    let base = Some([0.85, 0.45, 0.25]);
    for (from, to) in [
        (WbMode::Base, WbMode::Avg),
        (WbMode::Avg, WbMode::Base),
        (WbMode::Neutral, WbMode::Kodak),
    ] {
        let of = ConvertOptions {
            wb: from,
            ..Default::default()
        };
        let ot = ConvertOptions {
            wb: to,
            ..of.clone()
        };
        let reused = Renderer::new(&analyze(&img, base, &of), &ot).render(&img);
        let fresh = Renderer::new(&analyze(&img, base, &ot), &ot).render(&img);
        assert_eq!(reused.data, fresh.data, "{from:?} -> {to:?}");
    }
}

#[test]
fn auto_level_straightens_a_tilted_frame() {
    let img = negative_scan(600, 400);
    let tilted = negative::autocrop::rotate(&img, 1.6);
    let p = dir().join("tilted.tif");
    let c = PositiveCopy {
        format: CopyFormat::Tiff,
        bits: 16,
        ..Default::default()
    };
    save_positive(
        &Rgb32f {
            width: tilted.width,
            height: tilted.height,
            data: tilted
                .data
                .iter()
                .map(|p| p.map(lightcraft_color::transfer::linear_to_srgb))
                .collect(),
        },
        &p,
        &c,
        None,
    )
    .unwrap();
    let off = negative::convert(&p, &ConvertOptions::default(), &Job::default()).unwrap();
    assert_eq!(off.level_deg, 0.0, "auto-level is off by default");
    let o = ConvertOptions {
        auto_level: true,
        ..Default::default()
    };
    let on = negative::convert(&p, &o, &Job::default()).unwrap();
    assert!(
        (on.level_deg - 1.6).abs() < 0.3,
        "measured {}",
        on.level_deg
    );
    // the straightened scan measures level
    let l = negative::source::load(&p, SourceSetting::Auto, InputGamma::Auto).unwrap();
    let straight = negative::autocrop::rotate(&l.image, -on.level_deg);
    let rest = negative::autocrop::measure_level(&straight, on.frame.crop_frac);
    assert!(rest.abs() < 0.2, "after levelling {rest}");
}

#[test]
fn brightness_can_be_typed_past_the_slider() {
    use negative::tone::BRIGHTNESS_TYPED_MAX;
    let img = negative_scan(300, 200);
    let p = dir().join("bright.tif");
    let c = PositiveCopy {
        format: CopyFormat::Tiff,
        bits: 16,
        ..Default::default()
    };
    save_positive(
        &Rgb32f {
            width: img.width,
            height: img.height,
            data: img
                .data
                .iter()
                .map(|p| p.map(lightcraft_color::transfer::linear_to_srgb))
                .collect(),
        },
        &p,
        &c,
        None,
    )
    .unwrap();
    let mean = |b: f64| {
        let o = ConvertOptions {
            brightness: b,
            ..Default::default()
        };
        let c = negative::convert(&p, &o, &Job::default()).unwrap();
        c.positive
            .data
            .iter()
            .map(|p| negative::luma(*p) as f64)
            .sum::<f64>()
            / c.positive.data.len() as f64
    };
    let (m100, m150, mn150) = (mean(100.0), mean(150.0), mean(-150.0));
    assert!(
        m150 > m100 + 0.005,
        "typed 150 brighter than the slider max: {m150} vs {m100}"
    );
    assert!(mn150 < mean(-100.0) - 0.005, "and -150 darker");
    for (v, ok) in [
        (BRIGHTNESS_TYPED_MAX, true),
        (-BRIGHTNESS_TYPED_MAX, true),
        (170.0, false),
        (f64::NAN, false),
    ] {
        let o = ConvertOptions {
            brightness: v,
            ..Default::default()
        };
        assert_eq!(o.validate().is_ok(), ok, "brightness {v}");
    }
    // the other sliders keep the slider range
    let o = ConvertOptions {
        lights: 101.0,
        ..Default::default()
    };
    assert!(o.validate().is_err());
}

#[test]
fn scanner_dng_positive_uses_its_colour_matrix() {
    // a scanner whose camera RGB mixes the channels: camera = A · linear sRGB. Its ColorMatrix1
    // (XYZ -> camera, D65) says so; an Edit Only render must give the sRGB picture back.
    use lightcraft_color::{Mat3, SRGB};
    let a = Mat3([[0.80, 0.15, 0.05], [0.10, 0.80, 0.10], [0.05, 0.20, 0.75]]);
    let srgb = Rgb32f::from_fn(96, 64, |x, y| {
        [
            0.05 + 0.8 * x as f32 / 96.0,
            0.1 + 0.7 * y as f32 / 64.0,
            0.3,
        ]
    });
    let cam = Rgb32f {
        width: srgb.width,
        height: srgb.height,
        data: srgb.data.iter().map(|p| a.apply_f32(*p)).collect(),
    };
    let white = a.apply([1.0; 3]);
    let mx = white.iter().cloned().fold(0.0, f64::max);
    let color = lightcraft_raw::ColorData {
        illuminant: [21, 0],
        color_matrix: [Some(a.mul(&SRGB.from_xyz())), None],
        as_shot_neutral: Some(white.map(|v| v / mx)),
        ..Default::default()
    };
    let p = dir().join("matrix.dng");
    std::fs::write(&p, linear_dng_with(&cam, false, color)).unwrap();
    let l = negative::source::load(&p, SourceSetting::Auto, InputGamma::Auto).unwrap();
    assert_eq!(l.linearised_by, "dng (colour matrix)");
    let o = ConvertOptions {
        film_type: FilmType::EditOnly,
        ..Default::default()
    };
    let out = negative::convert(&p, &o, &Job::default()).unwrap();
    let want: Vec<[f32; 3]> = srgb
        .data
        .iter()
        .map(|p| p.map(lightcraft_color::transfer::linear_to_srgb))
        .collect();
    let (mut worst, mut worst_raw) = (0f32, 0f32);
    for ((o, w), c) in out.positive.data.iter().zip(&want).zip(&cam.data) {
        let raw = c.map(lightcraft_color::transfer::linear_to_srgb);
        for k in 0..3 {
            worst = worst.max((o[k] - w[k]).abs());
            worst_raw = worst_raw.max((raw[k] - w[k]).abs());
        }
    }
    assert!(worst < 0.01, "matrix applied: off by {worst}");
    assert!(
        worst_raw > 0.05,
        "the mix is visible without the matrix ({worst_raw})"
    );
    // a negative keeps the scanner values (the matrix is for display colour only)
    let neg = negative::convert(&p, &ConvertOptions::default(), &Job::default()).unwrap();
    assert_eq!(neg.source, SourceKind::ScannerDng);
}

#[test]
fn dng_matrix_keeps_highlight_headroom() {
    // camera = diag(0.5, 1, 1) · sRGB: camera reds 0.6 and 0.8 are sRGB 1.2 and 1.6. Clipping them at
    // 1 before analysis would make them equal; one stop down must still tell them apart.
    use lightcraft_color::{Mat3, SRGB};
    let a = Mat3::diag(0.5, 1.0, 1.0);
    let cam = Rgb32f::from_fn(64, 32, |x, _| {
        if x < 32 {
            [0.6, 0.2, 0.2]
        } else {
            [0.8, 0.2, 0.2]
        }
    });
    let color = lightcraft_raw::ColorData {
        illuminant: [21, 0],
        color_matrix: [Some(a.mul(&SRGB.from_xyz())), None],
        as_shot_neutral: Some([0.5, 1.0, 1.0]),
        ..Default::default()
    };
    let p = dir().join("headroom.dng");
    std::fs::write(&p, linear_dng_with(&cam, false, color)).unwrap();
    let o = ConvertOptions {
        film_type: FilmType::EditOnly,
        exposure: -1.0,
        ..Default::default()
    };
    let out = negative::convert(&p, &o, &Job::default()).unwrap();
    let w = out.positive.width;
    let (l, r) = (out.positive.data[w / 4][0], out.positive.data[3 * w / 4][0]);
    assert!(r > l + 0.05, "one stop down: {l} vs {r}");
}

#[test]
fn borderless_scan_with_base_dense_scene_is_not_cropped() {
    // a borderless negative whose leftmost 70 columns are textured scene
    // at film-base density. The detector finds no border; the crop must stay the whole scan.
    let base = [0.85f32, 0.45, 0.25];
    let img = Rgb32f::from_fn(600, 400, |x, y| {
        let n = ((x * 31 + y * 17) % 7) as f32 * 0.004;
        // base-density scene at the left edge, and patches of it inside (so the frame detector
        // does not take it for a rebate: it finds no border, confidence 0)
        if x < 70 || ((x / 40) + (y / 40)) % 4 == 0 {
            base.map(|v| v * (0.97 + n))
        } else {
            let k = ((x / 13) * 7 + (y / 11) * 3) % 9;
            let d = [
                0.3 + 0.12 * (k % 3) as f32,
                0.4 + 0.1 * ((k / 3) % 3) as f32,
                0.5 + 0.08 * (k % 4) as f32,
            ];
            [0, 1, 2].map(|c| base[c] * 10f32.powf(-d[c]) + n * 0.5)
        }
    });
    let p = dir().join("borderless.tif");
    let c = PositiveCopy {
        format: CopyFormat::Tiff,
        bits: 16,
        ..Default::default()
    };
    save_positive(
        &Rgb32f {
            width: img.width,
            height: img.height,
            data: img
                .data
                .iter()
                .map(|p| p.map(lightcraft_color::transfer::linear_to_srgb))
                .collect(),
        },
        &p,
        &c,
        None,
    )
    .unwrap();
    let out = negative::convert(&p, &ConvertOptions::default(), &Job::default()).unwrap();
    assert_eq!(
        out.crop_px,
        (0, 0, 600, 400),
        "detector {} conf {}",
        out.detector,
        out.frame.confidence
    );
}
