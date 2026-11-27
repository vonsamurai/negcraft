//! Sprocket light (D55) on generated strip scans: a tinted backlight measured in the holes, the
//! slide path neutralised by it, and the fallbacks (clipped holes, no holes).

use negative::output::{CopyFormat, PositiveCopy, save_positive};
use negative::{ConvertOptions, CropMode, FilmType, Job, Rgb32f, WbMode};
use std::path::{Path, PathBuf};

fn dir() -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp/sprocket");
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Linear scan written as a 16-bit sRGB-tagged TIFF (read back to the same linear values).
fn write(img: &Rgb32f, name: &str) -> PathBuf {
    let p = dir().join(name);
    let c = PositiveCopy {
        format: CopyFormat::Tiff,
        bits: 16,
        ..Default::default()
    };
    let enc = Rgb32f {
        width: img.width,
        height: img.height,
        data: img
            .data
            .iter()
            .map(|p| p.map(|v| lightcraft_color::transfer::linear_to_srgb(v.clamp(0.0, 1.0))))
            .collect(),
    };
    save_positive(&enc, &p, &c, None).unwrap();
    p
}

/// The grey patches of [`slide_strip`]: (x0, y0, x1, y1).
const GREYS: [(usize, usize, usize, usize); 3] = [
    (300, 150, 400, 250),
    (550, 150, 650, 250),
    (800, 150, 900, 250),
];

/// A horizontal 135 slide strip, 1200 x 400 (35 mm across): `backlight` x transmittance. KS holes
/// (1.98 x 2.79 mm, pitch 4.75 mm) in both bands show the bare light; the slide's rebate is dense.
/// Three grey patches (neutral transmittance 0.2, 0.4, 0.6) and coloured ones in the image area.
fn slide_strip(backlight: [f32; 3]) -> Rgb32f {
    let (w, h) = (1200usize, 400usize);
    let mm = h as f32 / 35.0;
    let (hole_l, hole_a, pitch) = (1.98 * mm, 2.79 * mm, 4.75 * mm);
    let band = |y: f32| {
        (y - 2.9 * mm).abs() < hole_a / 2.0 || (y - (35.0 - 2.9) * mm).abs() < hole_a / 2.0
    };
    Rgb32f::from_fn(w, h, |x, y| {
        let (xf, yf) = (x as f32, y as f32);
        let t: [f32; 3] = if yf < 6.0 * mm || yf > 29.0 * mm {
            // rebate band: holes are bare light, the film between them dense
            let k = (xf / pitch).fract() * pitch;
            if band(yf) && k < hole_l {
                [1.0; 3]
            } else {
                [0.02; 3]
            }
        } else if let Some(g) = GREYS
            .iter()
            .position(|&(x0, y0, x1, y1)| x >= x0 && x < x1 && y >= y0 && y < y1)
        {
            [[0.2; 3], [0.4; 3], [0.6; 3]][g]
        } else {
            // coloured scene with some texture
            let k = ((x / 37) + (y / 29)) % 5;
            [
                0.15 + 0.12 * k as f32,
                0.3 + 0.05 * ((k * 3) % 5) as f32,
                0.2 + 0.1 * ((k * 2) % 5) as f32,
            ]
        };
        [0, 1, 2].map(|c| backlight[c] * t[c])
    })
}

#[test]
fn backlight_is_measured_and_neutralises_a_slide() {
    let bl = [0.9f32, 0.75, 0.55];
    let img = slide_strip(bl);
    let m = negative::sprocket::measure(&img);
    assert_eq!(m.status, "ok", "{m:?}");
    assert!(m.holes >= 6, "{m:?}");
    let got = m.backlight_rgb.unwrap();
    for c in 0..3 {
        let e = (got[c] / bl[c] as f64 - 1.0).abs();
        assert!(
            e < 0.01,
            "channel {c}: {} vs {} ({:.2} %)",
            got[c],
            bl[c],
            e * 100.0
        );
    }
    // the slide path: transmittance = scan / backlight, so the grey patches come out neutral
    let p = write(&img, "slide_strip.tif");
    let grey_spread = |wb: WbMode| {
        let o = ConvertOptions {
            film_type: FilmType::Positive,
            crop: CropMode::None,
            wb,
            ..Default::default()
        };
        let c = negative::convert(&p, &o, &Job::default()).unwrap();
        assert_eq!(c.positive.width, 1200);
        let mut worst = 0f32;
        for &(x0, y0, x1, y1) in &GREYS {
            let mut acc = [0f32; 3];
            let mut n = 0f32;
            for y in y0 + 10..y1 - 10 {
                for x in x0 + 10..x1 - 10 {
                    let q = c.positive.data[y * 1200 + x];
                    for k in 0..3 {
                        acc[k] += q[k];
                    }
                    n += 1.0;
                }
            }
            let m = acc.map(|v| v / n);
            worst = worst.max(m[0].max(m[1]).max(m[2]) - m[0].min(m[1]).min(m[2]));
        }
        (worst, c)
    };
    let (spread, c) = grey_spread(WbMode::Sprocket);
    assert!(c.warnings.is_empty() && c.info.wb_fallback.is_none());
    assert_eq!(
        c.info.backlight_rgb.map(|b| b.map(|v| (v * 100.0).round())),
        Some([90.0, 75.0, 55.0])
    );
    assert!(spread < 0.02, "greys under sprocket WB: spread {spread}");
    // the same slide without the measured light keeps the lamp's tint (shared points)
    let (tinted, _) = grey_spread(WbMode::Base);
    assert!(tinted > 0.08, "greys without it: spread {tinted}");
}

#[test]
fn clipped_holes_fall_back_with_a_warning() {
    // over-exposed scan: the holes (and only they) reach white
    let img = slide_strip([1.6, 1.4, 1.2]);
    let m = negative::sprocket::measure(&img);
    assert_eq!(m.status, "clipped", "{m:?}");
    assert!(m.backlight_rgb.is_none() && m.clipped_share > 0.5);
    let p = write(&img, "clipped_strip.tif");
    let o = ConvertOptions {
        film_type: FilmType::Positive,
        crop: CropMode::None,
        wb: WbMode::Sprocket,
        ..Default::default()
    };
    let c = negative::convert(&p, &o, &Job::default()).unwrap();
    assert_eq!(
        c.info.wb_fallback,
        Some(WbMode::Neutral),
        "a positive falls back to Auto-Neutral"
    );
    let w = &c.warnings[0];
    assert_eq!(w.code, "sprocket_wb_unavailable");
    assert!(
        w.message.contains("lower the scan exposure"),
        "{}",
        w.message
    );
}

#[test]
fn holder_scan_without_holes_falls_back_to_the_base() {
    // a negative in a holder: orange rebate all round, no sprocket holes
    let base = [0.85f32, 0.45, 0.25];
    let img = Rgb32f::from_fn(600, 400, |x, y| {
        let (bx, by) = (60, 40);
        if x < bx || y < by || x >= 600 - bx || y >= 400 - by {
            return base;
        }
        let k = ((x / 13) * 7 + (y / 11) * 3) % 9;
        let d = [
            0.3 + 0.12 * (k % 3) as f32,
            0.4 + 0.1 * ((k / 3) % 3) as f32,
            0.5 + 0.08 * (k % 4) as f32,
        ];
        [0, 1, 2].map(|c| base[c] * 10f32.powf(-d[c]))
    });
    assert_eq!(negative::sprocket::measure(&img).status, "none");
    let p = write(&img, "holder.tif");
    let o = ConvertOptions {
        wb: WbMode::Sprocket,
        ..Default::default()
    };
    let c = negative::convert(&p, &o, &Job::default()).unwrap();
    assert_eq!(
        c.info.wb_fallback,
        Some(WbMode::Base),
        "the rebate base was measured"
    );
    assert_eq!(c.warnings[0].code, "sprocket_wb_unavailable");
    assert!(c.warnings[0].message.contains("no sprocket holes"));
    // renders like the base mode it fell back to
    let b = negative::convert(
        &p,
        &ConvertOptions {
            wb: WbMode::Base,
            ..Default::default()
        },
        &Job::default(),
    )
    .unwrap();
    assert_eq!(c.positive.data, b.positive.data);
    // and the default WB never warns
    let d = negative::convert(&p, &ConvertOptions::default(), &Job::default()).unwrap();
    assert!(d.warnings.is_empty());
}

/// A colour negative strip in a holder that hides most of each hole across the strip (as on the
/// autumn ARW sample): 1800 x 600, film 35 mm across, the holder's lip over all but the inner 0.8 mm
/// of each 2.79 mm hole, shading the outer 0.3 mm of what shows (the light ramps up toward the film).
fn cut_hole_strip(backlight: [f32; 3]) -> Rgb32f {
    let (w, h) = (1800usize, 600usize);
    let (top, bottom) = (60.0f32, 540.0f32);
    let mm = (bottom - top) / 35.0;
    let (hole_l, pitch) = (1.98 * mm, 4.75 * mm);
    let base = [0.75f32, 0.33, 0.24];
    Rgb32f::from_fn(w, h, |x, y| {
        let (xf, yf) = (x as f32, y as f32);
        // across, from the nearer film edge
        let d = (yf - top).min(bottom - yf);
        if yf < top || yf >= bottom || d < 3.99 * mm {
            return [0.02; 3];
        }
        let in_hole = d < 4.79 * mm && (xf / pitch).fract() * pitch < hole_l;
        if in_hole {
            // open from 4.29 mm in; shaded by the lip before that
            let t = ((d - 3.99 * mm) / (0.3 * mm)).clamp(0.1, 1.0);
            return backlight.map(|v| v * t);
        }
        if d < 6.0 * mm {
            return [0, 1, 2].map(|c| backlight[c] * base[c]);
        }
        let k = ((x / 23) * 7 + (y / 19) * 3) % 9;
        let dn = [
            0.4 + 0.15 * (k % 3) as f32,
            0.5 + 0.12 * ((k / 3) % 3) as f32,
            0.6 + 0.1 * (k % 4) as f32,
        ];
        [0, 1, 2].map(|c| backlight[c] * base[c] * 10f32.powf(-dn[c]))
    })
}

#[test]
fn holes_a_holder_cuts_still_measure_the_light() {
    // the autumn ARW sample: holes visible along the top, but the holder covers most of each, so
    // they failed the hole-shape check ("no sprocket holes found")
    let light = [0.8f32, 0.82, 0.88];
    let m = negative::sprocket::measure(&cut_hole_strip(light));
    assert_eq!(m.status, "ok", "{m:?}");
    assert!(m.holes >= 6, "{m:?}");
    // the open part, not the shaded one
    let b = m.backlight_rgb.expect("measured");
    for c in 0..3 {
        assert!(
            (b[c] / light[c] as f64 - 1.0).abs() < 0.03,
            "backlight {b:?} vs {light:?}"
        );
    }
    // the film between cut holes is shaded by the lip too: it is not taken as the film base
    assert_eq!(m.rebate_rgb, None);
    // the hole size across is the whole hole's (from its length), not the sliver's
    let g = m.holes().expect("geometry");
    assert!(
        g.horizontal && (g.hole_across * 600.0 - 2.79 * 480.0 / 35.0).abs() < 6.0,
        "{g:?}"
    );
}

#[test]
fn light_leaking_along_a_holder_edge_is_not_cut_holes() {
    // a holder hides the holes entirely; light leaks along its window edge in
    // slivers of uneven length. Not holes: no measurement, no hole layout
    let mut img = cut_hole_strip([0.8, 0.82, 0.88]);
    let (w, h) = (img.width, img.height);
    let mm = 480.0f32 / 35.0;
    for y in 0..h {
        for x in 0..w {
            let d = (y as f32 - 60.0).min(540.0 - y as f32);
            if (3.99 * mm..4.79 * mm).contains(&d) {
                // the holes covered; leaks of 1.4 to 2.6 mm every ~4.7 mm instead
                let k = (x as f32 / (4.7 * mm)) as usize;
                let len = (1.4 + 0.3 * (k % 5) as f32) * mm;
                let lit = (x as f32 % (4.7 * mm)) < len && d >= 4.29 * mm;
                img.data[y * w + x] = if lit { [0.8, 0.82, 0.88] } else { [0.02; 3] };
            }
        }
    }
    let m = negative::sprocket::measure(&img);
    assert_eq!(m.status, "none", "{m:?}");
    assert!(m.holes().is_none() && m.backlight_rgb.is_none());
}

/// A B&W negative in a holder, 1500 x 1000 (D71): an opaque holder with a 1000 x 600 window that
/// the film fills (holes hidden), the image running to the window's edges. Scan values are
/// `light` x the film's transmittance; the clear base passes about half.
const LEAK_LIGHT: [f32; 3] = [0.8, 0.82, 0.88];
const BW_BASE: [f32; 3] = [0.52, 0.5, 0.5];
const HOLDER: [f32; 3] = [0.008; 3];

fn through(density: f32) -> [f32; 3] {
    [0, 1, 2].map(|c| LEAK_LIGHT[c] * BW_BASE[c] * 10f32.powf(-density))
}

/// `floor`: the thinnest image density (the image's patches run from it to 0.6 above).
fn holder_negative(floor: f32) -> Rgb32f {
    Rgb32f::from_fn(1500, 1000, |x, y| {
        if !(250..1250).contains(&x) || !(200..800).contains(&y) {
            return HOLDER;
        }
        let k = ((x / 37) * 7 + (y / 29) * 3) % 7;
        through(floor + 0.1 * k as f32)
    })
}

fn fill(img: &mut Rgb32f, (x0, y0, x1, y1): (usize, usize, usize, usize), v: [f32; 3]) {
    for y in y0..y1 {
        for x in x0..x1 {
            img.data[y * img.width + x] = v;
        }
    }
}

#[test]
fn light_past_the_film_edge_in_a_holder_is_measured() {
    // the film ends 60 px inside the window: bare light between its edge and the holder, then
    // 40 px of clear film (the gap before the frame)
    let mut img = holder_negative(0.3);
    fill(&mut img, (250, 200, 310, 800), LEAK_LIGHT);
    fill(&mut img, (310, 200, 350, 800), through(0.0));
    let m = negative::sprocket::measure(&img);
    assert_eq!(m.status, "leak", "{m:?}");
    let b = m.usable().expect("the light");
    for c in 0..3 {
        assert!(
            (b[c] / LEAK_LIGHT[c] as f64 - 1.0).abs() < 0.01,
            "light {b:?} vs {LEAK_LIGHT:?}"
        );
    }
    // a leak is not a row of holes: no layout for the crops or the edge print, no rebate
    assert!(m.holes == 0 && m.geometry.is_none() && m.holes().is_none());
    assert_eq!(m.rebate_rgb, None);
    assert!(m.confidence >= negative::sprocket::MIN_CONFIDENCE);
    // sprocket WB takes it without a warning; the crop is the one any other WB gets
    let p = write(&img, "leak.tif");
    let convert = |wb: WbMode| {
        let o = ConvertOptions {
            wb,
            ..Default::default()
        };
        negative::convert(&p, &o, &Job::default()).unwrap()
    };
    let c = convert(WbMode::Sprocket);
    assert!(
        c.warnings.is_empty() && c.info.wb_fallback.is_none(),
        "{:?}",
        c.warnings
    );
    assert_eq!(c.sprocket.status, "leak");
    assert_eq!(
        c.info.backlight_rgb.map(|b| b.map(|v| (v * 100.0).round())),
        Some([80.0, 82.0, 88.0])
    );
    assert_eq!(c.frame.crop_frac, convert(WbMode::Base).frame.crop_frac);
}

#[test]
fn clear_rebate_through_a_holder_slot_is_not_a_leak() {
    // DSC_0215-like: a slotted holder shows clear rebate with its edge print above and below the
    // frame. It is the brightest thing in the scan, even and unclipped, well over 10 % brighter
    // than any film: the brightness-only rule took it for the light (D67). No film edge beside
    // it, so it is not
    let mut img = holder_negative(0.3);
    for y0 in [110, 840] {
        fill(&mut img, (550, y0, 950, y0 + 50), through(0.0));
        // edge print
        for x0 in [600, 640, 690, 820] {
            fill(&mut img, (x0, y0 + 12, x0 + 14, y0 + 38), through(1.2));
        }
    }
    let m = negative::sprocket::measure(&img);
    assert_eq!(m.status, "none", "{m:?}");
    assert!(m.usable().is_none() && m.backlight_rgb.is_none());
}

#[test]
fn a_rebate_rim_beside_an_even_image_area_is_not_a_leak() {
    // DSC_0149-like: the window shows the clear gaps beside the frame, bright rims between the
    // holder and the image. An even part of the image (a wall) lies along one rim like a band of
    // film base beside light, but it is not the base: other parts of the image are brighter
    let mut img = holder_negative(0.3);
    fill(&mut img, (250, 200, 290, 800), through(0.0));
    fill(&mut img, (1210, 200, 1250, 800), through(0.0));
    fill(&mut img, (290, 200, 350, 800), through(0.45));
    let m = negative::sprocket::measure(&img);
    assert_eq!(m.status, "none", "{m:?}");
}

#[test]
fn an_evenly_exposed_frame_beside_its_rebate_is_not_a_leak() {
    // a fogged frame: one even density across the window, the clear gap beside it. Nothing in the
    // scan is brighter than the frame but the gap, as with film base beside light; but film base
    // beside a leak is a band, with the image (or the holder) soon after it
    let mut img = holder_negative(0.3);
    fill(&mut img, (250, 200, 1250, 800), through(0.4));
    fill(&mut img, (250, 200, 290, 800), through(0.0));
    let m = negative::sprocket::measure(&img);
    assert_eq!(m.status, "none", "{m:?}");
}

#[test]
fn clear_film_with_film_on_both_sides_is_not_a_leak() {
    // a clear patch of the image (an unlit doorway) in an even wall, with nothing brighter than
    // the wall elsewhere: light must lie outside the film, between its edge and the holder
    let mut img = holder_negative(0.5);
    fill(&mut img, (590, 340, 910, 660), through(0.5));
    fill(&mut img, (650, 400, 850, 600), through(0.0));
    let m = negative::sprocket::measure(&img);
    assert_eq!(m.status, "none", "{m:?}");
}

#[test]
fn a_sliver_the_holder_shades_is_not_measured() {
    // light past the film's edge, but only 4 px of it (two working pixels) and shaded by the
    // holder's edge: it never reaches the light's level, so it would read low
    let mut img = holder_negative(0.3);
    for (i, t) in [0.45f32, 0.7, 0.85, 0.9].into_iter().enumerate() {
        fill(
            &mut img,
            (250 + i, 200, 251 + i, 800),
            LEAK_LIGHT.map(|v| v * t),
        );
    }
    fill(&mut img, (254, 200, 300, 800), through(0.0));
    let m = negative::sprocket::measure(&img);
    assert_eq!(m.status, "none", "{m:?}");
}
