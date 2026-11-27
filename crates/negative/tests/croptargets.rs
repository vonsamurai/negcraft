//! Crop targets (D57) on a generated 135 strip scan in a holder: `photo` is the exposed image only,
//! `sprockets` the full film width (holes, edge print) and one frame along the strip, with the
//! analysis read from the photo in both.

use negative::output::{CopyFormat, PositiveCopy, save_positive};
use negative::{ConvertOptions, CropMode, Job, Rgb32f};
use std::path::{Path, PathBuf};

/// A frame of the author's test roll, `$NEGCRAFT_FILM_DIR/<name>.NEF`: tests that need one skip
/// without it (an empty path when the variable is unset).
fn film_frame(name: &str) -> PathBuf {
    std::env::var_os("NEGCRAFT_FILM_DIR").map_or_else(PathBuf::new, |d| {
        PathBuf::from(d).join(format!("{name}.NEF"))
    })
}

fn dir() -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp/croptargets");
    std::fs::create_dir_all(&d).unwrap();
    d
}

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

/// Pixels per mm of the generated scan.
const MM: f32 = 14.0;
/// Film edges (rows): the strip is 35 mm wide, a dark holder above and below.
const FILM: (f32, f32) = (40.0, 40.0 + 35.0 * MM);
const W: usize = 1500;
const H: usize = 570;

/// Hole rows (y extent): KS holes 2.79 mm across, 2.0 mm in from each film edge.
fn hole_rows() -> [(f32, f32); 2] {
    [
        (FILM.0 + 2.0 * MM, FILM.0 + 4.79 * MM),
        (FILM.1 - 4.79 * MM, FILM.1 - 2.0 * MM),
    ]
}

/// The middle frame (x extent): 36 x 24 mm, frames 38 mm apart (8 perforations of 4.75 mm).
fn frame_x(k: i32) -> (f32, f32) {
    let c = W as f32 / 2.0 + k as f32 * 38.0 * MM;
    (c - 18.0 * MM, c + 18.0 * MM)
}

/// A colour negative strip in a holder: orange base, bare light in the holes, three frames.
fn strip() -> Rgb32f {
    let base = [0.8f32, 0.45, 0.25];
    let light = [0.95f32, 0.93, 0.9];
    let (img0, img1) = (FILM.0 + 5.5 * MM, FILM.0 + 29.5 * MM);
    Rgb32f::from_fn(W, H, |x, y| {
        let (xf, yf) = (x as f32, y as f32);
        if yf < FILM.0 || yf >= FILM.1 {
            return [0.002; 3];
        }
        let hole = hole_rows().iter().any(|&(a, b)| yf >= a && yf < b)
            && (xf / (4.75 * MM)).fract() * 4.75 < 1.98;
        if hole {
            return light;
        }
        let in_frame = (-1..=1).any(|k| {
            let (a, b) = frame_x(k);
            xf >= a && xf < b
        });
        if !(in_frame && yf >= img0 && yf < img1) {
            return base;
        }
        let k = ((x / 23) * 7 + (y / 19) * 3) % 9;
        let d = [
            0.4 + 0.15 * (k % 3) as f32,
            0.5 + 0.12 * ((k / 3) % 3) as f32,
            0.6 + 0.1 * (k % 4) as f32,
        ];
        [0, 1, 2].map(|c| base[c] * 10f32.powf(-d[c]))
    })
}

fn convert(p: &Path, crop: CropMode, choke: f64) -> negative::Converted {
    let o = ConvertOptions {
        crop,
        choke,
        ..Default::default()
    };
    negative::convert(p, &o, &Job::default()).unwrap()
}

#[test]
fn photo_excludes_the_holes_and_sprockets_spans_the_film() {
    let p = write(&strip(), "strip.tif");
    let photo = convert(&p, CropMode::Auto, 0.0);
    let film = convert(&p, CropMode::Sprockets, 0.0);
    let [(t0, t1), (b0, b1)] = hole_rows();
    let (x0, y0, x1, y1) = photo.crop_px;
    // the photo: inside the hole rows, one frame
    assert!(
        y0 as f32 >= t1 && (y1 as f32) <= b0,
        "photo {:?}",
        photo.crop_px
    );
    let (f0, f1) = frame_x(0);
    assert!(
        (x0 as f32 - f0).abs() < 0.03 * W as f32 && (x1 as f32 - f1).abs() < 0.03 * W as f32,
        "photo {:?} vs frame {f0}..{f1}",
        photo.crop_px
    );
    assert_eq!(photo.photo_px, photo.crop_px);
    // sprockets: every hole row, the film edges (not the holder), the middle of the gaps
    let (sx0, sy0, sx1, sy1) = film.crop_px;
    assert!(
        (sy0 as f32) <= t0 && (sy1 as f32) >= b1,
        "sprockets {:?} misses a hole row",
        film.crop_px
    );
    assert!(
        (sy0 as f32 - FILM.0).abs() <= 4.0 && (sy1 as f32 - FILM.1).abs() <= 4.0,
        "sprockets {:?} vs film edges {FILM:?}",
        film.crop_px
    );
    let gap = 1.0 * MM; // half a 2 mm gap
    assert!(
        (sx0 as f32 - (f0 - gap)).abs() <= 0.5 * MM && (sx1 as f32 - (f1 + gap)).abs() <= 0.5 * MM,
        "sprockets {:?} vs gap middles {}..{}",
        film.crop_px,
        f0 - gap,
        f1 + gap
    );
    assert!(film.warnings.is_empty(), "{:?}", film.warnings);
    // the analysis reads the photo in both modes: same tones, and the photo renders the same
    assert_eq!(film.photo_px, photo.crop_px);
    assert_eq!(film.info.density_lo, photo.info.density_lo);
    assert_eq!(film.info.density_hi, photo.info.density_hi);
    let fw = film.positive.width;
    let pw = photo.positive.width;
    for y in 0..y1 - y0 {
        for x in 0..x1 - x0 {
            let a = film.positive.data[(y + y0 - sy0) * fw + x + x0 - sx0];
            let b = photo.positive.data[y * pw + x];
            assert_eq!(a, b, "photo pixel {x},{y}");
        }
    }
    // the holes come out as the clear rebate does, the darkest film value (clamped: bare light
    // never inverts past the base)
    let pitch = 4.75 * MM;
    let hx = ((sx0 as f32 / pitch).ceil() * pitch + 0.99 * MM) as usize;
    let hy = ((t0 + t1) / 2.0) as usize;
    let at = |x: usize, y: usize| film.positive.data[(y - sy0) * fw + x - sx0];
    let hole = at(hx, hy);
    let rebate = at(hx + (2.4 * MM) as usize, hy);
    assert_eq!(hole, rebate);
    let luma = |p: [f32; 3]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
    let darkest = film
        .positive
        .data
        .iter()
        .map(|&p| luma(p))
        .fold(f32::MAX, f32::min);
    assert!(
        luma(hole) <= darkest + 1e-6,
        "hole {hole:?} vs darkest {darkest}"
    );
    // choke applies to the sprockets crop too
    let wider = convert(&p, CropMode::Sprockets, -2.0);
    assert!(wider.crop_px.2 - wider.crop_px.0 < sx1 - sx0);
}

#[test]
fn holder_scan_without_holes_warns() {
    // a frame in a holder window: rebate all round, no holes
    let base = [0.85f32, 0.45, 0.25];
    let img = Rgb32f::from_fn(700, 480, |x, y| {
        if !(30..670).contains(&x) || !(30..450).contains(&y) {
            return [0.002; 3];
        }
        let (bx, by) = (80, 60);
        if x < bx || y < by || x >= 700 - bx || y >= 480 - by {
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
    let p = write(&img, "holder.tif");
    let photo = convert(&p, CropMode::Auto, 0.0);
    let film = convert(&p, CropMode::Sprockets, 0.0);
    assert_eq!(film.warnings[0].code, "sprockets_not_visible");
    let (a, b) = (photo.crop_px, film.crop_px);
    // around the photo, inside the holder window
    assert!(
        b.0 <= a.0 && b.1 <= a.1 && b.2 >= a.2 && b.3 >= a.3,
        "{b:?} vs {a:?}"
    );
    assert!(b.0 >= 28 && b.1 >= 28 && b.2 <= 672 && b.3 <= 452, "{b:?}");
    assert!(photo.warnings.is_empty());
}

#[test]
fn photo_is_auto_and_old_names_still_parse() {
    let parse = |s: &str| serde_json::from_str::<CropMode>(&format!("\"{s}\"")).unwrap();
    assert_eq!(parse("photo"), CropMode::Auto);
    assert_eq!(parse("sprockets"), CropMode::Sprockets);
    for (s, m) in [
        ("auto", CropMode::Auto),
        ("holder", CropMode::Holder),
        ("frame", CropMode::Frame),
        ("none", CropMode::None),
    ] {
        assert_eq!(parse(s), m);
    }
    assert_eq!(CropMode::ALL.len(), 5);
}

#[test]
fn a_reused_sprockets_frame_keeps_its_photo_for_the_analysis() {
    // `--crop sprockets --shared-base` reuses pass 1's frame in pass 2; the
    // frame is the film crop, and the analysis must still read only the photo inside it
    let p = write(&strip(), "strip_reuse.tif");
    let first = convert(&p, CropMode::Sprockets, 0.0);
    assert!(first.frame.photo_frac.is_some());
    let o = ConvertOptions {
        crop: CropMode::Sprockets,
        ..Default::default()
    };
    let job = Job {
        frame: Some(first.frame.clone()),
        level_deg: first.level_deg,
        shared_base: Some(first.info.film_base_rgb),
        ..Default::default()
    };
    let again = negative::convert(&p, &o, &job).unwrap();
    assert_eq!(again.crop_px, first.crop_px);
    assert_eq!(
        again.photo_px, first.photo_px,
        "the photo, not the film crop"
    );
    assert_ne!(again.photo_px, again.crop_px);
    assert_eq!(again.info.density_lo, first.info.density_lo);
    assert_eq!(again.info.density_hi, first.info.density_hi);
}

#[test]
fn a_strip_photo_is_placed_by_the_135_layout_even_with_one_hole_row_found() {
    // DSC_0284: the hole finder saw only the top row (the bottom holes were
    // dimmer), and the detector's crop ran from mid-frame into the bottom holes
    let img = strip();
    let [(t0, t1), (b0, _)] = hole_rows();
    let geo = negative::sprocket::HoleGeometry {
        horizontal: true,
        bands: vec![[(t0 / H as f32) as f64, (t1 / H as f32) as f64]],
        hole_across: (2.79 * MM / H as f32) as f64,
        pitch: (4.75 * MM / W as f32) as f64,
    };
    let (f0, f1) = frame_x(0);
    let wrong = [
        (f0 as f64 + 60.0) / W as f64,
        0.45,
        (f1 as f64 - 60.0) / W as f64,
        0.99,
    ];
    let p = negative::filmcrop::photo_in_strip(&img, wrong, &geo).expect("placed");
    let (y0, y1) = (p[1] * H as f64, p[3] * H as f64);
    // between the rows, the found one and the one placed from it, and the whole image height
    assert!(y0 >= t1 as f64 && y1 <= b0 as f64, "{p:?}");
    assert!(y1 - y0 >= 22.0 * MM as f64, "{p:?}");
    // along: the frame between its gaps, not the detector's short extent
    let (x0, x1) = (p[0] * W as f64, p[2] * W as f64);
    assert!(
        (x0 - f0 as f64).abs() <= MM as f64 && (x1 - f1 as f64).abs() <= MM as f64,
        "{p:?} vs frame {f0}..{f1}"
    );
}

fn both_rows() -> negative::sprocket::HoleGeometry {
    let [(t0, t1), (b0, b1)] = hole_rows();
    negative::sprocket::HoleGeometry {
        horizontal: true,
        bands: vec![
            [(t0 / H as f32) as f64, (t1 / H as f32) as f64],
            [(b0 / H as f32) as f64, (b1 / H as f32) as f64],
        ],
        hole_across: (2.79 * MM / H as f32) as f64,
        pitch: (4.75 * MM / W as f32) as f64,
    }
}

#[test]
fn fogged_film_at_a_strip_end_is_left_out_of_the_photo() {
    // DSC_0240, 0285: light-struck leader fogs part of the last frame, photo and
    // rebate alike; the photo is what is left of the image
    let mut img = strip();
    let (f0, f1) = frame_x(0);
    let fog_end = f0 + 10.0 * MM;
    let [(t0, t1), (b0, b1)] = hole_rows();
    for y in 0..H {
        let yf = y as f32;
        let hole = (yf >= t0 && yf < t1) || (yf >= b0 && yf < b1);
        if yf < FILM.0 || yf >= FILM.1 {
            continue;
        }
        for x in 0..(fog_end as usize) {
            let p = &mut img.data[y * W + x];
            // the holes stay bare light; everything else is dense fog
            if !(hole && (x as f32 / (4.75 * MM)).fract() * 4.75 < 1.98) {
                *p = p.map(|v| v * 0.008);
            }
        }
    }
    let (i0, i1) = (FILM.0 + 5.5 * MM, FILM.0 + 29.5 * MM);
    let photo = [
        f0 as f64 / W as f64,
        i0 as f64 / H as f64,
        f1 as f64 / W as f64,
        i1 as f64 / H as f64,
    ];
    let p = negative::filmcrop::photo_in_strip(&img, photo, &both_rows()).expect("placed");
    let (x0, x1) = (p[0] * W as f64, p[2] * W as f64);
    assert!(x0 >= fog_end as f64, "{x0} inside the fog (ends {fog_end})");
    assert!(
        x0 <= (fog_end + 2.0 * MM) as f64,
        "{x0}: more than the fog cut"
    );
    assert!((x1 - f1 as f64).abs() <= MM as f64, "{x1} vs {f1}");
}

#[test]
fn sky_at_a_frame_end_is_not_fog() {
    // as dense as fog, but the rebate beside it is clear film: kept
    let mut img = strip();
    let (f0, f1) = frame_x(0);
    let (i0, i1) = (FILM.0 + 5.5 * MM, FILM.0 + 29.5 * MM);
    for y in i0 as usize..i1 as usize {
        for x in f0 as usize..(f0 + 10.0 * MM) as usize {
            let p = &mut img.data[y * W + x];
            *p = p.map(|v| v * 0.02);
        }
    }
    let photo = [
        f0 as f64 / W as f64,
        i0 as f64 / H as f64,
        f1 as f64 / W as f64,
        i1 as f64 / H as f64,
    ];
    let p = negative::filmcrop::photo_in_strip(&img, photo, &both_rows()).unwrap_or(photo);
    assert!((p[0] * W as f64 - f0 as f64).abs() <= MM as f64, "{p:?}");
}

#[test]
fn a_strip_photo_never_starts_inside_a_wide_gap() {
    // DSC_0279, 0290: the gap before the frame was wider than 2 mm, so half a gap past its middle
    // still left a sliver of it; the photo now starts past the gap's own edge
    let mut img = strip();
    let (f0, f1) = frame_x(0);
    let (i0, i1) = (FILM.0 + 5.5 * MM, FILM.0 + 29.5 * MM);
    let wide = f0 + 1.5 * MM;
    for y in i0 as usize..i1 as usize {
        for x in f0 as usize..wide as usize {
            img.data[y * W + x] = [0.8, 0.45, 0.25];
        }
    }
    let photo = [
        (f0 - 30.0) as f64 / W as f64,
        i0 as f64 / H as f64,
        (f1 + 30.0) as f64 / W as f64,
        i1 as f64 / H as f64,
    ];
    let p = negative::filmcrop::photo_in_strip(&img, photo, &both_rows()).expect("placed");
    assert!(
        p[0] * W as f64 >= wide as f64,
        "{p:?}: starts inside the gap (ends {wide})"
    );
    assert!(p[0] * W as f64 <= (wide + MM) as f64, "{p:?}");
}

/// A holder scan without holes: a dark holder, the film (a 0.7 mm clear border round the frame),
/// one 36 x 24 mm frame and, 2 mm on, the edge of the next.
fn holder_window() -> (Rgb32f, [f32; 4]) {
    let (w, h) = (900usize, 600usize);
    let base = [0.7f32, 0.7, 0.7];
    let (fx0, fy0) = (150.0f32, 120.0f32);
    let frame = [fx0, fy0, fx0 + 36.0 * MM, fy0 + 24.0 * MM];
    let next = frame[2] + 2.0 * MM;
    let film = [
        frame[0] - 10.0,
        frame[1] - 10.0,
        next + 60.0,
        frame[3] + 10.0,
    ];
    let img = Rgb32f::from_fn(w, h, |x, y| {
        let (xf, yf) = (x as f32, y as f32);
        if xf < film[0] || xf >= film[2] || yf < film[1] || yf >= film[3] {
            return [0.002; 3];
        }
        let inside = yf >= frame[1] && yf < frame[3];
        if inside && ((xf >= frame[0] && xf < frame[2]) || xf >= next) {
            let k = ((x / 17) * 5 + (y / 13) * 3) % 7;
            let d = 0.3 + 0.15 * k as f32;
            return base.map(|v| v * 10f32.powf(-d));
        }
        base
    });
    (img, frame)
}

#[test]
fn a_holder_scan_without_holes_is_cropped_to_its_frame_edges() {
    // DSC_0220-0225, 0243-0246 and 0170-0237: without holes the detectors cut the
    // frame short or took in the rebate, edge print and the next frame; D72 finds the 3:2
    // rectangle the four frame edges make
    let (img, fr) = holder_window();
    let f = negative::edgeframe::frame_by_edges(&img).expect("found");
    let (w, h) = (img.width as f32, img.height as f32);
    let px = [
        f[0] as f32 * w,
        f[1] as f32 * h,
        f[2] as f32 * w,
        f[3] as f32 * h,
    ];
    // inside the frame (not the clear border or the next frame), and nearly all of it (the soft
    // edge inset is 0.5 % and a search cell a side)
    assert!(
        px[0] >= fr[0] && px[1] >= fr[1] && px[2] <= fr[2] && px[3] <= fr[3],
        "{px:?} vs {fr:?}"
    );
    let area = (px[2] - px[0]) * (px[3] - px[1]);
    assert!(
        area >= 0.9 * (fr[2] - fr[0]) * (fr[3] - fr[1]),
        "{px:?} vs {fr:?}"
    );
}

#[test]
fn holder_scans_without_holes_crop_to_the_frame_on_the_test_roll() {
    // the pipeline on two frames of the test roll (skipped when absent): DSC_0225 was cut to the
    // edge-print slot ("26A"), DSC_0243 took in the rebate, edge print and both neighbours. The
    // frames' image areas, measured by hand on uncropped renders ([l, t, r, b] fractions).
    for (f, frame) in [
        ("DSC_0225", [0.205, 0.215, 0.833, 0.836]),
        ("DSC_0243", [0.190, 0.178, 0.818, 0.820]),
    ] {
        let p = film_frame(f);
        if !p.is_file() {
            eprintln!("{f} missing: skipped");
            continue;
        }
        let c = negative::convert(&p, &ConvertOptions::default(), &Job::default()).unwrap();
        let cf = c.frame.crop_frac;
        let tol = 0.005;
        assert!(
            cf[0] >= frame[0] - tol
                && cf[1] >= frame[1] - tol
                && cf[2] <= frame[2] + tol
                && cf[3] <= frame[3] + tol,
            "{f}: {cf:?} outside the frame {frame:?}"
        );
        let area = |r: [f64; 4]| (r[2] - r[0]) * (r[3] - r[1]);
        assert!(
            area(cf) >= 0.9 * area(frame),
            "{f}: {cf:?} leaves out part of {frame:?}"
        );
    }
}

#[test]
fn no_frame_edges_no_frame() {
    let flat = Rgb32f::from_fn(900, 600, |x, y| {
        let k = ((x / 17) * 5 + (y / 13) * 3) % 7;
        [0.2 + 0.05 * k as f32; 3]
    });
    assert_eq!(negative::edgeframe::frame_by_edges(&flat), None);
}

#[test]
fn holder_frames_are_trimmed_to_their_edges_and_analysed_whole_on_the_test_roll() {
    // D74 on holder scans of the test roll (skipped when absent): DSC_0150 loses the black border inside the
    // holder frame; DSC_0130 is part-exposed, so the edges' frame (taking in the blank half) only
    // trims its left border. Either way the look is read on the whole holder frame, as with
    // `crop: holder`, and survives the frame being reused (a folder's second pass).
    for (f, keep_right) in [("DSC_0150", false), ("DSC_0130", true)] {
        let p = film_frame(f);
        if !p.is_file() {
            eprintln!("{f} missing: skipped");
            continue;
        }
        let holder = convert(&p, CropMode::Holder, 0.0);
        let auto = convert(&p, CropMode::Auto, 0.0);
        let (h, a) = (holder.crop_px, auto.crop_px);
        assert!(
            a.0 > h.0 && a.1 >= h.1 && a.2 <= h.2 && a.3 <= h.3,
            "{f}: {a:?} is not a trim of the holder frame {h:?}"
        );
        assert_eq!(a.2 == h.2, keep_right, "{f}: right side {a:?} vs {h:?}");
        assert_eq!(
            auto.frame.analysed_frac,
            Some(holder.frame.crop_frac),
            "{f}: analysed area"
        );
        assert_eq!(auto.info.density_lo, holder.info.density_lo, "{f}");
        assert_eq!(auto.info.density_hi, holder.info.density_hi, "{f}");
        assert_eq!(auto.info.auto_gamma, holder.info.auto_gamma, "{f}");
        let job = Job {
            frame: Some(auto.frame.clone()),
            ..Job::default()
        };
        let again = negative::convert(&p, &ConvertOptions::default(), &job).unwrap();
        assert_eq!(again.crop_px, a, "{f}: reused crop");
        assert_eq!(again.info.density_lo, holder.info.density_lo, "{f}: reused");
        assert_eq!(again.info.density_hi, holder.info.density_hi, "{f}: reused");
    }
}

#[test]
fn a_holder_trim_never_extends_or_takes_most_of_the_frame() {
    use negative::edgeframe::trim_within;
    let holder = [0.2, 0.2, 0.6, 0.8];
    // the edges' frame takes in blank film to the right: only the left border goes
    assert_eq!(
        trim_within([0.22, 0.19, 0.85, 0.81], holder),
        Some([0.22, 0.2, 0.6, 0.8])
    );
    // nothing to trim
    assert_eq!(trim_within([0.1, 0.1, 0.9, 0.9], holder), None);
    // a frame inside the picture: too much of the holder frame would go
    assert_eq!(trim_within([0.3, 0.3, 0.5, 0.6], holder), None);
}
