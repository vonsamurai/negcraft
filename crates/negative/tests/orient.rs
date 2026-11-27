//! Auto rotate (D58) and auto flip (D59) on generated scans: rotation conventions, the roll
//! tie-break, edge print read the right way and mirrored, and the fallbacks.

use negative::edgeprint::{self, EdgePrint, draw_char};
use negative::orient::{self, Gray, Orientation};
use negative::output::{CopyFormat, PositiveCopy, rotate_ccw, save_positive};
use negative::{ConvertOptions, CropMode, FlipMode, Job, Rgb32f};
use std::path::{Path, PathBuf};

/// A frame of the author's test roll, `$NEGCRAFT_FILM_DIR/<name>.NEF`: tests that need one skip
/// without it (an empty path when the variable is unset).
fn film_frame(name: &str) -> PathBuf {
    std::env::var_os("NEGCRAFT_FILM_DIR").map_or_else(PathBuf::new, |d| {
        PathBuf::from(d).join(format!("{name}.NEF"))
    })
}

fn dir() -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp/orient");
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

#[test]
fn grey_rotation_matches_the_output_rotation() {
    let img = Rgb32f::from_fn(7, 4, |x, y| [(x * 4 + y) as f32 / 40.0; 3]);
    for k in [0, 90, 180, 270] {
        let a = Gray::from_positive(&rotate_ccw(&img, k), 64);
        let b = Gray::from_positive(&img, 64).rotate_ccw(k);
        assert_eq!((a.w, a.h, &a.px), (b.w, b.h, &b.px), "{k}");
    }
    let g = Gray::from_positive(&img, 64);
    assert_eq!(Gray::from_pgm(&g.to_pgm()).unwrap().px, g.px);
}

fn o(rot: u32, conf: f64, cue: &str, scores: [f64; 4]) -> Orientation {
    Orientation {
        rotate_ccw: rot,
        confidence: conf,
        cue: cue.into(),
        scores,
        faces: 0,
    }
}

#[test]
fn the_roll_majority_breaks_ties_but_not_faces() {
    let roll = vec![
        o(90, 0.9, "faces", [0.0, 9.0, 0.0, 0.0]),
        o(90, 0.8, "faces", [0.0, 7.0, 0.0, 0.0]),
        o(90, 1.0, "faces", [0.0, 12.0, 0.0, 0.0]),
        o(270, 0.7, "faces", [0.0, 0.0, 0.0, 6.0]),
        o(0, 0.2, "sky", [0.1, 0.0, -0.1, 0.0]),
    ];
    assert_eq!(orient::roll_majority(&roll), Some(90));
    // no confident majority: no tie-break
    assert_eq!(orient::roll_majority(&roll[3..]), None);
    // a frame with no evidence for the majority's rotation keeps its own
    assert_eq!(orient::with_roll_prior(&roll[4], Some(90)), roll[4]);
    let none = o(0, 0.0, "sky", [0.0; 4]);
    assert_eq!(orient::with_roll_prior(&none, Some(90)), none);
    // a tie between rotations the frame has evidence for goes the roll's way
    let tie = o(270, 0.0, "faces", [0.0, 6.0, 0.0, 6.0]);
    let d = orient::with_roll_prior(&tie, Some(90));
    assert_eq!((d.rotate_ccw, d.cue.as_str()), (90, "roll"));
    let close = o(0, 0.1, "sky", [0.3, 0.25, -0.2, -0.3]);
    assert_eq!(orient::with_roll_prior(&close, Some(90)).rotate_ccw, 90);
    // a weak face at another rotation is evidence against it
    let weak = o(180, 0.3, "faces", [0.0, 0.0, 2.0, 0.0]);
    assert_eq!(orient::with_roll_prior(&weak, Some(90)), weak);
    // confident frames keep their own decision
    assert_eq!(orient::with_roll_prior(&roll[3], Some(90)).rotate_ccw, 270);
}

/// A colour-negative strip (as `croptargets.rs`) with edge print between the top hole row and the
/// film edge: `text` drawn with our stroke letters, mirrored or not.
fn strip_with_print(text: &str, mirrored: bool) -> Rgb32f {
    const MM: f32 = 14.0;
    let (w, h) = (1500usize, 570usize);
    let film = (40.0f32, 40.0 + 35.0 * MM);
    let base = [0.8f32, 0.45, 0.25];
    let light = [0.95f32, 0.93, 0.9];
    let rows = [
        (film.0 + 2.0 * MM, film.0 + 4.79 * MM),
        (film.1 - 4.79 * MM, film.1 - 2.0 * MM),
    ];
    // characters 1.4 mm tall, 1.0 mm wide, 0.4 mm apart, centred in the top edge strip
    let (ch, cw, gap) = (
        (1.4 * MM) as usize,
        (1.0 * MM) as usize,
        (0.4 * MM) as usize,
    );
    let y0 = (film.0 + 0.3 * MM) as usize;
    let mut ink = vec![0f32; w * h];
    let mut x = 60usize;
    for _ in 0..4 {
        for c in text.chars() {
            if c != ' ' {
                let g = draw_char(c, cw, ch, 0.24);
                for gy in 0..ch {
                    for gx in 0..cw {
                        ink[(y0 + gy) * w + x + gx] = g[gy * cw + gx];
                    }
                }
            }
            x += cw + gap;
        }
        x += 4 * cw;
    }
    if mirrored {
        // mirrored: the whole line, letters and order
        for y in 0..h {
            ink[y * w..(y + 1) * w].reverse();
        }
    }
    let (img0, img1) = (film.0 + 5.5 * MM, film.0 + 29.5 * MM);
    Rgb32f::from_fn(w, h, |x, y| {
        let (xf, yf) = (x as f32, y as f32);
        if yf < film.0 || yf >= film.1 {
            return [0.002; 3];
        }
        let hole = rows.iter().any(|&(a, b)| yf >= a && yf < b)
            && (xf / (4.75 * MM)).fract() * 4.75 < 1.98;
        if hole {
            return light;
        }
        // edge print is exposed film: denser than the base
        let d0 = 0.9 * ink[y * w + x];
        let k = ((x / 23) * 7 + (y / 19) * 3) % 9;
        let d = if yf >= img0 && yf < img1 && (60..1440).contains(&x) {
            [
                0.4 + 0.15 * (k % 3) as f32,
                0.5 + 0.12 * ((k / 3) % 3) as f32,
                0.6 + 0.1 * (k % 4) as f32,
            ]
        } else {
            [d0; 3]
        };
        [0, 1, 2].map(|c| base[c] * 10f32.powf(-d[c]))
    })
}

fn read_print(img: &Rgb32f) -> EdgePrint {
    let s = negative::sprocket::measure(img);
    edgeprint::read(img, s.holes().expect("holes"), true)
}

#[test]
fn edge_print_tells_a_mirrored_scan() {
    let text = "FP4R7 2L5J";
    let right = read_print(&strip_with_print(text, false));
    let mirrored = read_print(&strip_with_print(text, true));
    assert_eq!(
        right.verdict(edgeprint::STRONG_VOTES),
        Some(false),
        "{right:?}"
    );
    assert_eq!(
        mirrored.verdict(edgeprint::STRONG_VOTES),
        Some(true),
        "{mirrored:?}"
    );
    // a roll adds the frames' votes up
    assert_eq!(
        edgeprint::roll_verdict(&[mirrored.clone(), mirrored]),
        Some(true)
    );
}

/// `img` turned a quarter clockwise (`cw`) or anticlockwise: a rotation, which keeps handedness.
fn quarter_turn(img: &Rgb32f, cw: bool) -> Rgb32f {
    let (w, h) = (img.width, img.height);
    Rgb32f::from_fn(h, w, |x, y| {
        let (sx, sy) = if cw { (y, h - 1 - x) } else { (w - 1 - y, x) };
        img.data[sy * w + sx]
    })
}

#[test]
fn edge_print_on_a_vertical_strip_keeps_its_handedness() {
    // vertical bands were read transposed (a mirror), so a correct
    // strip turned a quarter read mirrored
    let text = "FP4R7 2L5J";
    for cw in [true, false] {
        let right = read_print(&quarter_turn(&strip_with_print(text, false), cw));
        let mirrored = read_print(&quarter_turn(&strip_with_print(text, true), cw));
        assert_eq!(
            right.verdict(edgeprint::STRONG_VOTES),
            Some(false),
            "cw {cw}: {right:?}"
        );
        assert_eq!(
            mirrored.verdict(edgeprint::STRONG_VOTES),
            Some(true),
            "cw {cw}: {mirrored:?}"
        );
        if negative::ocr::TextModel::shared().is_some() {
            assert_eq!(right.text_verdict(), Some(false), "cw {cw}: {right:?}");
            assert_eq!(mirrored.text_verdict(), Some(true), "cw {cw}: {mirrored:?}");
        }
    }
    // a holder scan's rebate, turned: glyphs and the text beside the photo
    let (img, photo, base) = holder_scan(true);
    for cw in [true, false] {
        let turned = quarter_turn(&img, cw);
        // [l, t, r, b] of the turned photo
        let p = if cw {
            [1.0 - photo[3], photo[0], 1.0 - photo[1], photo[2]]
        } else {
            [photo[1], 1.0 - photo[2], photo[3], 1.0 - photo[0]]
        };
        let e = edgeprint::read_rebate(&turned, p, false, true, Some(base));
        assert_eq!(
            e.verdict(edgeprint::MIN_VOTES),
            Some(true),
            "cw {cw}: {e:?}"
        );
        if negative::ocr::TextModel::shared().is_some() {
            assert_ne!(e.text_verdict(), Some(false), "cw {cw}: {e:?}");
        }
    }
}

/// A holder scan without holes (1500 x 600, photo [0.1, 0.25, 0.9, 0.75]): mirrored characters
/// drawn either in a rebate band above the photo (`rebate`) or as scene texture inside the photo's
/// top edge, where there is no rebate (the holder meets the photo).
fn holder_scan(rebate: bool) -> (Rgb32f, [f64; 4], [f64; 3]) {
    let (w, h) = (1500usize, 600usize);
    let photo = [0.1, 0.25, 0.9, 0.75];
    let base = [0.8f32, 0.45, 0.25];
    let (ch, cw, gap) = (18usize, 13usize, 6usize);
    let y0 = if rebate { 95 } else { 158 };
    let mut ink = vec![0f32; w * h];
    let mut x = 170usize;
    while x + 10 * (cw + gap) < 1330 {
        for c in "FP4R7 2L5J".chars() {
            if c != ' ' {
                let g = draw_char(c, cw, ch, 0.24);
                for gy in 0..ch {
                    for gx in 0..cw {
                        ink[(y0 + gy) * w + x + gx] = g[gy * cw + gx];
                    }
                }
            }
            x += cw + gap;
        }
        x += 3 * cw;
    }
    for y in 0..h {
        ink[y * w..(y + 1) * w].reverse();
    }
    let img = Rgb32f::from_fn(w, h, |x, y| {
        let inside = (150..1350).contains(&x) && (150..450).contains(&y);
        let film = (150..1350).contains(&x) && (60..540).contains(&y);
        let d0 = 0.9 * ink[y * w + x];
        if inside {
            // scene: grey with a darker texture, the characters in it
            let k = ((x / 23) * 7 + (y / 19) * 3) % 9;
            let v = 0.2 + 0.02 * k as f32;
            return [v * 10f32.powf(-d0); 3];
        }
        if rebate && film {
            return [0, 1, 2].map(|c| base[c] * 10f32.powf(-d0));
        }
        [0.002; 3]
    });
    (img, photo, base.map(|v| v as f64))
}

#[test]
fn rebate_edge_print_is_read_only_in_the_rebate() {
    // scene texture at the photo's edge once voted a frame into a false flip
    let (img, photo, base) = holder_scan(false);
    let e = edgeprint::read_rebate(&img, photo, true, true, Some(base));
    assert_eq!(e.votes, 0, "{e:?}");
    assert_eq!(e.verdict(edgeprint::MIN_VOTES), None);
    // the same print in a rebate band (film base above the photo) is read
    let (img, photo, base) = holder_scan(true);
    let e = edgeprint::read_rebate(&img, photo, true, true, Some(base));
    assert_eq!(e.verdict(edgeprint::MIN_VOTES), Some(true), "{e:?}");
    // without a measured base nothing is established: abstain
    assert_eq!(
        edgeprint::read_rebate(&img, photo, true, true, None).votes,
        0
    );
}

#[test]
fn flip_auto_mirrors_and_flags_frames_without_edge_print() {
    let p = write(&strip_with_print("FP4R7 2L5J", true), "mirrored.tif");
    let opts = |flip| ConvertOptions {
        flip,
        crop: CropMode::Sprockets,
        ..Default::default()
    };
    let off = negative::convert(&p, &opts(FlipMode::Off), &Job::default()).unwrap();
    let auto = negative::convert(&p, &opts(FlipMode::Auto), &Job::default()).unwrap();
    assert!(auto.flipped && !off.flipped);
    let w = off.positive.width;
    for y in [0, off.positive.height / 2] {
        let a: Vec<_> = off.positive.data[y * w..(y + 1) * w].iter().rev().collect();
        let b: Vec<_> = auto.positive.data[y * w..(y + 1) * w].iter().collect();
        assert_eq!(a, b);
    }
    // the roll's verdict decides unless the frame's own evidence is strong
    let job = Job {
        roll_flip: Some(false),
        ..Default::default()
    };
    let c = negative::convert(&p, &opts(FlipMode::Auto), &job).unwrap();
    assert!(c.flipped, "strong own evidence overrides the roll");
    // no edge print at all: not flipped, flagged
    let plain = Rgb32f::from_fn(600, 400, |x, y| {
        let k = ((x / 13) * 7 + (y / 11) * 3) % 9;
        [0.3 + 0.05 * k as f32, 0.2, 0.1]
    });
    let p = write(&plain, "plain.tif");
    let c = negative::convert(&p, &opts(FlipMode::Auto), &Job::default()).unwrap();
    assert!(!c.flipped);
    assert!(c.warnings.iter().any(|w| w.code == "flip_unknown"));
    // its strip's verdict (the frames read on either side of it, D82) is applied to it
    let job = Job {
        roll_flip: Some(true),
        ..Default::default()
    };
    let c = negative::convert(&p, &opts(FlipMode::Auto), &job).unwrap();
    assert!(c.flipped);
}

#[test]
fn clean_bold_mirrored_print_flips_dsc_0250() {
    // DSC_0250 shows a large, clean mirrored "ILFORD HP5 P" along the top rebate and
    // was not flipped (7 glyphs, 0 votes): the templates' strokes lay on their boxes' edges so bold
    // letters matched the wrong ones, and a mirrored F tied with a turned L. Skipped when absent.
    let p = &film_frame("DSC_0250");
    if !p.is_file() {
        eprintln!("DSC_0250 missing: skipped");
        return;
    }
    let o = ConvertOptions {
        flip: FlipMode::Auto,
        ..Default::default()
    };
    let c = negative::convert(p, &o, &Job::default()).unwrap();
    let e = c.edge_print.clone().unwrap();
    assert!(e.votes >= edgeprint::MIN_VOTES && e.correct == 0.0, "{e:?}");
    assert!(c.flipped, "{e:?}");
}

#[test]
fn a_flipped_frame_is_turned_as_its_unflipped_one_dsc_0279() {
    // once DSC_0279 was flipped its people cue failed (the strongest person found on the
    // mirrored frame scored under PEOPLE_STRONG) and it came out sideways. The orientation is read
    // on the frame as scanned, then mirrored with it. Skipped when absent.
    let p = &film_frame("DSC_0279");
    if !p.is_file() || negative::person::PersonModel::shared().is_none() {
        eprintln!("DSC_0279 or the person model missing: skipped");
        return;
    }
    let at = |flip| {
        let o = ConvertOptions {
            auto_rotate: true,
            flip,
            ..Default::default()
        };
        negative::convert(p, &o, &Job::default()).unwrap()
    };
    let (plain, flipped) = (at(FlipMode::Off), at(FlipMode::On));
    let (a, b) = (plain.orientation.unwrap(), flipped.orientation.unwrap());
    assert!(a.confident(), "{a:?}");
    assert_eq!(a.rotate_ccw, 90, "{a:?}");
    assert_eq!(b.rotate_ccw, 270, "{b:?}");
    assert_eq!(b.confidence, a.confidence);
    assert_eq!(
        (plain.info.rotation, flipped.info.rotation),
        (90, 270),
        "applied rotations"
    );
}

#[test]
fn auto_rotate_leaves_an_uncertain_frame_and_says_so() {
    // no faces, no clear scene cue: left as it is, flagged
    let img = Rgb32f::from_fn(600, 400, |x, y| {
        let k = ((x / 13) * 7 + (y / 11) * 3) % 9;
        [0.3 + 0.05 * k as f32, 0.25, 0.2]
    });
    let p = write(&img, "noface.tif");
    let o = ConvertOptions {
        auto_rotate: true,
        crop: CropMode::None,
        ..Default::default()
    };
    let c = negative::convert(&p, &o, &Job::default()).unwrap();
    let d = c.orientation.unwrap();
    assert!(!d.confident(), "{d:?}");
    assert_eq!((c.positive.width, c.positive.height), (600, 400));
    assert_eq!(c.info.rotation, 0);
    assert!(c.warnings.iter().any(|w| w.code == "orientation_uncertain"));
    // a roll majority alone never turns it: not without the opt-in, and
    // not with it either when the frame has no evidence for that rotation
    let job = Job {
        roll_rotate: Some(90),
        ..Default::default()
    };
    let c = negative::convert(&p, &o, &job).unwrap();
    assert_eq!((c.positive.width, c.positive.height), (600, 400));
    assert_ne!(c.orientation.as_ref().unwrap().cue, "roll");
    let opted = ConvertOptions {
        roll_prior: true,
        ..o.clone()
    };
    let c = negative::convert(&p, &opted, &job).unwrap();
    let s = d.scores;
    let (top, mine) = (s.iter().cloned().fold(f64::MIN, f64::max), s[1]);
    if top > 0.0 && mine > 0.0 && mine >= 0.5 * top {
        assert_eq!(c.orientation.unwrap().cue, "roll");
    } else {
        assert_eq!((c.positive.width, c.positive.height), (600, 400), "{s:?}");
    }
}

#[test]
fn auto_rotate_survives_a_narrow_strip() {
    // a side shorter than the downscale factor read past the buffer
    let g = Gray {
        w: 3,
        h: 1000,
        px: (0..3000).map(|i| (i % 251) as u8).collect(),
    };
    let s = g.downscale(256);
    assert_eq!((s.w, s.h), (1, 250));
    // the one column averages the three pixels it covers, not f * f of them
    assert_eq!(s.px[0] as u32, (0..12u32).sum::<u32>() / 12);
    let img = Rgb32f::from_fn(64, 20000, |x, y| [((x + y) % 97) as f32 / 120.0; 3]);
    let p = write(&img, "narrow.tif");
    let o = ConvertOptions {
        auto_rotate: true,
        crop: CropMode::None,
        ..Default::default()
    };
    let c = negative::convert(&p, &o, &Job::default()).unwrap();
    assert!(c.orientation.is_some());
}

#[test]
fn are_bure_boke_preset_parses_and_renders_black_and_white() {
    let o = ConvertOptions::preset("are-bure-boke").expect("built-in preset");
    assert_eq!(o.color_model, negative::color::ColorModel::Bw);
    // a colour negative comes out neutral, with crushed blacks and some white
    let base = [0.85f32, 0.45, 0.25];
    let img = Rgb32f::from_fn(400, 300, |x, y| {
        let k = ((x / 9) * 7 + (y / 7) * 3) % 11;
        let d = [
            0.2 + 0.1 * k as f32,
            0.3 + 0.08 * ((k * 3) % 11) as f32,
            0.4 + 0.06 * ((k * 5) % 11) as f32,
        ];
        [0, 1, 2].map(|c| base[c] * 10f32.powf(-d[c]))
    });
    let p = write(&img, "are_bure_boke.tif");
    let c = negative::convert(
        &p,
        &ConvertOptions {
            crop: CropMode::None,
            ..o
        },
        &Job::default(),
    )
    .unwrap();
    assert!(c.info.is_bw);
    assert!(c.positive.data.iter().all(|p| p[0] == p[1] && p[1] == p[2]));
    let n = c.positive.data.len() as f32;
    let luma = |p: &[f32; 3]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
    let black = c.positive.data.iter().filter(|p| luma(p) < 0.03).count() as f32 / n;
    assert!(black > 0.05, "crushed blacks: {black}");
}

#[test]
fn people_decide_a_portrait_frame_only_on_clear_evidence() {
    use negative::orient::people_decision;
    let d = |p: [&[f32]; 4]| people_decision(&p.map(|v| v.to_vec()));
    // people seen on the portrait axis, one way up, one of them clearly: turned (D70)
    assert_eq!(d([&[], &[0.41], &[], &[0.87]]).map(|d| d.0), Some(270));
    assert_eq!(d([&[], &[0.92], &[0.43], &[]]).map(|d| d.0), Some(90));
    assert!(d([&[], &[], &[], &[0.87]]).unwrap().1 >= orient::MIN_CONFIDENCE);
    // both ways up about equally (people turn up upside down too): not decided
    assert_eq!(d([&[], &[0.66], &[], &[0.93]]), None);
    // landscape-axis people, or too little evidence: not decided
    assert_eq!(d([&[0.9, 0.88], &[], &[0.7], &[]]), None);
    assert_eq!(d([&[0.75], &[0.57], &[], &[0.9]]), None);
    assert_eq!(d([&[], &[], &[], &[0.4]]), None);
    // D71: one weak person decides nothing (DSC_0248 in the fork: one person, 0.54, on blank film),
    // nor do several weak ones
    assert_eq!(d([&[], &[], &[], &[0.54]]), None);
    assert_eq!(d([&[], &[], &[], &[0.6, 0.55, 0.5]]), None);
    // people under the floor do not count against the axis either
    assert_eq!(d([&[0.44], &[], &[], &[0.8]]).map(|d| d.0), Some(270));
}

#[test]
fn people_on_blank_film_are_not_counted() {
    // D71: a flat area (blank film, fog, holder) holds no person (a guard: the texture check drops
    // any box there, whatever the network says)
    let Some(m) = negative::person::PersonModel::shared() else {
        eprintln!("person model missing: skipped");
        return;
    };
    let flat = orient::Gray {
        w: 640,
        h: 960,
        px: vec![200; 640 * 960],
    };
    for fit in negative::person::FITS {
        assert!(m.people_at(&flat, fit).is_empty());
    }
}

#[test]
fn the_people_decision_does_not_depend_on_the_render_size() {
    // D71: the fork detects on its own 960 px render, the CLI on the full-size positive; DSC_0279's
    // people said 90 on one and nothing on the other. The frame is area-fitted to the network and
    // must hold at both input fits, so renders of one frame at different sizes decide alike.
    let f = &film_frame("DSC_0228");
    let Some(m) = negative::person::PersonModel::shared() else {
        eprintln!("person model missing: skipped");
        return;
    };
    if !f.is_file() {
        eprintln!("DSC_0228 missing: skipped");
        return;
    }
    let c = negative::convert(f, &ConvertOptions::default(), &Job::default()).unwrap();
    let mut seen = vec![];
    for long in [1600, 960, 700, 500] {
        let g = orient::Gray::from_positive(&c.positive, long);
        seen.push(orient::people_decision_stable(m, &g).0.map(|d| d.0));
    }
    assert!(seen.iter().all(|s| *s == Some(270)), "{seen:?}");
}

#[test]
fn a_sideways_frame_with_people_but_no_frontal_face_is_turned() {
    // An earlier failure: people but no frontal face, left sideways; DSC_0228 (truth 270 on the
    // verified ground truth) was left at 0 before D69; since D83 people's landmarks and keypoints
    // turn it ("up"), the people at each rotation (D69) when those are missing
    let f = &film_frame("DSC_0228");
    if !f.is_file() || negative::person::PersonModel::shared().is_none() {
        eprintln!("DSC_0228 or the person model missing: skipped");
        return;
    }
    let o = ConvertOptions {
        auto_rotate: true,
        ..Default::default()
    };
    let c = negative::convert(f, &o, &Job::default()).unwrap();
    let d = c.orientation.unwrap();
    let cue = if negative::upright::faces_model().is_some() {
        "up"
    } else {
        "people"
    };
    assert_eq!((d.rotate_ccw, d.cue.as_str()), (270, cue), "{d:?}");
    assert_eq!(c.info.rotation, 270);
}

#[test]
fn text_words_are_capitals_and_digits_read_clearly() {
    use negative::ocr::{mirrored, score};
    let w = |s: &str, p: f32| s.chars().map(|c| (c, p)).collect::<Vec<_>>();
    // "ILFORD HP5P" at 0.9: 6 + 4 characters
    assert!((score(&w("ILFORD HP5P", 0.9)) - 9.0).abs() < 1e-4);
    // lower-case look-alikes of a turned, mirrored print break the words up
    assert_eq!(score(&w("ItOKD Hb2 b", 0.9)), 3.0 * 0.9);
    // a weak reading counts for nothing, one character neither
    assert_eq!(score(&w("2019", 0.6)), 0.0);
    assert_eq!(score(&w("A 2", 0.99)), 0.0);
    // mirrored only when clearly better: more than twice the other side plus 3
    assert_eq!(mirrored(&[1.3, 4.3, 19.7, 0.0]), Some(true));
    assert_eq!(mirrored(&[20.1, 0.0, 3.6, 4.8]), Some(false));
    assert_eq!(mirrored(&[6.3, 0.0, 2.5, 1.0]), None);
    assert_eq!(mirrored(&[0.0; 4]), None);
}

#[test]
fn a_strip_decides_for_its_unreadable_frames_only_between_agreeing_neighbours() {
    use edgeprint::strip_verdicts;
    let (h, v) = (true, false);
    let f = |d: Option<bool>| Some((h, d));
    // the gaps between two frames read mirrored take it; the frames that read keep their own
    let s = strip_verdicts(&[f(Some(true)), f(None), f(None), f(Some(true))]);
    assert_eq!(s, vec![None, Some(true), Some(true), None]);
    // neighbours that disagree (a strip boundary): nothing
    let s = strip_verdicts(&[f(Some(true)), f(None), f(Some(false))]);
    assert_eq!(s, vec![None; 3]);
    // only one side read (the folder's ends): nothing
    let s = strip_verdicts(&[f(None), f(Some(true)), f(None)]);
    assert_eq!(s, vec![None; 3]);
    // more than a strip apart: there is room for a strip of its own between them
    let mut long = vec![f(Some(false))];
    long.extend(std::iter::repeat_n(f(None), 6));
    long.push(f(Some(false)));
    assert_eq!(strip_verdicts(&long), vec![None; 8]);
    // an axis change or a frame not read ends the strip
    let s = strip_verdicts(&[
        Some((h, Some(true))),
        Some((v, None)),
        Some((h, Some(true))),
        None,
        Some((h, None)),
        Some((h, Some(true))),
    ]);
    assert_eq!(s, vec![None; 6]);
}

#[test]
fn a_strip_continues_only_through_one_sitting() {
    // three holder scans along one axis on different days, read
    // [mirrored, unknown, mirrored], flipped the middle one
    use edgeprint::{SITTING_GAP, StripFrame, continuous_strip_verdicts, strip_verdicts};
    const DAY: i64 = 86_400;
    let f = |taken: Option<i64>, own: Option<bool>| {
        Some(StripFrame {
            horizontal: true,
            taken,
            own,
        })
    };
    let days = [
        f(Some(0), Some(true)),
        f(Some(DAY), None),
        f(Some(2 * DAY), Some(true)),
    ];
    assert_eq!(continuous_strip_verdicts(&days), vec![None; 3]);
    // without times (the axis-only vote) they were one strip
    assert_eq!(
        strip_verdicts(&days.map(|f| f.map(|f| (f.horizontal, f.own)))),
        vec![None, Some(true), None]
    );
    // one sitting: the frames between take their neighbours' decision (frames 0274–0279 of the test roll, one
    // strip in a holder in four minutes, its holes clipped, out of view and in view in turn)
    let one = [
        f(Some(0), Some(true)),
        f(Some(26), None),
        f(Some(52), None),
        f(Some(70), None),
        f(Some(84), None),
        f(Some(176), Some(true)),
    ];
    let mut want = vec![Some(true); 6];
    (want[0], want[5]) = (None, None);
    assert_eq!(continuous_strip_verdicts(&one), want);
    // a pause longer than a sitting or a missing time ends the strip
    for mid in [f(Some(26 + SITTING_GAP + 1), None), f(None, None)] {
        let s = continuous_strip_verdicts(&[one[0], mid, one[5]]);
        assert_eq!(s, vec![None; 3], "{mid:?}");
    }
    // an axis change still ends it
    let mut turned = one;
    turned[5] = turned[5].map(|f| StripFrame {
        horizontal: false,
        ..f
    });
    assert_eq!(continuous_strip_verdicts(&turned), vec![None; 6]);
}

#[test]
fn a_holder_sitting_decides_only_on_agreeing_readers() {
    use edgeprint::{SITTING_GAP, Sitting, sitting_verdicts};
    let f = |t: i64, own: Option<bool>| {
        Some(Sitting {
            holder: true,
            taken: Some(t),
            own,
        })
    };
    // two frames read mirrored, none the other way: the frames between them take it, however far
    // apart in scan order
    let s = sitting_verdicts(&[
        f(0, None),
        f(20, Some(true)),
        f(40, None),
        f(60, None),
        f(80, None),
        f(100, None),
        f(120, None),
        f(140, None),
        f(160, Some(true)),
    ]);
    let mut want = vec![Some(true); 9];
    (want[1], want[8]) = (None, None);
    assert_eq!(s, want);
    // beyond the readers only up to a strip's length (a sitting can hold more than one roll)
    let mut far: Vec<_> = (0..12).map(|k| f(20 * k, None)).collect();
    far[0] = f(0, Some(false));
    far[1] = f(20, Some(false));
    let s = sitting_verdicts(&far);
    let mut want = vec![None; 12];
    for w in &mut want[2..=7] {
        *w = Some(false);
    }
    assert_eq!(s, want);
    // one reader is not enough
    assert_eq!(
        sitting_verdicts(&[f(0, Some(true)), f(20, None)]),
        vec![None; 2]
    );
    // one dissenting reader and the sitting decides nothing
    let s = sitting_verdicts(&[
        f(0, Some(true)),
        f(20, None),
        f(40, Some(true)),
        f(60, Some(false)),
    ]);
    assert_eq!(s, vec![None; 4]);
    // a long pause, a frame with holes, an unread frame or a missing time ends the sitting
    let gap = SITTING_GAP + 1;
    let s = sitting_verdicts(&[f(0, Some(true)), f(20, Some(true)), f(20 + gap, None)]);
    assert_eq!(s, vec![None; 3]);
    let holes = Some(Sitting {
        holder: false,
        taken: Some(40),
        own: None,
    });
    let s = sitting_verdicts(&[f(0, Some(true)), f(20, Some(true)), holes, f(60, None)]);
    assert_eq!(s, vec![None; 4]);
    let s = sitting_verdicts(&[f(0, Some(true)), f(20, Some(true)), None, f(60, None)]);
    assert_eq!(s, vec![None; 4]);
    let untimed = Some(Sitting {
        holder: true,
        taken: None,
        own: None,
    });
    let s = sitting_verdicts(&[f(0, Some(true)), f(20, Some(true)), untimed]);
    assert_eq!(s, vec![None; 3]);
}

#[test]
fn scene_words_count_only_dictionary_words_of_four_letters() {
    use negative::ocr::scene_letters;
    let dict: std::collections::HashSet<String> = ["READ", "VOILA", "FILE", "CONGRATS"]
        .iter()
        .map(|w| w.to_string())
        .collect();
    assert_eq!(scene_letters("READ", &dict), 4);
    assert_eq!(scene_letters("File", &dict), 4);
    // look-alikes of mirrored or turned text, short reads and digits do not count
    assert_eq!(scene_letters("SEWD", &dict), 0);
    assert_eq!(scene_letters("NGR", &dict), 0);
    assert_eq!(scene_letters("2019", &dict), 0);
    // a run of two words on a sign, the second in capitals
    assert_eq!(scene_letters("EtVOILA", &dict), 5);
}

#[test]
fn text_boxes_on_one_line_join_into_one() {
    use negative::ocr::{TextBox, lines};
    let b = |x: f32, y: f32| TextBox {
        centre: [x, y],
        dir: [1.0, 0.0],
        len: 40.0,
        thick: 30.0,
    };
    // three letters a small gap apart along a slant, and one far off the line
    let j = lines(&[b(0.0, 0.0), b(50.0, -10.0), b(100.0, -20.0), b(50.0, 200.0)]);
    assert_eq!(j.len(), 1, "{j:?}");
    let l = j[0];
    assert!(
        (l.centre[0] - 50.0).abs() < 1.0 && (l.centre[1] + 10.0).abs() < 1.0,
        "{l:?}"
    );
    assert!(l.len > 140.0 && l.len < 150.0, "{l:?}");
    assert!(l.dir[0] > 0.97 && l.dir[1] < -0.15, "{l:?}");
    // much thinner or far apart: not one line
    let thin = TextBox {
        thick: 10.0,
        ..b(50.0, 0.0)
    };
    assert!(lines(&[b(0.0, 0.0), thin]).is_empty());
    assert!(lines(&[b(0.0, 0.0), b(100.0, 0.0)]).is_empty());
}

#[test]
fn words_in_the_picture_tell_a_mirrored_holder_frame_dsc_0135() {
    // D84 (skipped without the frame or the models): a holder frame without edge print in view,
    // its "READ" sign reads mirrored ("SEWD" turned: not a word)
    if negative::ocr::TextDetector::shared().is_none() || negative::ocr::words().is_none() {
        eprintln!("text models missing: skipped");
        return;
    }
    let p = &film_frame("DSC_0135");
    if !p.is_file() {
        eprintln!("DSC_0135 missing: skipped");
        return;
    }
    let o = ConvertOptions {
        flip: FlipMode::Auto,
        ..Default::default()
    };
    let c = negative::convert(p, &o, &Job::default()).unwrap();
    let e = c.edge_print.unwrap();
    assert_eq!(e.own_verdict(), Some(true), "{e:?}");
    assert!(c.flipped);
    // an empty frame has no text boxes (no panic)
    let det = negative::ocr::TextDetector::shared().unwrap();
    let empty = Gray {
        w: 0,
        h: 1,
        px: vec![],
    };
    assert!(det.boxes_tiled(&empty).is_empty());
    // the reading is reused, not repeated, when given
    let job = Job {
        scene: Some([9.0, 0.0, 0.0, 0.0]),
        ..Default::default()
    };
    let c = negative::convert(p, &o, &job).unwrap();
    assert!(!c.flipped);
}

#[test]
fn people_say_up_by_a_clear_share_and_quarter_turns_need_more() {
    use negative::upright::{QUARTER_WEIGHT, Up};
    let up = |votes| Up {
        votes,
        faces: 1,
        bodies: 1,
    };
    assert_eq!(up([1.8, 0.0, 0.0, 0.0]).decision(), Some((0, 1.0)));
    // a quarter turn needs QUARTER_WEIGHT (DSC_0258: a person lying down, 2.60)
    assert_eq!(up([0.0, 0.0, 0.0, 2.6]).decision(), None);
    assert_eq!(
        up([0.0, 0.0, 0.0, QUARTER_WEIGHT]).decision().map(|d| d.0),
        Some(270)
    );
    // under 75 % of the weight: no decision
    assert_eq!(up([2.0, 0.0, 1.0, 0.0]).decision(), None);
    assert_eq!(up([0.5, 0.0, 0.0, 0.0]).decision(), None);
}

#[test]
fn edge_print_reads_as_text_on_the_test_roll() {
    // D82 (skipped without the frames or the text model): DSC_0250's "ILFORD HP5 P", "25A", "26"
    // read mirrored; DSC_0239's same print reads the right way round
    if negative::ocr::TextModel::shared().is_none() {
        eprintln!("text model missing: skipped");
        return;
    }
    for (f, mirrored) in [("DSC_0250", true), ("DSC_0239", false)] {
        let p = film_frame(f);
        if !p.is_file() {
            eprintln!("{f} missing: skipped");
            continue;
        }
        let o = ConvertOptions {
            flip: FlipMode::Auto,
            ..Default::default()
        };
        let c = negative::convert(&p, &o, &Job::default()).unwrap();
        let e = c.edge_print.unwrap();
        assert_eq!(e.text_verdict(), Some(mirrored), "{f}: {e:?}");
        assert_eq!(c.flipped, mirrored, "{f}");
    }
}

#[test]
fn people_turn_sideways_frames_upright_on_the_test_roll() {
    // D83 (skipped without the frames or the models): DSC_0290 and DSC_0288 stand up at 270
    // degrees from a face's landmarks and a body's keypoints; DSC_0283 is upright as scanned
    if negative::upright::faces_model().is_none() || negative::upright::keypoints_model().is_none()
    {
        eprintln!("models missing: skipped");
        return;
    }
    for (f, rot) in [("DSC_0290", 270), ("DSC_0288", 270), ("DSC_0283", 0)] {
        let p = film_frame(f);
        if !p.is_file() {
            eprintln!("{f} missing: skipped");
            continue;
        }
        let o = ConvertOptions {
            auto_rotate: true,
            flip: FlipMode::Off,
            ..Default::default()
        };
        let c = negative::convert(&p, &o, &Job::default()).unwrap();
        let d = c.orientation.unwrap();
        assert_eq!((d.cue.as_str(), d.rotate_ccw), ("up", rot), "{f}: {d:?}");
        assert!(d.confident(), "{f}: {d:?}");
    }
}

#[test]
fn the_models_present_keep_their_output_contracts() {
    // a model is used only when its outputs keep the shapes read: the
    // real ones must, or their cues are silently off
    let dir = negative::ocr::TextModel::default_path();
    let dir = dir.parent().unwrap();
    let has = |f: &str| dir.join(f).is_file();
    if has("en_PP-OCRv4_mobile_rec.onnx") {
        let r = negative::ocr::TextModel::load(&negative::ocr::TextModel::default_path());
        assert!(r.is_ok(), "{:?}", r.err());
        assert!(negative::ocr::TextModel::shared().is_some());
    }
    if has("PP-OCRv4_mobile_det.onnx") {
        assert!(negative::ocr::TextDetector::shared().is_some());
    }
    if has("face_detection_yunet_2023mar.onnx") {
        assert!(negative::upright::faces_model().is_some());
    }
    if has("rtmpose-t_body7_256x192.onnx") {
        assert!(negative::upright::keypoints_model().is_some());
    }
    if has("yolox_nano.onnx") {
        assert!(negative::person::PersonModel::shared().is_some());
    }
}

#[test]
fn a_scene_word_counts_at_its_own_letters_confidence() {
    // "READ" read at 0.10 after a long prefix read at 0.99 took the
    // run's mean (0.842) and scored 3.37, enough to flip a frame alone
    use negative::ocr::{SceneWord, scene_word_readings};
    let dict: std::collections::HashSet<String> = ["READ".to_string()].into();
    let text = "abcdefghijklmnopqrstREAD";
    let probs: Vec<f32> = text
        .chars()
        .enumerate()
        .map(|(i, _)| if i < 20 { 0.99 } else { 0.10 })
        .collect();
    let w = |probs: Vec<f32>| SceneWord {
        way: 2,
        dark: true,
        text: text.into(),
        conf: probs.iter().sum::<f32>() / probs.len() as f32,
        probs,
        b: [0; 4],
    };
    assert_eq!(scene_word_readings(&[w(probs.clone())], &dict), [0.0; 4]);
    // read clearly, the same piece counts at its own letters' confidence
    let clear: Vec<f32> = probs.iter().map(|_| 0.9).collect();
    let r = scene_word_readings(&[w(clear)], &dict);
    assert!((r[2] - 3.6).abs() < 1e-4, "{r:?}");
}

#[test]
fn faces_tell_up_without_the_person_detector() {
    // with YOLOX missing the face landmarks were skipped too; DSC_0130
    // (one face, weight 1.86) then went to sky, uncertain
    if negative::upright::faces_model().is_none() {
        eprintln!("face model missing: skipped");
        return;
    }
    let p = &film_frame("DSC_0130");
    if !p.is_file() {
        eprintln!("DSC_0130 missing: skipped");
        return;
    }
    let o = ConvertOptions {
        auto_rotate: false,
        flip: FlipMode::Off,
        ..Default::default()
    };
    let c = negative::convert(p, &o, &Job::default()).unwrap();
    let g = Gray::from_positive(&c.positive, 960);
    // neither the person detector nor the older face model: YuNet's landmarks still decide
    let d = orient::detect_gray_with(&g, None, None);
    assert_eq!((d.rotate_ccw, d.cue.as_str()), (0, "up"), "{d:?}");
    assert!(d.confident(), "{d:?}");
    assert_eq!(d.faces, 1, "{d:?}");
    // with the older face model and no person detector, the landmarks come first as with both
    let d = orient::detect_gray_with(&g, orient::FaceModel::shared(), None);
    assert_eq!((d.rotate_ccw, d.cue.as_str()), (0, "up"), "{d:?}");
}
