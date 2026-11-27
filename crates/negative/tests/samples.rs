//! Crops of two public colour sample raws. They are third-party files and not in the repo (the ARW
//! is non-commercial): point `$NEGCRAFT_SAMPLES` at a folder that holds them (see the README). Each
//! test skips, and passes with a note, when the variable is unset or its file is absent.
//! - Kirstenbosch CR2: the holder crop kept a dark strip of rebate on the left and cut the right.
//! - Autumn Superia ARW: the frame crop kept the sprocket rebate at the top and bottom.

use negative::{ConvertOptions, Converted, Job};
use std::path::Path;

fn convert(rel: &str) -> Option<Converted> {
    let Some(dir) = std::env::var_os("NEGCRAFT_SAMPLES") else {
        eprintln!("skipped: NEGCRAFT_SAMPLES not set ({rel})");
        return None;
    };
    let p = Path::new(&dir).join(rel);
    if !p.exists() {
        eprintln!("skipped: {} not found", p.display());
        return None;
    }
    let o = ConvertOptions {
        max_width: 900,
        ..Default::default()
    };
    Some(negative::convert(&p, &o, &Job::default()).unwrap())
}

/// Share of near-black pixels (the rebate renders black) in the outer `band` of one side.
fn dark_share(c: &Converted, side: usize, band: f64) -> f64 {
    let img = &c.positive;
    let (w, h) = (img.width, img.height);
    let (bw, bh) = (((w as f64) * band) as usize, ((h as f64) * band) as usize);
    let inside = |x: usize, y: usize| match side {
        0 => x < bw,
        1 => y < bh,
        2 => x >= w - bw,
        _ => y >= h - bh,
    };
    let (mut n, mut d) = (0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            if inside(x, y) {
                n += 1;
                if negative::luma(img.data[y * w + x]) < 0.04 {
                    d += 1;
                }
            }
        }
    }
    d as f64 / n.max(1) as f64
}

#[test]
fn kirstenbosch_holder_crop_has_no_rebate_strip() {
    let Some(c) = convert("kirstenbosch-cr2/Kirstenbosch_Neg_35.CR2") else {
        return;
    };
    assert_eq!(c.detector, "holder");
    let f = c.frame.crop_frac;
    // the image runs from ~0.14 to ~0.95 of the width
    assert!(f[0] > 0.13 && f[2] > 0.92, "{f:?}");
    let left = dark_share(&c, 0, 0.02);
    assert!(left < 0.05, "left edge {left:.3} black");
}

#[test]
fn autumn_frame_crop_has_no_sprocket_rebate() {
    let Some(c) = convert("autumn-superia400-arw/7C_DSC09874.arw") else {
        return;
    };
    assert_eq!(c.detector, "frame");
    let f = c.frame.crop_frac;
    assert!(f[1] > 0.12 && f[3] < 0.90, "{f:?}");
    for side in [1, 3] {
        let d = dark_share(&c, side, 0.02);
        assert!(d < 0.05, "side {side}: {d:.3} black");
    }
}
