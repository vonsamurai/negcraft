//! Scene text read in frames as converted (unflipped, unrotated): scene_probe NEF...
use negative::orient::Gray;
use negative::{ConvertOptions, FlipMode, Job};
use std::path::Path;

fn main() {
    let o = ConvertOptions {
        auto_rotate: false,
        flip: FlipMode::Off,
        ..ConvertOptions::default()
    };
    let (Some(det), Some(rec)) = (
        negative::ocr::TextDetector::shared(),
        negative::ocr::TextModel::shared(),
    ) else {
        eprintln!("models missing");
        return;
    };
    for f in std::env::args().skip(1) {
        let Ok(c) = negative::convert(Path::new(&f), &o, &Job::default()) else {
            continue;
        };
        let size = std::env::var("SIZE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(960);
        let g = Gray::from_positive(&c.positive, size);
        let t = std::time::Instant::now();
        let words = negative::ocr::scene_words(det, rec, &g);
        let w: Vec<_> = words
            .iter()
            .filter(|w| {
                w.conf
                    >= if std::env::var_os("ALL").is_some() {
                        0.3
                    } else {
                        0.6
                    }
                    && (std::env::var_os("ALL").is_some() || w.text.len() >= 3)
            })
            .map(|w| serde_json::json!([w.way, w.text, (w.conf * 100.0).round() / 100.0, w.b]))
            .collect();
        if let Some(dir) = std::env::var_os("BANDS") {
            // each box's band as a PGM (debugging)
            let stem = Path::new(&f)
                .file_stem()
                .unwrap()
                .to_string_lossy()
                .to_string();
            let save = |name: String, px: Vec<u8>, w: usize, h: usize| {
                let mut out = format!("P5 {w} {h} 255\n").into_bytes();
                out.extend(px);
                let _ = std::fs::write(Path::new(&dir).join(name), out);
            };
            save(format!("{stem}.pgm"), g.px.clone(), g.w, g.h);
            for (k, b) in det.boxes(&g).iter().enumerate() {
                eprintln!("{stem} box {k}: {b:?}");
                let (band, w, h) = b.band(&g);
                save(
                    format!("{stem}_{k}.pgm"),
                    band.iter().map(|v| *v as u8).collect(),
                    w,
                    h,
                );
            }
        }
        let r = negative::ocr::scene_readings(det, rec, &g);
        println!(
            "{}",
            serde_json::json!({"file": f, "boxes": det.boxes_tiled(&g).len(), "words": w, "scene": r, "verdict": negative::ocr::mirrored(&r), "ms": t.elapsed().as_millis()})
        );
    }
}
