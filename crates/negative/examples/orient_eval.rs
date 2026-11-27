//! Auto-rotate evaluation helper: converts each file (default options), saves a grey copy (long side
//! 960, PGM) and prints the orientation evidence as JSON lines. Inputs are read only.
//!
//! cargo run --release --example orient_eval -- OUT_DIR FILE...

use negative::orient::{FaceModel, Gray, detect_gray};
use negative::{ConvertOptions, Job};
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = Path::new(&args[0]);
    std::fs::create_dir_all(out).unwrap();
    let model = FaceModel::shared();
    eprintln!("face model: {}", model.is_some());
    for f in &args[1..] {
        let p = Path::new(f);
        let stem = p.file_stem().unwrap().to_string_lossy().to_string();
        let pgm = out.join(format!("{stem}.pgm"));
        let g = match std::fs::read(&pgm).ok().and_then(|b| Gray::from_pgm(&b)) {
            Some(g) => g,
            None => {
                let c = match negative::convert(p, &ConvertOptions::default(), &Job::default()) {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!("{stem}: {e}");
                        continue;
                    }
                };
                let g = Gray::from_positive(&c.positive, 960);
                std::fs::write(&pgm, g.to_pgm()).unwrap();
                g
            }
        };
        let t = std::time::Instant::now();
        let o = detect_gray(&g, model);
        println!(
            "{}",
            serde_json::json!({"frame": stem, "w": g.w, "h": g.h, "ms": t.elapsed().as_millis(), "orientation": o})
        );
    }
}
