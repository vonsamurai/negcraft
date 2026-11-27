//! Edge-print (auto flip) evidence per file, as `convert` with `flip: auto` reads it (default crop).
//! Inputs are read only.
//!
//! cargo run --release --example edgeprint_probe -- FILE...

use negative::{ConvertOptions, FlipMode, Job};
use std::path::Path;

fn main() {
    let o = ConvertOptions {
        flip: FlipMode::Auto,
        ..Default::default()
    };
    for f in std::env::args().skip(1) {
        let t = std::time::Instant::now();
        let (_, c) = match negative::convert::prepare(Path::new(&f), &o, &Job::default()) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("{f}: {e}");
                continue;
            }
        };
        let e = c.edge_print;
        println!(
            "{}",
            serde_json::json!({"file": f, "sprocket": c.sprocket.status, "holes": c.sprocket.holes, "ms": t.elapsed().as_millis(),
                "edge_print": e, "verdict": e.as_ref().and_then(|e| e.verdict(negative::edgeprint::MIN_VOTES))})
        );
    }
}
