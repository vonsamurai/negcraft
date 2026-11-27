//! Up evidence (faces' landmarks, bodies' keypoints) on frames as converted, unflipped and
//! unrotated: upright_probe NEF...
use negative::orient::Gray;
use negative::{ConvertOptions, FlipMode, Job};
use std::path::Path;

fn main() {
    let o = ConvertOptions {
        auto_rotate: false,
        flip: FlipMode::Off,
        ..ConvertOptions::default()
    };
    for f in std::env::args().skip(1) {
        let c = match negative::convert(Path::new(&f), &o, &Job::default()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("{f}: {e}");
                continue;
            }
        };
        let g = Gray::from_positive(&c.positive, 960);
        let t = std::time::Instant::now();
        let u = negative::upright::up(&g);
        println!(
            "{}",
            serde_json::json!({
                "file": f,
                "votes": u.as_ref().map(|u| u.votes),
                "faces": u.as_ref().map(|u| u.faces),
                "bodies": u.as_ref().map(|u| u.bodies),
                "decision": u.as_ref().and_then(|u| u.decision()),
                "ms": t.elapsed().as_millis(),
            })
        );
    }
}
