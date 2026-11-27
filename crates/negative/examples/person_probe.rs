//! Person evidence per rotation on cached grey frames (orient_eval's PGMs): person_probe PGM...
use negative::orient::Gray;
use negative::person::{PersonModel, person_scores};

fn main() {
    let m = PersonModel::shared().expect("assets/models/yolox_nano.onnx");
    for f in std::env::args().skip(1) {
        let g = Gray::from_pgm(&std::fs::read(&f).unwrap()).unwrap();
        let t = std::time::Instant::now();
        let s = person_scores(m, &g);
        println!(
            "{}",
            serde_json::json!({"file": f, "scores": s, "ms": t.elapsed().as_millis()})
        );
    }
}
