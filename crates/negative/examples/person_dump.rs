//! People found at each rotation of grey frames (PGM), at each input fit, and the people
//! decision: person_dump PGM...
use negative::orient::{Gray, people_decision_stable};
use negative::person::{FITS, PersonModel, people_by_rotation};

fn main() {
    let m = PersonModel::shared().expect("assets/models/yolox_nano.onnx");
    for f in std::env::args().skip(1) {
        let g = Gray::from_pgm(&std::fs::read(&f).unwrap()).unwrap();
        let fits: Vec<_> = FITS
            .iter()
            .map(|fit| people_by_rotation(m, &g, *fit))
            .collect();
        let (d, _) = people_decision_stable(m, &g);
        println!(
            "{}",
            serde_json::json!({"file": f, "w": g.w, "h": g.h, "fits": fits, "decision": d})
        );
    }
}
