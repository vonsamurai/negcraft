//! People per rotation and fit on a frame as converted and mirrored: people_mirror_probe NEF...
use negative::orient::Gray;
use negative::person::{FITS, PersonModel, people_by_rotation};
use negative::{ConvertOptions, FlipMode, Job};
use std::path::Path;

fn main() {
    let m = PersonModel::shared().expect("assets/models/yolox_nano.onnx");
    let o = ConvertOptions {
        auto_rotate: false,
        flip: FlipMode::Off,
        ..ConvertOptions::default()
    };
    for f in std::env::args().skip(1) {
        let c = negative::convert(Path::new(&f), &o, &Job::default()).unwrap();
        let g = Gray::from_positive(&c.positive, 960);
        for (name, g) in [("as is", g.clone()), ("mirrored", g.mirror())] {
            for fit in FITS {
                println!("{f} {name} fit {fit}: {:?}", people_by_rotation(m, &g, fit));
            }
            println!(
                "{f} {name}: {:?}",
                negative::orient::people_decision_stable(m, &g).0
            );
        }
    }
}
