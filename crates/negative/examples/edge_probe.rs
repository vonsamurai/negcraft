//! The frame found from its edges (D72) on scans: edge_probe IN...
use negative::source::{InputGamma, SourceSetting};
use std::path::Path;

fn main() {
    for f in std::env::args().skip(1) {
        let l =
            negative::source::load(Path::new(&f), SourceSetting::Auto, InputGamma::Auto).unwrap();
        println!("{f} {:?}", negative::edgeframe::frame_by_edges(&l.image));
    }
}
