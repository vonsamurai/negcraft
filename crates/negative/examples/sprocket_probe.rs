//! Sprocket-hole backlight on a scan: sprocket_probe IN...
use negative::source::{InputGamma, SourceSetting};
use std::path::Path;

fn main() {
    for a in std::env::args().skip(1) {
        let l =
            negative::source::load(Path::new(&a), SourceSetting::Auto, InputGamma::Auto).unwrap();
        let t = std::time::Instant::now();
        let s = negative::sprocket::measure(&l.image);
        let ms = t.elapsed().as_millis();
        println!(
            "{a} ({}x{}, {ms} ms)\n  {}",
            l.image.width,
            l.image.height,
            serde_json::to_string(&s).unwrap()
        );
    }
}
