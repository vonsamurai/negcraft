//! Load a 640×640 ONNX model as auto rotate's up cue does and report errors: model_check ONNX...
fn main() {
    for f in std::env::args().skip(1) {
        match negative::upright::load(std::path::Path::new(&f), [1, 3, 640, 640]) {
            Ok(_) => println!("{f}: loaded"),
            Err(e) => println!("{f}: {e:?}"),
        }
    }
}
