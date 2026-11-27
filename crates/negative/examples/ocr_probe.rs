//! The text recogniser on edge-print bands: ocr_probe [MODEL]; loads the model and reports errors.
use negative::ocr::TextModel;
use std::path::PathBuf;

fn main() {
    let p = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(TextModel::default_path);
    match TextModel::load(&p) {
        Ok(_) => println!("{p:?}: loaded"),
        Err(e) => println!("{p:?}: {e:?}"),
    }
}
