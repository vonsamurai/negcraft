//! Convert one file with default options plus `key=value` overrides, write a positive copy.
//! `cargo run --release -p negative --example convert_one -- IN OUT.(jpg|tif) [key=value ...]`
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let mut o = negative::ConvertOptions::default();
    for kv in &a[3..] {
        let (k, v) = kv.split_once('=').ok_or("expected key=value")?;
        negative::settings::set_field(&mut o, k, v)?;
    }
    let c = negative::convert(Path::new(&a[1]), &o, &Default::default())?;
    let out = Path::new(&a[2]);
    let mut pc = negative::output::PositiveCopy::default();
    if out.extension().is_some_and(|e| e == "tif") {
        pc.format = negative::output::CopyFormat::Tiff;
    }
    negative::output::save_positive(&c.positive, out, &pc, None)?;
    eprintln!(
        "{} {:?} detector={} crop={:?} base={:?} ({}) bw={} lo={:?} hi={:?}",
        a[1],
        c.source,
        c.detector,
        c.crop_px,
        c.info.film_base_rgb,
        c.info.base_source,
        c.info.is_bw,
        c.info.density_lo,
        c.info.density_hi
    );
    Ok(())
}
