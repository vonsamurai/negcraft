//! Debug: write the Rust positive (u16) and the scan crop (f32) of one NEF as .npy.
//! `cargo run --release -p negative --example dump_positive -- IN.NEF OUT_PREFIX`
use negative::npy::{NpyData, write};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let (inp, out) = (Path::new(&a[1]), &a[2]);
    let c = negative::convert_file(inp, &negative::ConvertOptions::default(), None, None)?;
    let p = &c.positive;
    let u: Vec<u16> = p
        .data
        .iter()
        .flat_map(|q| q.map(negative::output::to_u16))
        .collect();
    write(
        Path::new(&format!("{out}_pos.npy")),
        &[p.height, p.width, 3],
        &NpyData::U16(u),
    )?;
    let lin = negative::raw::Negative::open(inp)?.linear_full()?;
    let (x0, y0, x1, y1) = c.crop_px;
    let crop = lin.into_crop(x0, y0, x1 - x0, y1 - y0);
    let f: Vec<f32> = crop.data.iter().flatten().copied().collect();
    write(
        Path::new(&format!("{out}_lin.npy")),
        &[crop.height, crop.width, 3],
        &NpyData::F32(f),
    )?;
    println!("{}", serde_json::to_string(&c.info)?);
    Ok(())
}
