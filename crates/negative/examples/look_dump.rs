//! Look-matching support: for one NEF write (half resolution, box-filtered)
//! `<out>_dl.npy` (luma log density vs the film base, f32), `<out>_pos.npy` (current default positive,
//! luma, f32 0..1) and `<out>_info.json` (frame + invert info).
//! `cargo run --release -p negative --example look_dump -- IN.NEF OUT_PREFIX`
use negative::npy::{NpyData, write};
use negative::{EPS, luma};
use std::path::Path;

fn half(w: usize, h: usize, v: &[f32]) -> (usize, usize, Vec<f32>) {
    let (hw, hh) = (w / 2, h / 2);
    let mut o = vec![0f32; hw * hh];
    for y in 0..hh {
        for x in 0..hw {
            let i = 2 * y * w + 2 * x;
            o[y * hw + x] = 0.25 * (v[i] + v[i + 1] + v[i + w] + v[i + w + 1]);
        }
    }
    (hw, hh, o)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let (inp, out) = (Path::new(&a[1]), &a[2]);
    let c = negative::convert_file(inp, &negative::ConvertOptions::default(), None, None)?;
    let lin = negative::raw::Negative::open(inp)?.linear_full()?;
    let (x0, y0, x1, y1) = c.crop_px;
    let crop = lin.into_crop(x0, y0, x1 - x0, y1 - y0);
    let b = c.info.film_base_rgb.map(|v| v as f32);
    let dl: Vec<f32> = crop
        .data
        .iter()
        .map(|p| luma([0, 1, 2].map(|k| (b[k] / p[k].max(EPS)).log10())))
        .collect();
    let (w, h, d2) = half(crop.width, crop.height, &dl);
    write(
        Path::new(&format!("{out}_dl.npy")),
        &[h, w],
        &NpyData::F32(d2),
    )?;
    let pl: Vec<f32> = c.positive.data.iter().map(|p| luma(*p)).collect();
    let (w, h, p2) = half(c.positive.width, c.positive.height, &pl);
    write(
        Path::new(&format!("{out}_pos.npy")),
        &[h, w],
        &NpyData::F32(p2),
    )?;
    std::fs::write(
        format!("{out}_info.json"),
        serde_json::to_string_pretty(
            &serde_json::json!({"frame": c.frame, "info": c.info, "crop_px": c.crop_px}),
        )?,
    )?;
    Ok(())
}
