//! Decode check for arbitrary raws: what lightcraft-raw reads, whether `negative` accepts the file, and
//! a quick-look JPEG of the white-balanced camera RGB (gamma 2.2, no inversion) plus the default
//! positive when conversion works. `cargo run --release -p negative --example decode_check -- OUT_DIR RAW...`
use negative::output::save_jpeg;
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let out = Path::new(&a[1]);
    for p in &a[2..] {
        let path = Path::new(p);
        let stem = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                println!("{stem}: read error {e}");
                continue;
            }
        };
        print!("{stem}: probe {:?}", lightcraft_raw::probe(&bytes));
        let t0 = std::time::Instant::now();
        match lightcraft_raw::decode(&bytes) {
            Err(e) => println!(" | decode FAILED: {e}"),
            Ok(raw) => {
                let t = lightcraft_raw::color::camera_transform(
                    &raw,
                    lightcraft_raw::color::as_shot_white_xy(&raw),
                );
                println!(
                    " | decoded {}x{} cpp {} cfa {:?} bits {} black {:.0} white {:?} active {:?} wb {:?} matrix {} opcodes [{},{},{}] orient {:?} ({:.2}s)",
                    raw.width,
                    raw.height,
                    raw.cpp,
                    raw.cfa.as_ref().map(|c| c.name()),
                    raw.bits,
                    raw.black.mean(),
                    raw.white,
                    (
                        raw.active_area.x,
                        raw.active_area.y,
                        raw.active_area.width,
                        raw.active_area.height
                    ),
                    t.wb,
                    if t.matrix_is_fallback {
                        "fallback"
                    } else {
                        "file"
                    },
                    raw.opcodes.list1.len(),
                    raw.opcodes.list2.len(),
                    raw.opcodes.list3.len(),
                    raw.orientation,
                    t0.elapsed().as_secs_f64()
                );
                if let Ok(Some(mut img)) = raw.develop_binned(4, 1.0) {
                    let mx = img
                        .data
                        .iter()
                        .flat_map(|p| p.iter().copied())
                        .fold(0f32, f32::max)
                        .max(1e-6);
                    img.data.iter_mut().for_each(|p| {
                        *p = [0, 1, 2].map(|c| {
                            ((p[c] * t.wb[c]) / (mx * t.wb[c].max(1.0)))
                                .clamp(0.0, 1.0)
                                .powf(1.0 / 2.2)
                        })
                    });
                    let _ = save_jpeg(&img, &out.join(format!("{stem}_camera.jpg")), 0);
                }
                match negative::convert_file(path, &negative::ConvertOptions::default(), None, None)
                {
                    Ok(c) => {
                        let r =
                            save_jpeg(&c.positive, &out.join(format!("{stem}_positive.jpg")), 1200);
                        println!(
                            "   negative: OK frame conf {:.2} full_bleed {} bw {} base {:?} chroma_ratio {:.3} (positive written: {})",
                            c.frame.confidence,
                            c.frame.is_full_bleed,
                            c.info.is_bw,
                            c.info.film_base_rgb.map(|v| (v * 1e4).round() / 1e4),
                            c.info.chroma_ratio,
                            r.is_ok()
                        );
                    }
                    Err(e) => println!("   negative: FAILED {e}"),
                }
            }
        }
    }
}
