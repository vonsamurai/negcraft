//! The linear scan as the crop detectors see it, as a 16-bit PGM of luma at 1/F size:
//! scan_dump F OUT_DIR IN...
use negative::source::{InputGamma, SourceSetting};
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let k: usize = a[1].parse().unwrap();
    let out = Path::new(&a[2]);
    for f in &a[3..] {
        let p = Path::new(f);
        let l = negative::source::load(p, SourceSetting::Auto, InputGamma::Auto).unwrap();
        let im = &l.image;
        let (w, h) = (im.width / k, im.height / k);
        let mut buf = format!("P5\n{w} {h}\n65535\n").into_bytes();
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0f32;
                for yy in 0..k {
                    for xx in 0..k {
                        acc += negative::luma(im.data[(y * k + yy) * im.width + x * k + xx]);
                    }
                }
                let v = (acc / (k * k) as f32).clamp(0.0, 1.0) * 65535.0;
                buf.extend_from_slice(&(v.round() as u16).to_be_bytes());
            }
        }
        let stem = p.file_stem().unwrap().to_string_lossy();
        std::fs::write(out.join(format!("{stem}.pgm")), buf).unwrap();
    }
}
