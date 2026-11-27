//! Median linear RGB of full-resolution boxes of a scan: hole_sample FILE x0 y0 x1 y1 [...]
use negative::source::{InputGamma, SourceSetting};
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let l =
        negative::source::load(Path::new(&a[0]), SourceSetting::Auto, InputGamma::Auto).unwrap();
    for r in a[1..].chunks(4) {
        let v: Vec<usize> = r.iter().map(|s| s.parse().unwrap()).collect();
        let mut ch: [Vec<f32>; 3] = [vec![], vec![], vec![]];
        for y in v[1]..v[3] {
            for x in v[0]..v[2] {
                let p = l.image.data[y * l.image.width + x];
                for c in 0..3 {
                    ch[c].push(p[c]);
                }
            }
        }
        let med = ch.map(|mut c| {
            c.sort_by(f32::total_cmp);
            c[c.len() / 2]
        });
        println!("{v:?}: median {med:?}");
    }
}
