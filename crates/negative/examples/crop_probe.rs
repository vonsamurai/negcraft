//! Film-base ring trim on the auto crop: crop_probe IN (set NEGCRAFT_DEBUG_CROP for details)
use negative::source::{InputGamma, SourceSetting};
use negative::{ConvertOptions, Job};
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let p = Path::new(&a[1]);
    let c = negative::convert(p, &ConvertOptions::default(), &Job::default()).unwrap();
    let l = negative::source::load(p, SourceSetting::Auto, InputGamma::Auto).unwrap();
    let base = c.frame.film_base_rgb.unwrap_or(c.info.film_base_rgb);
    let (cf, moved) =
        negative::autocrop::trim_to_base_ring(&l.image, c.frame.crop_frac, Some(base));
    println!(
        "{} {:?} {:?} -> {:?} {:?}",
        c.detector, base, c.frame.crop_frac, cf, moved
    );
}
