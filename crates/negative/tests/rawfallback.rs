//! The LGPL fallback raw decoder (rawler, feature `lgpl-raw`, O8): Fuji compressed RAF goes through
//! it; every raw lightcraft-raw reads (NEF, CR2, ARW) does not. The sample raws are not in the repo
//! (third-party files, see the README): point `$NEGCRAFT_SAMPLES` at a folder that holds them. Each
//! test skips, and passes with a note, when the variable is unset or its file is absent.

use negative::source::{self, InputGamma, SourceSetting};
use std::path::Path;

/// `$NEGCRAFT_SAMPLES/<rel>` when the variable is set and the file is there.
fn sample(rel: &str) -> Option<String> {
    let Some(dir) = std::env::var_os("NEGCRAFT_SAMPLES") else {
        eprintln!("NEGCRAFT_SAMPLES not set: {rel} skipped");
        return None;
    };
    let p = Path::new(&dir).join(rel);
    if !p.is_file() {
        eprintln!("{} missing: skipped", p.display());
        return None;
    }
    Some(p.to_string_lossy().into_owned())
}

fn raf() -> Option<String> {
    sample("ultramax400-raf/UltraMax400_PenF_55.raf")
}

#[cfg(feature = "lgpl-raw")]
#[test]
fn fuji_compressed_raf_goes_through_the_fallback() {
    let Some(raf) = raf() else {
        return;
    };
    let raf = raf.as_str();
    let l = source::load(Path::new(raf), SourceSetting::Auto, InputGamma::Auto).unwrap();
    assert_eq!(l.kind, source::SourceKind::CameraRaw);
    assert_eq!(l.linearised_by, "camera raw (rawler)");
    assert!(
        l.camera.as_deref().is_some_and(|c| c.contains("Fuji")),
        "{:?}",
        l.camera
    );
    assert!(l.image.width > 5000 && l.image.height > 3000);
    // an orange-masked colour negative in linear camera RGB: red over green over blue, not clipped
    let n = l.image.data.len() as f64;
    let mean = [0, 1, 2].map(|c| l.image.data.iter().map(|p| p[c] as f64).sum::<f64>() / n);
    assert!(
        mean[0] > mean[1] && mean[1] > mean[2] && mean[0] < 0.9,
        "{mean:?}"
    );
    // and it converts to a colour positive with tone in it
    let c = negative::convert(Path::new(raf), &Default::default(), &Default::default()).unwrap();
    let n = c.positive.data.len() as f64;
    let m = [0, 1, 2].map(|k| c.positive.data.iter().map(|p| p[k] as f64).sum::<f64>() / n);
    assert!(m.iter().all(|v| (0.1..0.9).contains(v)), "{m:?}");
    // the setting must still agree with the file: a RAF is not a TIFF/JPEG scan
    assert!(source::load(Path::new(raf), SourceSetting::TiffJpeg, InputGamma::Auto).is_err());
}

#[cfg(not(feature = "lgpl-raw"))]
#[test]
fn fuji_compressed_raf_is_unrecognised_without_the_fallback() {
    let Some(raf) = raf() else {
        return;
    };
    let raf = raf.as_str();
    let e = source::load(Path::new(raf), SourceSetting::Auto, InputGamma::Auto)
        .err()
        .expect("no fallback built in");
    assert_eq!(e.to_string(), "unrecognised input format");
}

#[test]
fn raws_lightcraft_reads_never_use_the_fallback() {
    // `$NEGCRAFT_SAMPLE_NEF` (optional): any Nikon NEF of your own, by absolute path
    let nef = std::env::var("NEGCRAFT_SAMPLE_NEF")
        .ok()
        .filter(|p| Path::new(p).is_file());
    let files = [
        "kirstenbosch-cr2/Kirstenbosch_Neg_35.CR2",
        "autumn-superia400-arw/7C_DSC09874.arw",
    ]
    .into_iter()
    .filter_map(sample)
    .chain(nef);
    for f in files {
        let f = f.as_str();
        let l = source::load(Path::new(f), SourceSetting::Auto, InputGamma::Auto).unwrap();
        assert_eq!(l.linearised_by, "camera raw", "{f}");
        assert!(l.negative.is_some(), "{f}: decoded by lightcraft-raw");
        // bit for bit the lightcraft camera-raw path
        let direct = negative::raw::Negative::open(Path::new(f))
            .unwrap()
            .linear_full()
            .unwrap();
        assert!(l.image.data == direct.data, "{f}");
    }
}

#[cfg(feature = "lgpl-raw")]
#[test]
fn to_dng_round_trips_through_the_scanner_dng_path() {
    // O9: `negcraft to-dng` hands RAF to programs that must not link rawler, as a LinearRaw DNG
    let Some(raf) = raf() else {
        return;
    };
    let raf = raf.as_str();
    let bytes = std::fs::read(raf).unwrap();
    assert!(source::needs_fallback(&bytes));
    let direct = negative::rawfallback::decode(&bytes).unwrap();
    let dng = negative::rawfallback::to_dng(&bytes).unwrap();
    // lightcraft-raw reads it itself: no fallback, the scanner-DNG path
    assert!(!source::needs_fallback(&dng));
    let l = source::load_bytes(&dng, SourceSetting::Auto, InputGamma::Auto).unwrap();
    assert_eq!(l.kind, source::SourceKind::ScannerDng);
    assert_eq!(
        (l.image.width, l.image.height),
        (direct.image.width, direct.image.height)
    );
    // the same linear values, to 16-bit precision
    let max = l
        .image
        .data
        .iter()
        .zip(&direct.image.data)
        .flat_map(|(a, b)| (0..3).map(move |c| (a[c] - b[c]).abs()))
        .fold(0f32, f32::max);
    assert!(max <= 0.6 / 65535.0, "max |d| {max}");
    // the tags: neutral as shot (the data are balanced), our software name, camera, orientation
    let raw = lightcraft_raw::decode(&dng).unwrap();
    assert_eq!(raw.color.as_shot_neutral, Some([1.0; 3]));
    assert!(raw.color.color_matrix[0].is_some());
    assert_eq!(raw.metadata.software.as_deref(), Some("NegCraft"));
    assert_eq!(raw.metadata.make.as_deref(), Some("Fujifilm"));
    assert_eq!(raw.metadata.iso, Some(160));
    assert_eq!(raw.orientation.to_exif(), direct.orientation);
    // and it converts as the RAF does (same crop and film base)
    let a = negative::convert(Path::new(raf), &Default::default(), &Default::default()).unwrap();
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp/rawfallback");
    std::fs::create_dir_all(&p).unwrap();
    let p = p.join("raf.dng");
    std::fs::write(&p, &dng).unwrap();
    let b = negative::convert(&p, &Default::default(), &Default::default()).unwrap();
    assert_eq!(a.crop_px, b.crop_px);
    for c in 0..3 {
        assert!((a.info.film_base_rgb[c] - b.info.film_base_rgb[c]).abs() < 1e-3);
    }
}
