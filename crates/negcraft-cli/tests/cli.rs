//! End-to-end: the `negcraft` binary on generated scans (no external data). A folder with a good
//! synthetic negative, a blank frame and a corrupt file converts the good ones, reports the bad one
//! and exits 2; roll analysis, settings and captions work through the CLI.

use negative::Rgb32f;
use negative::output::{CopyFormat, PositiveCopy, save_positive};
use std::path::{Path, PathBuf};
use std::process::Command;

fn dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/test-tmp/cli")
        .join(name);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Orange-masked rebate around an image area of coloured, textured patches (a "scan" of a negative).
fn synthetic_negative(w: usize, h: usize) -> Rgb32f {
    let base = [0.85f32, 0.45, 0.25];
    Rgb32f::from_fn(w, h, |x, y| {
        let (bx, by) = (w / 10, h / 10);
        if x < bx || y < by || x >= w - bx || y >= h - by {
            return base;
        }
        let k = ((x / 23) * 7 + (y / 17) * 3) % 9;
        let dens = [
            0.3 + 0.12 * (k % 3) as f32,
            0.4 + 0.1 * ((k / 3) % 3) as f32,
            0.5 + 0.08 * (k % 4) as f32,
        ];
        let n = ((x * 31 + y * 17) % 7) as f32 * 0.002;
        [0, 1, 2].map(|c| base[c] * 10f32.powf(-dens[c]) + n)
    })
}

fn tiff16(p: &Path, img: &Rgb32f) {
    let c = PositiveCopy {
        format: CopyFormat::Tiff,
        bits: 16,
        ..Default::default()
    };
    save_positive(img, p, &c, None).unwrap();
}

fn negcraft(args: &[&str], home: &Path) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_negcraft"))
        .args(args)
        .env("NEGCRAFT_HOME", home)
        .output()
        .unwrap()
}

#[test]
fn batch_survives_blank_and_corrupt_frames() {
    let d = dir("batch");
    let inp = d.join("in");
    std::fs::create_dir_all(&inp).unwrap();
    tiff16(&inp.join("a_good.tif"), &synthetic_negative(300, 200));
    tiff16(
        &inp.join("b_blank.tif"),
        &Rgb32f::from_fn(300, 200, |_, _| [0.5; 3]),
    );
    std::fs::write(inp.join("c_corrupt.nef"), b"not a raw file").unwrap();
    let out = d.join("out");
    let json = d.join("out.json");
    let o = negcraft(
        &[
            "convert",
            inp.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "--force",
            "--json",
            json.to_str().unwrap(),
        ],
        &d.join("home"),
    );
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(2), "{err}");
    assert!(
        out.join("a_good.jpg").exists() && out.join("b_blank.jpg").exists(),
        "{err}"
    );
    assert!(err.contains("c_corrupt: FAILED"), "{err}");
    let recs: serde_json::Value = serde_json::from_slice(&std::fs::read(&json).unwrap()).unwrap();
    let recs = recs.as_array().unwrap();
    assert_eq!(recs.len(), 2);
    let good = &recs[0];
    assert_eq!(good["source"], "tiff");
    assert_eq!(good["is_bw"], false, "orange base is colour film");
    assert_eq!(recs[1]["blank"], true);
}

#[test]
fn roll_settings_and_caption_commands() {
    let d = dir("roll");
    let home = d.join("home");
    let inp = d.join("in");
    std::fs::create_dir_all(&inp).unwrap();
    for i in 0..3 {
        tiff16(
            &inp.join(format!("f{i}.tif")),
            &synthetic_negative(240 + 20 * i, 160),
        );
    }
    let out = d.join("out");
    let o = negcraft(
        &[
            "convert",
            inp.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "--force",
            "--roll-analysis",
            "--roll-name",
            "test roll",
            "--roll-mode",
            "darkroom",
            "--format",
            "tiff",
            "--bits",
            "8",
            "--colorspace",
            "adobergb",
            "--xmp",
        ],
        &home,
    );
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(out.join("f0.tif").exists() && out.join("f0.xmp").exists());
    let xmp = std::fs::read_to_string(out.join("f0.xmp")).unwrap();
    assert!(xmp.contains("negfilm:imageStatus=\"Converted\""));
    let l = negcraft(&["roll", "list"], &home);
    assert!(String::from_utf8_lossy(&l.stdout).contains("user/test roll\t3 frame(s)"));
    // settings copy / paste keep unselected fields
    let master = d.join("master.json");
    let target = d.join("target.json");
    std::fs::write(&master, r#"{"temp": 25, "glow": 30}"#).unwrap();
    std::fs::write(&target, r#"{"glow": -5}"#).unwrap();
    assert!(
        negcraft(
            &[
                "settings",
                "copy",
                master.to_str().unwrap(),
                "--groups",
                "wb"
            ],
            &home
        )
        .status
        .success()
    );
    assert!(
        negcraft(&["settings", "paste", target.to_str().unwrap()], &home)
            .status
            .success()
    );
    let t: serde_json::Value = serde_json::from_slice(&std::fs::read(&target).unwrap()).unwrap();
    assert_eq!(
        (t["temp"].as_f64(), t["glow"].as_f64()),
        (Some(25.0), Some(-5.0))
    );
    // caption
    let meta = d.join("meta.json");
    std::fs::write(
        &meta,
        r#"{"film_stock": "Ilford HP5 Plus", "film_iso": 400, "shot_iso": 1600, "push_pull": 2}"#,
    )
    .unwrap();
    let c = negcraft(&["caption", meta.to_str().unwrap()], &home);
    assert_eq!(
        String::from_utf8_lossy(&c.stdout).trim(),
        "Ilford HP5 Plus @ 1600, +2 dev"
    );
}

#[test]
fn match_copies_the_master_analysis() {
    let d = dir("match");
    let home = d.join("home");
    let inp = d.join("in");
    std::fs::create_dir_all(&inp).unwrap();
    tiff16(&inp.join("m.tif"), &synthetic_negative(300, 200));
    // a different frame: denser image area (another exposure)
    let other = synthetic_negative(260, 180);
    let other = Rgb32f {
        data: other.data.iter().map(|p| p.map(|v| v * 0.6)).collect(),
        ..other
    };
    tiff16(&inp.join("t.tif"), &other);
    let out = d.join("out");
    let json = d.join("out.json");
    let o = negcraft(
        &[
            "convert",
            inp.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "--force",
            "--match",
            inp.join("m.tif").to_str().unwrap(),
            "--json",
            json.to_str().unwrap(),
            "--xmp",
        ],
        &home,
    );
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let recs: serde_json::Value = serde_json::from_slice(&std::fs::read(&json).unwrap()).unwrap();
    let r = recs.as_array().unwrap();
    assert_eq!(
        r[0]["density_lo"], r[1]["density_lo"],
        "matched frames share the analysis"
    );
    assert_eq!(r[0]["film_base_rgb"], r[1]["film_base_rgb"]);
    // each image records which analysis rendered it
    let xmp = std::fs::read_to_string(out.join("t.xmp")).unwrap();
    assert!(xmp.contains("match: m.tif"), "{xmp}");
}

#[test]
fn outputs_never_clobber_inputs_or_existing_files() {
    // a fresh folder per run (nothing to clean up first)
    let d = dir(&format!("overwrite-{}", std::process::id()));
    let home = d.join("home");
    let src = d.join("in.tif");
    tiff16(&src, &synthetic_negative(300, 200));
    let before = std::fs::read(&src).unwrap();
    let s = |p: &Path| p.to_str().unwrap().to_string();
    let (src_s, d_s) = (s(&src), s(&d));
    // first run writes; the second refuses without --force, then overwrites with it
    let r = negcraft(&["convert", &src_s, "-o", &d_s], &home);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let r = negcraft(&["convert", &src_s, "-o", &d_s], &home);
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("exists"));
    let r = negcraft(&["convert", &src_s, "-o", &d_s, "--force"], &home);
    assert!(r.status.success());
    // a TIFF copy into the input's folder would be the input itself: refused even with --force
    let r = negcraft(
        &["convert", &src_s, "-o", &d_s, "--format", "tiff", "--force"],
        &home,
    );
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("is an input file"));
    // --tiff next to a TIFF copy would collide
    let r = negcraft(
        &[
            "convert",
            &src_s,
            "-o",
            &s(&d.join("t")),
            "--format",
            "tiff",
            "--tiff",
        ],
        &home,
    );
    assert!(!r.status.success());
    assert_eq!(std::fs::read(&src).unwrap(), before, "input untouched");
    // folder run: b.jpg's TIFF copy would be b.tif, another input of the same run
    let f = d.join("folder");
    std::fs::create_dir_all(&f).unwrap();
    tiff16(&f.join("b.tif"), &synthetic_negative(300, 200));
    let jpg = PositiveCopy {
        format: CopyFormat::Jpeg,
        ..Default::default()
    };
    save_positive(&synthetic_negative(300, 200), &f.join("b.jpg"), &jpg, None).unwrap();
    let tif_before = std::fs::read(f.join("b.tif")).unwrap();
    let r = negcraft(
        &[
            "convert",
            &s(&f),
            "-o",
            &s(&f),
            "--format",
            "tiff",
            "--force",
        ],
        &home,
    );
    assert_eq!(
        r.status.code(),
        Some(2),
        "{}",
        String::from_utf8_lossy(&r.stderr)
    );
    assert_eq!(
        std::fs::read(f.join("b.tif")).unwrap(),
        tif_before,
        "other input untouched"
    );
}

/// A folder no earlier run can have left behind (process ids come round again).
fn fresh_dir(name: &str) -> PathBuf {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = dir(&format!("{name}-{}-{t}", std::process::id()));
    assert!(std::fs::read_dir(&d).unwrap().next().is_none());
    d
}

/// A fresh folder with one synthetic scan in `in/`; returns (folder, scan, its bytes).
fn one_scan(name: &str) -> (PathBuf, PathBuf, Vec<u8>) {
    let d = fresh_dir(name);
    let inp = d.join("in");
    std::fs::create_dir_all(&inp).unwrap();
    let src = inp.join("a.tif");
    tiff16(&src, &synthetic_negative(300, 200));
    let before = std::fs::read(&src).unwrap();
    (d, src, before)
}

#[test]
fn json_never_replaces_an_input() {
    let (d, src, before) = one_scan("json-guard");
    let home = d.join("home");
    let s = |p: &Path| p.to_str().unwrap().to_string();
    let (inp, out) = (s(&d.join("in")), s(&d.join("out")));
    // the scan itself, a second spelling of it and a hard link to it; --force changes nothing
    let link = d.join("link.json");
    std::fs::hard_link(&src, &link).unwrap();
    let respelled = d.join("in").join("..").join("in").join("a.tif");
    // through a folder that does not exist yet: nothing to compare until it is made
    let via_new = d.join("new").join("..").join("in").join("a.tif");
    for (json, force) in [
        (&src, false),
        (&src, true),
        (&respelled, true),
        (&link, true),
        (&via_new, false),
        (&via_new, true),
    ] {
        let mut args = vec![
            "convert",
            &inp,
            "-o",
            &out,
            "--json",
            json.to_str().unwrap(),
        ];
        if force {
            args.push("--force");
        }
        let r = negcraft(&args, &home);
        let err = String::from_utf8_lossy(&r.stderr);
        assert_eq!(r.status.code(), Some(1), "{err}");
        assert!(err.contains("is an input file"), "{err}");
        assert_eq!(std::fs::read(&src).unwrap(), before, "input untouched");
        // refused before the conversion started
        assert!(!d.join("out").join("a.jpg").exists(), "{err}");
    }
    // the scan and the records both named through one folder that does not exist yet
    let both = s(&d.join("new2").join("..").join("in").join("a.tif"));
    let r = negcraft(
        &["convert", &both, "-o", &out, "--json", &both, "--force"],
        &home,
    );
    let err = String::from_utf8_lossy(&r.stderr);
    assert_eq!(r.status.code(), Some(1), "{err}");
    assert!(err.contains("is an input file"), "{err}");
    assert_eq!(std::fs::read(&src).unwrap(), before, "input untouched");
    assert!(!d.join("out").join("a.jpg").exists(), "{err}");
    // a file that is not an input is kept without --force and replaced with it
    let rec = d.join("records.json");
    std::fs::write(&rec, "keep").unwrap();
    let r = negcraft(&["convert", &inp, "-o", &out, "--json", &s(&rec)], &home);
    assert_eq!(r.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&r.stderr).contains("exists"));
    assert_eq!(std::fs::read(&rec).unwrap(), b"keep");
    assert!(!d.join("out").join("a.jpg").exists());
    let r = negcraft(
        &["convert", &inp, "-o", &out, "--json", &s(&rec), "--force"],
        &home,
    );
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let recs: serde_json::Value = serde_json::from_slice(&std::fs::read(&rec).unwrap()).unwrap();
    assert_eq!(recs.as_array().unwrap().len(), 1);
    assert_eq!(std::fs::read(&src).unwrap(), before, "input untouched");
}

#[test]
fn contact_flag_never_replaces_an_input() {
    let (d, src, before) = one_scan("contact-flag-guard");
    let home = d.join("home");
    let s = |p: &Path| p.to_str().unwrap().to_string();
    let (inp, out, src_s) = (s(&d.join("in")), s(&d.join("out")), s(&src));
    let via_new = s(&d.join("new").join("..").join("in").join("a.tif"));
    for (contact, force) in [(&src_s, false), (&src_s, true), (&via_new, false)] {
        let mut args = vec!["convert", &inp, "-o", &out, "--contact", contact];
        if force {
            args.push("--force");
        }
        let r = negcraft(&args, &home);
        let err = String::from_utf8_lossy(&r.stderr);
        assert_eq!(r.status.code(), Some(1), "{err}");
        assert!(err.contains("is an input file"), "{err}");
        assert_eq!(std::fs::read(&src).unwrap(), before, "input untouched");
        assert!(!d.join("out").join("a.jpg").exists(), "{err}");
    }
    let both = s(&d.join("new2").join("..").join("in").join("a.tif"));
    let r = negcraft(
        &["convert", &both, "-o", &out, "--contact", &both, "--force"],
        &home,
    );
    let err = String::from_utf8_lossy(&r.stderr);
    assert_eq!(r.status.code(), Some(1), "{err}");
    assert!(err.contains("is an input file"), "{err}");
    assert_eq!(std::fs::read(&src).unwrap(), before, "input untouched");
    assert!(!d.join("out").join("a.jpg").exists(), "{err}");
    // the sheet may not land on a positive of the same run, nor on the JSON records
    let positive = s(&d.join("out").join("a.jpg"));
    let r = negcraft(
        &["convert", &inp, "-o", &out, "--contact", &positive],
        &home,
    );
    let err = String::from_utf8_lossy(&r.stderr);
    assert_eq!(r.status.code(), Some(1), "{err}");
    assert!(err.contains("is an output of this run"), "{err}");
    // (nor through a symlink that points at one)
    #[cfg(unix)]
    {
        let alias = d.join("alias.jpg");
        std::os::unix::fs::symlink(d.join("out").join("a.jpg"), &alias).unwrap();
        let r = negcraft(
            &["convert", &inp, "-o", &out, "--contact", &s(&alias)],
            &home,
        );
        let err = String::from_utf8_lossy(&r.stderr);
        assert_eq!(r.status.code(), Some(1), "{err}");
        assert!(err.contains("is an output of this run"), "{err}");
    }
    let side = s(&d.join("side.jpg"));
    let r = negcraft(
        &[
            "convert",
            &inp,
            "-o",
            &out,
            "--contact",
            &side,
            "--json",
            &side,
        ],
        &home,
    );
    let err = String::from_utf8_lossy(&r.stderr);
    assert_eq!(r.status.code(), Some(1), "{err}");
    assert!(err.contains("same file"), "{err}");
    // (nor two names of one existing file)
    let (one, two) = (d.join("one.json"), d.join("two.jpg"));
    std::fs::write(&one, "keep").unwrap();
    std::fs::hard_link(&one, &two).unwrap();
    let (one_s, two_s) = (s(&one), s(&two));
    let r = negcraft(
        &[
            "convert",
            &inp,
            "-o",
            &out,
            "--json",
            &one_s,
            "--contact",
            &two_s,
            "--force",
        ],
        &home,
    );
    let err = String::from_utf8_lossy(&r.stderr);
    assert_eq!(r.status.code(), Some(1), "{err}");
    assert!(err.contains("same file"), "{err}");
    assert_eq!(std::fs::read(&one).unwrap(), b"keep");
    assert!(!d.join("out").join("a.jpg").exists() && !d.join("side.jpg").exists());
    // a new path works; a second run keeps the sheet unless --force is given
    let r = negcraft(&["convert", &inp, "-o", &out, "--contact", &side], &home);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let sheet = std::fs::read(d.join("side.jpg")).unwrap();
    let r = negcraft(&["convert", &inp, "-o", &out, "--contact", &side], &home);
    assert_eq!(r.status.code(), Some(1));
    assert_eq!(std::fs::read(d.join("side.jpg")).unwrap(), sheet);
    let r = negcraft(
        &["convert", &inp, "-o", &out, "--contact", &side, "--force"],
        &home,
    );
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert_eq!(std::fs::read(&src).unwrap(), before, "input untouched");
}

#[test]
fn contact_command_never_replaces_an_input() {
    let d = fresh_dir("contact-cmd-guard");
    let home = d.join("home");
    let f = d.join("frames");
    std::fs::create_dir_all(&f).unwrap();
    let jpg = PositiveCopy {
        format: CopyFormat::Jpeg,
        ..Default::default()
    };
    for n in ["frame.jpg", "other.jpg"] {
        save_positive(&synthetic_negative(300, 200), &f.join(n), &jpg, None).unwrap();
    }
    let frame = f.join("frame.jpg");
    let before = std::fs::read(&frame).unwrap();
    let s = |p: &Path| p.to_str().unwrap().to_string();
    let (f_s, frame_s) = (s(&f), s(&frame));
    // onto a frame of the folder, then onto a listed file through a hard link; --force changes
    // nothing
    let link = d.join("link.jpg");
    std::fs::hard_link(&frame, &link).unwrap();
    let link_s = s(&link);
    let via_new = s(&d.join("new").join("..").join("frames").join("frame.jpg"));
    let both = s(&d.join("new2").join("..").join("frames").join("frame.jpg"));
    for args in [
        vec!["contact", &f_s, "-o", &frame_s],
        vec!["contact", &f_s, "-o", &frame_s, "--force"],
        vec!["contact", &frame_s, "-o", &link_s, "--force"],
        vec!["contact", &f_s, "-o", &via_new],
        vec!["contact", &both, "-o", &both, "--force"],
    ] {
        let r = negcraft(&args, &home);
        let err = String::from_utf8_lossy(&r.stderr);
        assert_eq!(r.status.code(), Some(1), "{err}");
        assert!(err.contains("is an input file"), "{err}");
        assert_eq!(std::fs::read(&frame).unwrap(), before, "input untouched");
    }
    // outside the inputs: written once, kept on a second run, replaced with --force
    let sheet = s(&d.join("sheet.jpg"));
    let r = negcraft(&["contact", &f_s, "-o", &sheet], &home);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    std::fs::write(d.join("sheet.jpg"), "keep").unwrap();
    let r = negcraft(&["contact", &f_s, "-o", &sheet], &home);
    assert_eq!(r.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&r.stderr).contains("exists"));
    assert_eq!(std::fs::read(d.join("sheet.jpg")).unwrap(), b"keep");
    let r = negcraft(&["contact", &f_s, "-o", &sheet, "--force"], &home);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert_ne!(std::fs::read(d.join("sheet.jpg")).unwrap(), b"keep");
    assert_eq!(std::fs::read(&frame).unwrap(), before, "input untouched");
}

#[test]
fn side_files_never_replace_the_roll_library() {
    let (d, _src, _) = one_scan("roll-lib-guard");
    let home = d.join("home");
    let s = |p: &Path| p.to_str().unwrap().to_string();
    let (inp, out, lib) = (
        s(&d.join("in")),
        s(&d.join("out")),
        s(&d.join("rolls.json")),
    );
    // --roll-analysis writes the library: --json on it is one of the run's outputs
    for flag in ["--json", "--contact"] {
        let r = negcraft(
            &[
                "convert",
                &inp,
                "-o",
                &out,
                "--roll-analysis",
                "--roll-name",
                "r1",
                "--roll-library",
                &lib,
                flag,
                &lib,
                "--force",
            ],
            &home,
        );
        let err = String::from_utf8_lossy(&r.stderr);
        assert_eq!(r.status.code(), Some(1), "{flag}: {err}");
        assert!(err.contains("is an output of this run"), "{flag}: {err}");
        assert!(!Path::new(&lib).exists(), "{flag}: refused before the run");
    }
    let r = negcraft(
        &[
            "convert",
            &inp,
            "-o",
            &out,
            "--roll-analysis",
            "--roll-name",
            "r1",
            "--roll-library",
            &lib,
        ],
        &home,
    );
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let saved = std::fs::read(&lib).unwrap();
    // --roll reads it, --roll-analysis reads and rewrites it: never replaced, --force or not
    for mode in [
        &["--roll", "r1"][..],
        &["--roll-analysis", "--roll-name", "r2"][..],
    ] {
        for flag in ["--json", "--contact"] {
            let mut args = vec![
                "convert",
                &inp,
                "-o",
                &out,
                "--roll-library",
                &lib,
                flag,
                &lib,
                "--force",
            ];
            args.extend_from_slice(mode);
            let r = negcraft(&args, &home);
            let err = String::from_utf8_lossy(&r.stderr);
            assert_eq!(r.status.code(), Some(1), "{mode:?} {flag}: {err}");
            assert!(err.contains("is an input file"), "{mode:?} {flag}: {err}");
            assert_eq!(
                std::fs::read(&lib).unwrap(),
                saved,
                "{mode:?} {flag}: library untouched"
            );
        }
    }
}

#[test]
fn nothing_is_written_into_the_settings_or_models_folder() {
    let (d, _src, _) = one_scan("read-folders-guard");
    let home = d.join("home");
    std::fs::create_dir_all(&home).unwrap();
    let defaults = home.join("defaults.json");
    std::fs::write(&defaults, "{}").unwrap();
    let s = |p: &Path| p.to_str().unwrap().to_string();
    let (inp, out) = (s(&d.join("in")), s(&d.join("out")));
    // the side files: never into the settings folder, --force or not (the defaults are read)
    for flag in ["--json", "--contact"] {
        let r = negcraft(
            &["convert", &inp, "-o", &out, flag, &s(&defaults), "--force"],
            &home,
        );
        let err = String::from_utf8_lossy(&r.stderr);
        assert_eq!(r.status.code(), Some(1), "{flag}: {err}");
        assert!(err.contains("which negcraft reads"), "{flag}: {err}");
        assert_eq!(
            std::fs::read_to_string(&defaults).unwrap(),
            "{}",
            "{flag}: defaults untouched"
        );
    }
    let sheet = s(&home.join("presets").join("sheet.jpg"));
    let r = negcraft(&["contact", &inp, "-o", &sheet, "--force"], &home);
    let err = String::from_utf8_lossy(&r.stderr);
    assert_eq!(r.status.code(), Some(1), "{err}");
    assert!(err.contains("which negcraft reads"), "{err}");
    // nor the positives
    let r = negcraft(
        &["convert", &inp, "-o", &s(&home.join("out")), "--force"],
        &home,
    );
    let err = String::from_utf8_lossy(&r.stderr);
    assert_eq!(r.status.code(), Some(1), "{err}");
    assert!(err.contains("which negcraft reads"), "{err}");
    assert!(!home.join("out").join("a.jpg").exists(), "{err}");
}

#[test]
fn a_positive_never_replaces_the_match_master() {
    let d = fresh_dir("match-master-guard");
    let home = d.join("home");
    let (inp, out) = (d.join("in"), d.join("out"));
    std::fs::create_dir_all(&inp).unwrap();
    std::fs::create_dir_all(&out).unwrap();
    tiff16(&inp.join("t.tif"), &synthetic_negative(300, 200));
    // the master sits where t's 16-bit TIFF copy would go
    let master = out.join("t.tif");
    tiff16(&master, &synthetic_negative(260, 180));
    let before = std::fs::read(&master).unwrap();
    let s = |p: &Path| p.to_str().unwrap().to_string();
    let r = negcraft(
        &[
            "convert",
            &s(&inp),
            "-o",
            &s(&out),
            "--tiff",
            "--match",
            &s(&master),
            "--force",
        ],
        &home,
    );
    let err = String::from_utf8_lossy(&r.stderr);
    assert!(err.contains("is an input file"), "{err}");
    assert_eq!(
        std::fs::read(&master).unwrap(),
        before,
        "master untouched: {err}"
    );
}
