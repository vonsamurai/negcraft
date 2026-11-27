//! D87: `negative` builds from Rust plus tract's own assembly, never C. tract-linalg is used from
//! `vendor/tract-linalg` (upstream compiles C SVE kernels on Linux aarch64); this guard fails when
//! that copy or its build script would compile C on any target, or when the patch is not in use.

use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() {
            files(&p, out);
        } else {
            out.push(p);
        }
    }
}

#[test]
fn vendored_tract_linalg_holds_no_c_sources() {
    let v = root().join("vendor/tract-linalg");
    let mut all = vec![];
    files(&v, &mut all);
    assert!(all.len() > 100, "vendored copy missing: {}", v.display());
    let c: Vec<_> = all
        .iter()
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| matches!(e, "c" | "cc" | "cpp" | "cxx" | "m" | "mm"))
        })
        .collect();
    assert!(
        c.is_empty(),
        "C sources in the vendored tract-linalg: {c:?}"
    );
}

#[test]
fn vendored_build_script_compiles_no_c() {
    let b = std::fs::read_to_string(root().join("vendor/tract-linalg/build.rs")).unwrap();
    // C sources named in the build script (a `.c` literal, or one it writes for a probe)
    for (i, l) in b.lines().enumerate() {
        let code = l.split("//").next().unwrap_or("");
        for pat in [".c\"", ".cc\"", ".cpp\"", "arm_sve.h", "#include"] {
            assert!(
                !code.contains(pat),
                "build.rs:{}: names C ({pat}): {l}",
                i + 1
            );
        }
    }
    // the SVE kernels' cfgs are never set
    for cfg in ["rustc-cfg=tract_sve", "rustc-cfg=tract_sve_fp16"] {
        assert!(!b.contains(cfg), "build.rs sets {cfg}");
    }
    // everything a cc::Build is given comes from the crate's assembly folders or the .S files
    // its templates render (`preprocess_files` renders `*.S.j2` only)
    assert!(b.contains(r#"fname.ends_with(".S.j2")"#));
}

#[test]
fn the_workspace_uses_the_vendored_copy() {
    let lock = std::fs::read_to_string(root().join("Cargo.lock")).unwrap();
    let entry = lock
        .split("[[package]]")
        .find(|p| p.contains("name = \"tract-linalg\""))
        .expect("tract-linalg in Cargo.lock");
    assert!(
        !entry.contains("source ="),
        "tract-linalg comes from a registry, not vendor/: {entry}"
    );
    let manifest = std::fs::read_to_string(root().join("Cargo.toml")).unwrap();
    assert!(manifest.contains(r#"tract-linalg = { path = "vendor/tract-linalg" }"#));
}

#[test]
fn no_build_output_of_tract_linalg_holds_c() {
    // the build scripts' output folders under target/ (when built): no C source written (a
    // probe), no SVE kernel library
    let target = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root().join("target"));
    let Ok(profiles) = std::fs::read_dir(&target) else {
        return;
    };
    for prof in profiles.flatten() {
        let Ok(builds) = std::fs::read_dir(prof.path().join("build")) else {
            continue;
        };
        for b in builds.flatten() {
            if !b.file_name().to_string_lossy().starts_with("tract-linalg-") {
                continue;
            }
            let out = b.path().join("out");
            if !out.is_dir() {
                continue;
            }
            let mut all = vec![];
            files(&out, &mut all);
            for p in all {
                let n = p.file_name().unwrap().to_string_lossy().to_string();
                // cc's own flag probe (an empty `main`, written when a debug build checks
                // -mno-omit-leaf-frame-pointer for the .S files): not tract's C
                if n == "flag_check.c" {
                    continue;
                }
                assert!(
                    !n.ends_with(".c") && !n.contains("tract_sve"),
                    "C in tract-linalg's build output: {}",
                    p.display()
                );
            }
        }
    }
}
