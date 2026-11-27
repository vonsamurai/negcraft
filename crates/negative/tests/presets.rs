//! Preset saves under the preset file's lock: a CLI save and a host's save
//! never interleave, and a host can save only over the revision it read.

use negative::ConvertOptions;
use negative::settings::{self, Preset};
use std::path::{Path, PathBuf};

fn home(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/test-tmp/presets")
        .join(format!("{name}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn preset(exposure: f64) -> Preset {
    let o = ConvertOptions {
        exposure,
        ..Default::default()
    };
    Preset::from_options(
        "Mine",
        "user",
        false,
        &o,
        &settings::fields(&["exposure"]).unwrap(),
    )
    .unwrap()
}

fn lock_of(file: &Path) -> std::fs::File {
    let mut name = file.as_os_str().to_owned();
    name.push(".lock");
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(PathBuf::from(name))
        .unwrap()
}

#[test]
fn a_held_preset_lock_makes_the_save_busy() {
    let home = home("busy");
    let p = preset(0.5);
    let file = home.join("presets/user/Mine.json");
    // another program (a host window) is saving: it holds the lock
    let held = lock_of(&file);
    held.try_lock().unwrap();
    let t = std::time::Instant::now();
    let r = settings::save_preset_in(&home, &p);
    assert!(
        matches!(&r, Err(e) if e.to_string().contains("busy")),
        "{r:?}"
    );
    assert!(!file.exists(), "nothing written while the lock is held");
    // bounded: about LOCK_TRIES x LOCK_WAIT, never a wait for the other program
    assert!(t.elapsed() < std::time::Duration::from_secs(3));
    drop(held);
    assert!(settings::save_preset_in(&home, &p).is_ok());
}

#[test]
fn a_checked_save_refuses_a_changed_preset() {
    let home = home("checked");
    let file = home.join("presets/user/Mine.json");
    // a new preset: the caller saw no file
    let (path, rev) = settings::save_preset_checked(&home, &preset(0.5), None).unwrap();
    assert_eq!(path, file);
    assert_eq!(
        settings::preset_revision(&file).as_deref(),
        Some(rev.as_str())
    );
    // creating it again (the caller still thinks there is none) is refused
    assert!(matches!(
        settings::save_preset_checked(&home, &preset(0.6), None),
        Err(negative::Error::PresetChanged(_))
    ));
    // the CLI saves in between: the host's revision is stale
    settings::save_preset_in(&home, &preset(0.7)).unwrap();
    let before = std::fs::read(&file).unwrap();
    assert!(matches!(
        settings::save_preset_checked(&home, &preset(0.8), Some(&rev)),
        Err(negative::Error::PresetChanged(_))
    ));
    assert_eq!(std::fs::read(&file).unwrap(), before, "left as it was");
    // with the current revision it saves
    let now = settings::preset_revision(&file).unwrap();
    let (_, rev2) = settings::save_preset_checked(&home, &preset(0.8), Some(&now)).unwrap();
    assert_ne!(rev2, now);
    assert_eq!(
        settings::find_preset_in(&home, "user/Mine").unwrap(),
        preset(0.8)
    );
    // and a held lock is busy for the checked save too
    let held = lock_of(&file);
    held.try_lock().unwrap();
    assert!(matches!(
        settings::save_preset_checked(&home, &preset(0.9), Some(&rev2)),
        Err(negative::Error::PresetBusy(_))
    ));
}
