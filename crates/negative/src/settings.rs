//! Settings as data: set any [`ConvertOptions`] field by name, copy / paste / sync a chosen subset
//! (each image keeps its own analysis), a persistent clipboard, and presets (groups, chosen settings,
//! separate colour and B&W defaults, shareable JSON files, our own starter presets).
//!
//! Field names are the serde names of `ConvertOptions`, so a settings table, the CLI `--set` flag and
//! the files all use the same keys.

use crate::invert::ConvertOptions;
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};

/// Named groups of settings for copy / paste / sync / presets.
/// The fields that define a Custom tone curve (`ConvertOptions::curve_params`).
pub const CUSTOM_CURVE: [&str; 9] = [
    "gamma",
    "pivot",
    "contrast",
    "s_curve",
    "toe_shoulder_k",
    "auto_gamma",
    "brightness_target",
    "black_target",
    "white_target",
];

pub const GROUPS: &[(&str, &[&str])] = &[
    (
        "convert",
        &[
            "film_type",
            "source",
            "input_gamma",
            "color_model",
            "pre_saturation",
            "border_buffer",
            "mode",
        ],
    ),
    (
        "crop",
        &[
            "crop",
            "choke",
            "auto_level",
            "rotate",
            "auto_rotate",
            "roll_prior",
            "flip",
        ],
    ),
    ("wb", &["wb", "temp", "tint"]),
    (
        "tone",
        &[
            "tone_profile",
            "brightness",
            "tone_contrast",
            "lights",
            "darks",
            "whites",
            "blacks",
            "glow",
            "fade",
            "white_clip",
            "black_clip",
            "soft_highs",
            "soft_lows",
        ],
    ),
    ("exposure", &["exposure"]),
    (
        "curve",
        &[
            "clip_lo",
            "clip_hi",
            "contrast",
            "s_curve",
            "brightness_target",
            "black_target",
            "white_target",
            "auto_gamma",
            "gamma",
            "pivot",
            "toe_shoulder_k",
        ],
    ),
    (
        "color",
        &[
            "shadows_cyan_red",
            "shadows_magenta_green",
            "shadows_blue_yellow",
            "shadows_range",
            "mids_cyan_red",
            "mids_magenta_green",
            "mids_blue_yellow",
            "highs_cyan_red",
            "highs_magenta_green",
            "highs_blue_yellow",
            "highs_range",
            "saturation",
            "saturation_level",
            "look",
            "look_amount",
            "color_process",
            "bw_paper",
            "bw_toner",
            "bw_toner_strength",
        ],
    ),
    (
        "advanced",
        &[
            "curve_fidelity",
            "curve_points",
            "process_order",
            "wb_density",
            "wb_type",
            "toning",
            "clip_method",
        ],
    ),
    ("output", &["max_width"]),
    ("base", &["base_point"]),
];

/// Expand group names (and plain field names) into field names. "all" = every field.
pub fn fields(groups: &[&str]) -> Result<Vec<String>> {
    let all = all_fields();
    let mut out = vec![];
    for g in groups {
        let g = g.trim();
        if g == "all" {
            out.extend(all.iter().cloned());
        } else if let Some((_, f)) = GROUPS.iter().find(|(n, _)| *n == g) {
            out.extend(f.iter().map(|s| s.to_string()));
        } else if all.iter().any(|f| f == g) {
            out.push(g.to_string());
        } else {
            return Err(Error::Invalid(format!("unknown setting or group '{g}'")));
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}

fn all_fields() -> Vec<String> {
    match serde_json::to_value(ConvertOptions::default()) {
        Ok(Value::Object(m)) => m.keys().cloned().collect(),
        _ => vec![],
    }
}

/// Set one field from text: JSON when it parses (numbers, true/false, null, arrays), else a string.
pub fn set_field(o: &mut ConvertOptions, key: &str, value: &str) -> Result<()> {
    let v: Value = serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.to_string()));
    let mut m = Map::new();
    m.insert(key.to_string(), v);
    apply(o, &Value::Object(m))
}

/// The chosen fields of `o` as a JSON object.
pub fn subset(o: &ConvertOptions, fields: &[String]) -> Result<Value> {
    let Value::Object(all) = serde_json::to_value(o).map_err(json_err)? else {
        return Err(Error::Invalid(
            "options did not serialise to an object".into(),
        ));
    };
    // a Custom tone profile is defined by its curve parameters: they travel with it (not the
    // clipping points, which belong to the analysis)
    let custom = fields.iter().any(|f| f == "tone_profile")
        && all.get("tone_profile") == Some(&Value::String("custom".into()));
    let curve: &[&str] = &CUSTOM_CURVE;
    Ok(Value::Object(
        all.into_iter()
            .filter(|(k, _)| {
                fields.iter().any(|f| f == k) || (custom && curve.contains(&k.as_str()))
            })
            .collect(),
    ))
}

/// Overlay a JSON object of settings onto `o` (unknown keys are an error; values are validated).
pub fn apply(o: &mut ConvertOptions, partial: &Value) -> Result<()> {
    let Value::Object(p) = partial else {
        return Err(Error::Invalid("settings must be a JSON object".into()));
    };
    let Value::Object(mut all) = serde_json::to_value(&*o).map_err(json_err)? else {
        return Err(Error::Invalid(
            "options did not serialise to an object".into(),
        ));
    };
    for (k, v) in p {
        if !all.contains_key(k) {
            return Err(Error::Invalid(format!("unknown setting '{k}'")));
        }
        all.insert(k.clone(), v.clone());
    }
    let next: ConvertOptions = serde_json::from_value(Value::Object(all))
        .map_err(|e| Error::Invalid(format!("bad setting value: {e}")))?;
    next.validate()?;
    *o = next;
    Ok(())
}

fn json_err(e: serde_json::Error) -> Error {
    Error::Invalid(e.to_string())
}

/// Sync: copy the chosen settings from `master` to each target. Analyses are untouched (they are not
/// part of `ConvertOptions`).
pub fn sync(
    master: &ConvertOptions,
    targets: &mut [ConvertOptions],
    fields: &[String],
) -> Result<()> {
    let s = subset(master, fields)?;
    for t in targets {
        apply(t, &s)?;
    }
    Ok(())
}

/// User-level data folder: `$NEGCRAFT_HOME`, else `~/Library/Application Support/negcraft` (macOS),
/// `$XDG_DATA_HOME/negcraft` or `~/.local/share/negcraft`.
pub fn data_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("NEGCRAFT_HOME") {
        return PathBuf::from(d);
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default();
    if cfg!(target_os = "macos") {
        home.join("Library/Application Support/negcraft")
    } else if let Some(x) = std::env::var_os("XDG_DATA_HOME") {
        PathBuf::from(x).join("negcraft")
    } else {
        home.join(".local/share/negcraft")
    }
}

/// The copy/paste clipboard (survives between sessions).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Clipboard {
    pub fields: Vec<String>,
    pub values: Value,
}

pub fn clipboard_path() -> PathBuf {
    data_dir().join("clipboard.json")
}

/// Copy the chosen settings to the persistent clipboard.
pub fn copy(o: &ConvertOptions, fields: &[String]) -> Result<Clipboard> {
    let c = Clipboard {
        fields: fields.to_vec(),
        values: subset(o, fields)?,
    };
    write_json(&clipboard_path(), &c)?;
    Ok(c)
}

/// Paste the clipboard (optionally only some of its fields) onto `o`.
pub fn paste(o: &mut ConvertOptions, only: Option<&[String]>) -> Result<()> {
    let c: Clipboard = read_json(&clipboard_path())?;
    let mut v = c.values;
    if let (Some(only), Value::Object(m)) = (only, &mut v) {
        m.retain(|k, _| only.iter().any(|f| f == k));
    }
    apply(o, &v)
}

/// A preset file: a name, a group and a subset of settings. Roll choice is never stored in a preset
/// (rolls are per-image analysis), so applying a preset never changes a frame's roll.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Preset {
    pub name: String,
    #[serde(default = "user_group")]
    pub group: String,
    /// Applies to B&W conversions (separate defaults for colour and B&W).
    #[serde(default)]
    pub bw: bool,
    pub settings: Value,
}

fn user_group() -> String {
    "user".into()
}

impl Preset {
    pub fn from_options(
        name: &str,
        group: &str,
        bw: bool,
        o: &ConvertOptions,
        fields: &[String],
    ) -> Result<Preset> {
        Ok(Preset {
            name: name.into(),
            group: group.into(),
            bw,
            settings: subset(o, fields)?,
        })
    }

    pub fn apply(&self, o: &mut ConvertOptions) -> Result<()> {
        apply(o, &self.settings)
    }
}

/// Presets folder: `<data_dir>/presets/<group>/<name>.json`.
pub fn presets_dir() -> PathBuf {
    data_dir().join("presets")
}

fn safe_name(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_alphanumeric() || " -_+.()&".contains(c) {
                c
            } else {
                '_'
            }
        })
        .collect::<String>()
        .trim()
        .trim_start_matches('.')
        .to_string()
}

/// Save (create or update) a preset.
pub fn save_preset(p: &Preset) -> Result<PathBuf> {
    save_preset_in(&data_dir(), p)
}

/// [`save_preset`] in the data folder `home` (the `_in` functions take the folder, so a host
/// application or a test never depends on the environment). Takes the preset file's lock as
/// [`save_preset_checked`] does, without the revision check.
pub fn save_preset_in(home: &Path, p: &Preset) -> Result<PathBuf> {
    save_preset_locked(home, p, None).map(|(path, _)| path)
}

/// Save a preset only if its file is still the one the caller read: `expected_revision` is
/// [`preset_revision`] of the file when it was read (`None`: there was no file, so this save must
/// create it). The lock, the read, the check and the write are one step under the preset file's
/// lock (`<file>.lock`, tried [`crate::roll::LOCK_TRIES`] times [`crate::roll::LOCK_WAIT`] apart,
/// then [`Error::PresetBusy`]); a different revision is [`Error::PresetChanged`] and leaves the file
/// as it is. Returns the file and its new revision.
pub fn save_preset_checked(
    home: &Path,
    p: &Preset,
    expected_revision: Option<&str>,
) -> Result<(PathBuf, String)> {
    save_preset_locked(home, p, Some(expected_revision))
}

/// A preset file's revision: FNV-1a 64 of its bytes as 16 hex digits (`None`: no file).
pub fn preset_revision(path: &Path) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in &bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    Some(format!("{h:016x}"))
}

/// The file [`save_preset_in`] writes `p` to.
pub fn preset_path_in(home: &Path, p: &Preset) -> Result<PathBuf> {
    let name = safe_name(&p.name);
    let group = safe_name(&p.group);
    if name.is_empty() {
        return Err(Error::Invalid("preset name is empty".into()));
    }
    if group.is_empty() {
        return Err(Error::Invalid("preset group is empty".into()));
    }
    Ok(home
        .join("presets")
        .join(group)
        .join(format!("{name}.json")))
}

/// `expected`: `None` saves unchecked; `Some(rev)` checks the file's revision first.
fn save_preset_locked(
    home: &Path,
    p: &Preset,
    expected: Option<Option<&str>>,
) -> Result<(PathBuf, String)> {
    let path = preset_path_in(home, p)?;
    with_file_lock(
        &path,
        || Error::PresetBusy(path.clone()),
        || {
            if let Some(rev) = expected
                && preset_revision(&path).as_deref() != rev
            {
                return Err(Error::PresetChanged(path.clone()));
            }
            // two names can make the same file name ("Warm:Print" and "Warm?Print"): saving one must
            // not replace the other
            if let Ok(old) = read_json::<Preset>(&path)
                && (old.name != p.name || old.group != p.group)
            {
                return Err(Error::Invalid(format!(
                    "preset '{}/{}' would replace '{}/{}' (same file name {}): choose another name",
                    p.group,
                    p.name,
                    old.group,
                    old.name,
                    path.display()
                )));
            }
            write_json(&path, p)?;
            let rev = preset_revision(&path).ok_or_else(|| {
                Error::Invalid(format!("{} vanished after saving", path.display()))
            })?;
            Ok((path.clone(), rev))
        },
    )
}

/// Run `f` holding `<file>.lock` (created next to `file`, held only for the call): `try_lock` up to
/// [`crate::roll::LOCK_TRIES`] times [`crate::roll::LOCK_WAIT`] apart, then `busy()`. Never blocks
/// for long, so a host may call it from its UI thread.
pub(crate) fn with_file_lock<T>(
    file: &Path,
    busy: impl FnOnce() -> Error,
    f: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if let Some(d) = file.parent() {
        std::fs::create_dir_all(d)?;
    }
    let mut lock_name = file.as_os_str().to_owned();
    lock_name.push(".lock");
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(PathBuf::from(lock_name))?;
    let mut tries = 0;
    loop {
        match lock.try_lock() {
            Ok(()) => break,
            Err(std::fs::TryLockError::WouldBlock) => {
                tries += 1;
                if tries >= crate::roll::LOCK_TRIES {
                    return Err(busy());
                }
                std::thread::sleep(crate::roll::LOCK_WAIT);
            }
            Err(std::fs::TryLockError::Error(e)) => return Err(e.into()),
        }
    }
    // the lock is released when `lock` is dropped
    f()
}

/// Every preset: the built-in starters, then user files (a user file with a starter's name wins).
pub fn list_presets() -> Vec<Preset> {
    list_presets_in(&data_dir())
}

pub fn list_presets_in(home: &Path) -> Vec<Preset> {
    let mut v = starter_presets();
    if let Ok(groups) = std::fs::read_dir(home.join("presets")) {
        let mut files = vec![];
        for g in groups.flatten() {
            if let Ok(rd) = std::fs::read_dir(g.path()) {
                files.extend(rd.flatten().map(|e| e.path()));
            }
        }
        files.sort();
        for f in files {
            if f.extension().is_some_and(|e| e == "json")
                && let Ok(p) = read_json::<Preset>(&f)
            {
                v.retain(|q| !(q.name == p.name && q.group == p.group));
                v.push(p);
            }
        }
    }
    v
}

pub fn find_preset(name: &str) -> Option<Preset> {
    find_preset_in(&data_dir(), name)
}

pub fn find_preset_in(home: &Path, name: &str) -> Option<Preset> {
    list_presets_in(home)
        .into_iter()
        .rev()
        .find(|p| p.name == name || format!("{}/{}", p.group, p.name) == name)
}

/// Default preset names for colour and B&W (`defaults.json`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Defaults {
    pub color: Option<String>,
    pub bw: Option<String>,
}

pub fn defaults_path() -> PathBuf {
    data_dir().join("defaults.json")
}

/// The default preset names stored in `home` (none when the file is missing or unreadable).
pub fn defaults_in(home: &Path) -> Defaults {
    read_json(&home.join("defaults.json")).unwrap_or_default()
}

pub fn make_default(name: &str, bw: bool) -> Result<Defaults> {
    set_default_in(&data_dir(), Some(name), bw)
}

/// Make preset `name` the default for colour or B&W conversions; `None` clears that default (back
/// to the built-in one).
pub fn set_default_in(home: &Path, name: Option<&str>, bw: bool) -> Result<Defaults> {
    if let Some(name) = name
        && find_preset_in(home, name).is_none()
    {
        return Err(Error::Invalid(format!("no preset '{name}'")));
    }
    let mut d = defaults_in(home);
    let slot = if bw { &mut d.bw } else { &mut d.color };
    *slot = name.map(str::to_string);
    write_json(&home.join("defaults.json"), &d)?;
    Ok(d)
}

/// Options for a new conversion: the built-in default plus the user's default preset for the kind.
pub fn default_options(bw: bool) -> ConvertOptions {
    default_options_in(&data_dir(), bw)
}

pub fn default_options_in(home: &Path, bw: bool) -> ConvertOptions {
    let mut o = ConvertOptions::default();
    let d = defaults_in(home);
    let name = if bw { d.bw } else { d.color };
    if let Some(p) = name.and_then(|n| find_preset_in(home, &n)) {
        // a broken preset file must not stop a conversion: fall back to the built-in default
        let mut t = o.clone();
        if p.apply(&mut t).is_ok() {
            o = t;
        }
    }
    o
}

/// Our own starter presets (no values from any other product).
pub fn starter_presets() -> Vec<Preset> {
    let p = |name: &str, bw: bool, v: Value| Preset {
        name: name.into(),
        group: "negcraft".into(),
        bw,
        settings: v,
    };
    vec![
        p(
            "Neutral",
            false,
            serde_json::json!({"color_model": "basic", "tone_profile": "lab-standard", "wb": "neutral"}),
        ),
        p(
            "Rich",
            false,
            serde_json::json!({"color_model": "lab-warm", "tone_profile": "lab-hard", "saturation_level": 6.0, "look": "lab"}),
        ),
        p(
            "Soft",
            false,
            serde_json::json!({"color_model": "lab-neutral", "tone_profile": "lab-soft", "fade": 15.0, "glow": 20.0}),
        ),
        p(
            "Print",
            false,
            serde_json::json!({"color_model": "basic", "look": "print", "look_amount": 0.6, "tone_profile": "lab-standard"}),
        ),
        p(
            "Clean contrast",
            false,
            serde_json::json!({"color_model": "basic", "look": "clean", "tone_profile": "lab-hard", "color_process": "refined"}),
        ),
        p(
            "Cine",
            false,
            serde_json::json!({"color_model": "lab-neutral", "tone_profile": "cinematic", "wb": "cine-t"}),
        ),
        p(
            "Playhouse",
            true,
            serde_json::json!({"color_model": "bw", "border_buffer": 0.0, "tone_profile": "custom",
            "gamma": 1.2111, "pivot": 0.3671, "contrast": 1.3956, "toe_shoulder_k": 40.0, "s_curve": 0.3818,
            "auto_gamma": false, "black_target": 10.0 / 255.0, "white_target": 245.0 / 255.0}),
        ),
        p(
            "Paper",
            true,
            serde_json::json!({"color_model": "bw", "tone_profile": "linear-gamma", "white_clip": 10.0, "black_clip": 10.0}),
        ),
        p(
            "Warm paper",
            true,
            serde_json::json!({"color_model": "bw", "tone_profile": "linear-gamma", "bw_paper": "warm"}),
        ),
        p(
            "Cool matte",
            true,
            serde_json::json!({"color_model": "bw", "tone_profile": "lab-soft", "fade": 25.0, "bw_paper": "cold"}),
        ),
        p(
            "Sepia",
            true,
            serde_json::json!({"color_model": "bw", "bw_paper": "neutral", "bw_toner": "sepia", "bw_toner_strength": 80.0}),
        ),
        p(
            "Selenium",
            true,
            serde_json::json!({"color_model": "bw", "bw_paper": "warm", "bw_toner": "selenium", "bw_toner_strength": 70.0}),
        ),
        p(
            "Split tone",
            true,
            serde_json::json!({"color_model": "bw", "bw_paper": "neutral", "bw_toner": "split"}),
        ),
    ]
}

pub fn read_json<T: serde::de::DeserializeOwned>(p: &Path) -> Result<T> {
    let b = std::fs::read(p)?;
    serde_json::from_slice(&b).map_err(|e| Error::Invalid(format!("{}: {e}", p.display())))
}

/// Write JSON atomically (temp file + rename), creating parent folders.
pub fn write_json<T: Serialize>(p: &Path, v: &T) -> Result<()> {
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d)?;
    }
    // a temp name of this process and this write: two writers never share one, and the data is on
    // disk before it takes the file's place
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = p.with_extension(format!("json.{}.{n}.tmp", std::process::id()));
    let bytes = serde_json::to_vec_pretty(v).map_err(json_err)?;
    let written = (|| {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
        std::fs::rename(&tmp, p)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_and_subset_by_name() {
        let mut o = ConvertOptions::default();
        set_field(&mut o, "exposure", "0.5").unwrap();
        set_field(&mut o, "tone_profile", "cinematic-log").unwrap();
        set_field(&mut o, "base_point", "[0.1, 0.2]").unwrap();
        assert_eq!(o.exposure, 0.5);
        assert_eq!(o.tone_profile, crate::tone::ToneProfile::CinematicLog);
        assert_eq!(o.base_point, Some([0.1, 0.2]));
        assert!(set_field(&mut o, "nope", "1").is_err());
        assert!(set_field(&mut o, "exposure", "9").is_err(), "validated");
        let f = fields(&["tone", "wb"]).unwrap();
        let s = subset(&o, &f).unwrap();
        assert_eq!(s["tone_profile"], "cinematic-log");
        assert!(s.get("exposure").is_none(), "exposure is its own group");
    }

    #[test]
    fn sync_keeps_unselected_settings() {
        let m = ConvertOptions {
            temp: 30.0,
            glow: 40.0,
            ..Default::default()
        };
        let mut t = vec![ConvertOptions {
            glow: -10.0,
            ..Default::default()
        }];
        sync(&m, &mut t, &fields(&["wb"]).unwrap()).unwrap();
        assert_eq!(t[0].temp, 30.0);
        assert_eq!(t[0].glow, -10.0);
    }

    #[test]
    fn custom_curve_travels_with_the_profile() {
        let o = ConvertOptions::playhouse();
        let s = subset(&o, &fields(&["tone"]).unwrap()).unwrap();
        assert_eq!(s["tone_profile"], "custom");
        assert_eq!(s["gamma"].as_f64(), Some(1.2111));
        let mut t = ConvertOptions::default();
        apply(&mut t, &s).unwrap();
        assert_eq!(t.curve_params(), o.curve_params());
        // the analysis clipping points stay out of a tone-only subset
        assert!(s.get("clip_lo").is_none() && s.get("clip_hi").is_none());
    }

    #[test]
    fn starter_presets_apply_cleanly() {
        for p in starter_presets() {
            let mut o = ConvertOptions::default();
            p.apply(&mut o)
                .unwrap_or_else(|e| panic!("{}: {e}", p.name));
        }
    }

    #[test]
    fn presets_and_defaults_in_a_given_folder() {
        let home = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-presets")
            .join(std::process::id().to_string());
        let _ = std::fs::remove_dir_all(&home);
        // nothing stored: the starters, no defaults, the built-in options
        assert_eq!(list_presets_in(&home).len(), starter_presets().len());
        assert_eq!(defaults_in(&home), Defaults::default());
        assert_eq!(default_options_in(&home, false), ConvertOptions::default());
        let mut o = ConvertOptions::default();
        set_field(&mut o, "tone_profile", "lab-soft").unwrap();
        let p =
            Preset::from_options("Mine", "user", false, &o, &fields(&["tone"]).unwrap()).unwrap();
        let path = save_preset_in(&home, &p).unwrap();
        assert!(path.starts_with(&home) && path.is_file());
        assert_eq!(find_preset_in(&home, "user/Mine"), Some(p));
        assert!(set_default_in(&home, Some("nope"), false).is_err());
        let d = set_default_in(&home, Some("Mine"), false).unwrap();
        assert_eq!(d.color.as_deref(), Some("Mine"));
        assert_eq!(
            default_options_in(&home, false).tone_profile,
            crate::tone::ToneProfile::LabSoft
        );
        // B&W has its own default; clearing goes back to the built-in options
        assert_eq!(default_options_in(&home, true), ConvertOptions::default());
        assert_eq!(
            set_default_in(&home, None, false).unwrap(),
            Defaults::default()
        );
        assert_eq!(default_options_in(&home, false), ConvertOptions::default());
        // a different name that makes the same file name is refused; the same preset is replaced
        let mine = find_preset_in(&home, "Mine").unwrap();
        let p1 = Preset {
            name: "Warm:Print".into(),
            ..mine.clone()
        };
        let p2 = Preset {
            name: "Warm?Print".into(),
            ..mine.clone()
        };
        save_preset_in(&home, &p1).unwrap();
        assert!(save_preset_in(&home, &p2).is_err());
        assert_eq!(find_preset_in(&home, "Warm:Print"), Some(p1.clone()));
        save_preset_in(&home, &p1).unwrap();
        let left: Vec<_> = std::fs::read_dir(home.join("presets/user"))
            .unwrap()
            .flatten()
            .map(|e| e.file_name())
            .collect();
        // (the `.json.lock` files stay, as the roll library's does: removing one after use would
        // let a waiting program lock a file another has just recreated)
        assert!(
            left.iter().all(|f| {
                let f = f.to_string_lossy();
                f.ends_with(".json") || f.ends_with(".json.lock")
            }),
            "no temp files left: {left:?}"
        );
        let bad = Preset {
            group: "..".into(),
            ..find_preset_in(&home, "Mine").unwrap()
        };
        assert!(
            save_preset_in(&home, &bad).is_err(),
            "a group cannot leave the presets folder"
        );
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn every_group_field_exists() {
        let all = all_fields();
        for (g, f) in GROUPS {
            for k in *f {
                assert!(all.iter().any(|a| a == k), "group {g}: {k}");
            }
        }
    }
}
