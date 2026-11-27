//! Roll analysis: one analysis built from many frames (or from a single calibration frame), stored in
//! a user-level roll library, chosen per image, and applied in three modes.
//!
//! Our own model. Every frame's [`InvertInfo`] has per-channel black/white points and the luminance
//! points of the same region. A roll keeps the median **channel offsets** (each channel's point minus
//! the frame's luminance point: the film's colour balance) and the median **absolute** points.
//!
//! - **Pro** (default): roll colour balance on each frame's own dynamic range (frame luminance
//!   points + roll offsets).
//! - **Basic**: halfway between Pro and Darkroom (less adaptive).
//! - **Darkroom paper**: the roll's absolute points and base for every frame, like one paper
//!   exposure for the whole roll (no per-frame range adjustment).

use crate::invert::{FilmType, InvertInfo};
use crate::settings::{data_dir, read_json, write_json};
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// How a roll analysis is applied (`--roll-mode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RollMode {
    #[default]
    Pro,
    Basic,
    Darkroom,
}

impl RollMode {
    pub fn parse(s: &str) -> Option<RollMode> {
        Some(match s {
            "pro" | "pro-lab" => RollMode::Pro,
            "basic" | "basic-lab" => RollMode::Basic,
            "darkroom" | "darkroom-paper" | "paper" => RollMode::Darkroom,
            _ => return None,
        })
    }
}

/// A stored roll analysis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RollAnalysis {
    pub name: String,
    #[serde(default = "user_group")]
    pub group: String,
    /// Seconds since the Unix epoch.
    #[serde(default)]
    pub created: u64,
    /// Frames it was built from (file paths).
    pub frames: Vec<String>,
    /// Built from one frame (a calibration, e.g. a chart).
    #[serde(default)]
    pub single_frame: bool,
    pub film_type: FilmType,
    pub is_bw: bool,
    /// Median film base of the frames that had one.
    pub film_base_rgb: Option<[f64; 3]>,
    /// Median absolute black / white points.
    pub density_lo: [f64; 3],
    pub density_hi: [f64; 3],
    /// Median channel offsets from the frame's luminance points.
    pub lo_offset: [f64; 3],
    pub hi_offset: [f64; 3],
    pub luma_lo: f64,
    pub luma_hi: f64,
    pub gray_world: [f64; 3],
    pub median_t: f64,
}

fn user_group() -> String {
    "user".into()
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

impl RollAnalysis {
    /// Build from frame analyses (`(file, analysis)`). Blank frames are skipped; at least one usable
    /// frame is required.
    pub fn from_frames(name: &str, frames: &[(String, InvertInfo)]) -> Result<RollAnalysis> {
        let ok: Vec<&(String, InvertInfo)> = frames.iter().filter(|(_, i)| !i.blank).collect();
        if ok.is_empty() {
            return Err(Error::Invalid(
                "no usable frames for a roll analysis".into(),
            ));
        }
        let m3 = |f: &dyn Fn(&InvertInfo) -> [f64; 3]| -> [f64; 3] {
            [0, 1, 2].map(|c| median(ok.iter().map(|(_, i)| f(i)[c]).collect()))
        };
        let bases: Vec<[f64; 3]> = ok
            .iter()
            .filter(|(_, i)| i.base_source != "none")
            .map(|(_, i)| i.film_base_rgb)
            .collect();
        let film_base_rgb = (!bases.is_empty())
            .then(|| [0, 1, 2].map(|c| median(bases.iter().map(|b| b[c]).collect())));
        let bw = ok.iter().filter(|(_, i)| i.is_bw).count() * 2 > ok.len();
        let types = ok
            .iter()
            .filter(|(_, i)| i.film_type == FilmType::Positive)
            .count();
        Ok(RollAnalysis {
            name: name.into(),
            group: user_group(),
            created: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
            frames: ok.iter().map(|(f, _)| f.clone()).collect(),
            single_frame: ok.len() == 1,
            film_type: if types * 2 > ok.len() {
                FilmType::Positive
            } else {
                FilmType::Negative
            },
            is_bw: bw,
            film_base_rgb,
            density_lo: m3(&|i| i.density_lo),
            density_hi: m3(&|i| i.density_hi),
            lo_offset: m3(&|i| i.density_lo.map(|v| v - i.luma_lo)),
            hi_offset: m3(&|i| i.density_hi.map(|v| v - i.luma_hi)),
            luma_lo: median(ok.iter().map(|(_, i)| i.luma_lo).collect()),
            luma_hi: median(ok.iter().map(|(_, i)| i.luma_hi).collect()),
            gray_world: m3(&|i| i.gray_world),
            median_t: median(ok.iter().map(|(_, i)| i.median_t).collect()),
        })
    }

    /// The analysis a frame renders with under this roll (the frame's own analysis is not changed).
    pub fn apply(&self, frame: &InvertInfo, mode: RollMode) -> InvertInfo {
        let mut out = frame.clone();
        let pro_lo = self.lo_offset.map(|o| o + frame.luma_lo);
        let pro_hi = self.hi_offset.map(|o| o + frame.luma_hi);
        // darkroom: the roll's absolute points, expressed against this frame's base
        let shift = match (self.film_base_rgb, frame.film_type) {
            (Some(rb), FilmType::Negative) => {
                [0, 1, 2].map(|c| (frame.film_base_rgb[c].max(1e-6) / rb[c].max(1e-6)).log10())
            }
            _ => [0.0; 3],
        };
        let dark_lo = [0, 1, 2].map(|c| self.density_lo[c] + shift[c]);
        let dark_hi = [0, 1, 2].map(|c| self.density_hi[c] + shift[c]);
        let (lo, hi, med) = match mode {
            RollMode::Pro => (pro_lo, pro_hi, frame.median_t),
            RollMode::Darkroom => (dark_lo, dark_hi, self.median_t),
            RollMode::Basic => (
                [0, 1, 2].map(|c| (pro_lo[c] + dark_lo[c]) / 2.0),
                [0, 1, 2].map(|c| (pro_hi[c] + dark_hi[c]) / 2.0),
                (frame.median_t + self.median_t) / 2.0,
            ),
        };
        out.density_lo = lo;
        out.density_hi = hi;
        // the roll's points are final: no per-WB alternatives
        out.channel_points = None;
        out.shared_points = None;
        out.median_t = med;
        out.gray_world = self.gray_world;
        out.is_bw = self.is_bw;
        if !self.is_bw && frame.is_bw {
            // a frame the auto rule called B&W inside a colour roll keeps per-channel points
            out.is_bw = false;
        }
        out
    }
}

/// Which analysis an image renders with.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum AnalysisChoice {
    /// The frame's own analysis.
    #[default]
    ThisImage,
    Roll {
        group: String,
        name: String,
    },
}

/// The user-level roll library (one JSON file).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RollLibrary {
    pub rolls: Vec<RollAnalysis>,
    /// Groups hidden from pickers ("manage roll groups").
    #[serde(default)]
    pub hidden_groups: Vec<String>,
}

/// [`RollLibrary::update`] tries the lock this many times ...
pub const LOCK_TRIES: u32 = 10;
/// ... this far apart (at most ~0.5 s in all).
pub const LOCK_WAIT: std::time::Duration = std::time::Duration::from_millis(50);

impl RollLibrary {
    pub fn default_path() -> PathBuf {
        data_dir().join("rolls.json")
    }

    /// Load (a missing file is an empty library).
    pub fn load(path: &Path) -> Result<RollLibrary> {
        if !path.exists() {
            return Ok(RollLibrary::default());
        }
        read_json(path)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        write_json(path, self)
    }

    /// Change the library file as one step: take the library's lock, load the file as it is now,
    /// apply `f` and save. Two programs changing the library at the same time (the CLI and a host
    /// application) therefore both keep their change; `f` failing leaves the file as it was. The
    /// lock is a `<file>.lock` next to the library, held only for this call: keep `f` short (build
    /// the roll first, then call this to store it).
    ///
    /// Never blocks for long (a host may call it from its UI thread): when another program holds
    /// the lock, it retries [`LOCK_TRIES`] times [`LOCK_WAIT`] apart, then returns
    /// [`Error::RollLibraryBusy`].
    pub fn update<T>(path: &Path, f: impl FnOnce(&mut RollLibrary) -> Result<T>) -> Result<T> {
        crate::settings::with_file_lock(
            path,
            || Error::RollLibraryBusy(path.to_path_buf()),
            || {
                let mut lib = RollLibrary::load(path)?;
                let out = f(&mut lib)?;
                lib.save(path)?;
                Ok(out)
            },
        )
    }

    pub fn get(&self, group: &str, name: &str) -> Option<&RollAnalysis> {
        self.rolls
            .iter()
            .find(|r| r.group == group && r.name == name)
    }

    /// Find by "name" or "group/name".
    pub fn find(&self, key: &str) -> Option<&RollAnalysis> {
        match key.split_once('/') {
            Some((g, n)) => self.get(g, n),
            None => self.rolls.iter().find(|r| r.name == key),
        }
    }

    /// Add or replace (same group and name).
    pub fn put(&mut self, r: RollAnalysis) {
        self.rolls
            .retain(|x| !(x.group == r.group && x.name == r.name));
        self.rolls.push(r);
    }

    pub fn rename(&mut self, key: &str, new_name: &str) -> Result<()> {
        let (g, n) = self.key_of(key)?;
        if self.get(&g, new_name).is_some() {
            return Err(Error::Invalid(format!("roll '{g}/{new_name}' exists")));
        }
        for r in &mut self.rolls {
            if r.group == g && r.name == n {
                r.name = new_name.into();
            }
        }
        Ok(())
    }

    /// Remove a roll from the library (returns it; the caller confirms with the user first).
    pub fn remove(&mut self, key: &str) -> Result<RollAnalysis> {
        let (g, n) = self.key_of(key)?;
        let i = self
            .rolls
            .iter()
            .position(|r| r.group == g && r.name == n)
            .ok_or_else(|| Error::Invalid(format!("no roll '{key}'")))?;
        Ok(self.rolls.remove(i))
    }

    pub fn set_group(&mut self, key: &str, group: &str) -> Result<()> {
        let (g, n) = self.key_of(key)?;
        if g != group && self.get(group, &n).is_some() {
            return Err(Error::Invalid(format!("roll '{group}/{n}' exists")));
        }
        for r in &mut self.rolls {
            if r.group == g && r.name == n {
                r.group = group.into();
            }
        }
        Ok(())
    }

    fn key_of(&self, key: &str) -> Result<(String, String)> {
        let r = self
            .find(key)
            .ok_or_else(|| Error::Invalid(format!("no roll '{key}'")))?;
        Ok((r.group.clone(), r.name.clone()))
    }

    /// Resolve a per-image choice into the analysis to render with.
    pub fn resolve(
        &self,
        choice: &AnalysisChoice,
        frame: &InvertInfo,
        mode: RollMode,
    ) -> Result<InvertInfo> {
        match choice {
            AnalysisChoice::ThisImage => Ok(frame.clone()),
            AnalysisChoice::Roll { group, name } => self
                .get(group, name)
                .map(|r| r.apply(frame, mode))
                .ok_or_else(|| Error::Invalid(format!("no roll '{group}/{name}'"))),
        }
    }
}

/// Automatic roll name: folder name and frame count ("Portra Aug (36 frames)").
pub fn auto_name(folder: &Path, frames: usize) -> String {
    let base = folder
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "roll".into());
    format!(
        "{base} ({frames} frame{})",
        if frames == 1 { "" } else { "s" }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_gives_up_quickly_when_the_library_is_locked() {
        let d = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-tmp/roll-lock")
            .join(std::process::id().to_string());
        std::fs::create_dir_all(&d).unwrap();
        let lib = d.join("rolls.json");
        // another program holds the lock (a second open file: flock locks conflict between them)
        let other = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(d.join("rolls.json.lock"))
            .unwrap();
        other.lock().unwrap();
        let t0 = std::time::Instant::now();
        let r = RollLibrary::update(&lib, |_| Ok(()));
        let took = t0.elapsed();
        assert!(
            matches!(r, Err(Error::RollLibraryBusy(ref p)) if p == &lib),
            "{r:?}"
        );
        assert!(
            took >= LOCK_WAIT * (LOCK_TRIES - 1) && took < std::time::Duration::from_secs(2),
            "took {took:?}"
        );
        // released: the update goes through
        other.unlock().unwrap();
        RollLibrary::update(&lib, |l| {
            l.hidden_groups.push("x".into());
            Ok(())
        })
        .unwrap();
        assert_eq!(
            RollLibrary::load(&lib).unwrap().hidden_groups,
            vec!["x".to_string()]
        );
    }

    fn info(lo: [f64; 3], hi: [f64; 3], llo: f64, lhi: f64) -> InvertInfo {
        InvertInfo {
            base_source: "rebate".into(),
            film_base_rgb: [0.8, 0.4, 0.2],
            density_lo: lo,
            density_hi: hi,
            luma_lo: llo,
            luma_hi: lhi,
            median_t: 0.4,
            ..Default::default()
        }
    }

    #[test]
    fn pro_keeps_frame_range_with_roll_balance() {
        let a = info([0.30, 0.40, 0.50], [1.30, 1.40, 1.50], 0.40, 1.40);
        let b = info([0.32, 0.42, 0.52], [1.32, 1.42, 1.52], 0.42, 1.42);
        let roll =
            RollAnalysis::from_frames("r", &[("a".into(), a.clone()), ("b".into(), b)]).unwrap();
        // a frame with a different exposure (range shifted by +0.3) and an odd colour balance
        let f = info([0.60, 0.80, 0.70], [1.60, 1.80, 1.70], 0.70, 1.70);
        let p = roll.apply(&f, RollMode::Pro);
        for c in 0..3 {
            let want_lo = 0.70 + (a.density_lo[c] - 0.40);
            assert!(
                (p.density_lo[c] - want_lo).abs() < 0.011,
                "{c}: {:?}",
                p.density_lo
            );
        }
        let d = roll.apply(&f, RollMode::Darkroom);
        assert!(
            (d.density_lo[0] - 0.31).abs() < 1e-9,
            "darkroom uses absolute roll points"
        );
        let m = roll.apply(&f, RollMode::Basic);
        assert!((m.density_lo[0] - (p.density_lo[0] + d.density_lo[0]) / 2.0).abs() < 1e-12);
    }

    #[test]
    fn blank_frames_do_not_count() {
        let mut blank = info([0.0; 3], [0.001; 3], 0.0, 0.001);
        blank.blank = true;
        assert!(RollAnalysis::from_frames("r", &[("x".into(), blank.clone())]).is_err());
        let ok = info([0.3; 3], [1.3; 3], 0.3, 1.3);
        let r = RollAnalysis::from_frames("r", &[("x".into(), blank), ("y".into(), ok)]).unwrap();
        assert_eq!(r.frames, vec!["y".to_string()]);
        assert!(r.single_frame);
    }

    #[test]
    fn library_round_trip() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp/roll");
        let p = dir.join("rolls.json");
        let mut lib = RollLibrary::default();
        let r = RollAnalysis::from_frames(
            "Portra (2 frames)",
            &[("a".into(), info([0.3; 3], [1.3; 3], 0.3, 1.3))],
        )
        .unwrap();
        lib.put(r);
        lib.rename("Portra (2 frames)", "Portra Aug").unwrap();
        lib.set_group("Portra Aug", "kodak").unwrap();
        lib.save(&p).unwrap();
        let back = RollLibrary::load(&p).unwrap();
        assert!(back.find("kodak/Portra Aug").is_some());
        let choice = AnalysisChoice::Roll {
            group: "kodak".into(),
            name: "Portra Aug".into(),
        };
        let f = info([0.5; 3], [1.5; 3], 0.5, 1.5);
        assert!(back.resolve(&choice, &f, RollMode::Pro).is_ok());
        assert_eq!(
            auto_name(Path::new("/x/Portra Aug"), 36),
            "Portra Aug (36 frames)"
        );
    }
    #[test]
    fn update_keeps_changes_made_by_others() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-rolls")
            .join(std::process::id().to_string());
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("rolls.json");
        let roll = |name: &str| {
            RollAnalysis::from_frames(
                name,
                &[("a.tif".to_string(), info([0.1; 3], [1.0; 3], 0.2, 0.9))],
            )
            .unwrap()
        };
        // many writers, each adding its own roll: none is lost
        std::thread::scope(|s| {
            for i in 0..8 {
                let (path, r) = (&path, roll(&format!("r{i}")));
                s.spawn(move || {
                    RollLibrary::update(path, |lib| {
                        lib.put(r);
                        Ok(())
                    })
                    .unwrap()
                });
            }
        });
        assert_eq!(RollLibrary::load(&path).unwrap().rolls.len(), 8);
        // a failing change leaves the file as it was
        let e = RollLibrary::update(&path, |lib| {
            lib.rolls.clear();
            lib.rename("nope", "x")
        });
        assert!(e.is_err());
        assert_eq!(RollLibrary::load(&path).unwrap().rolls.len(), 8);
        let left: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert!(left.iter().all(|f| !f.ends_with(".tmp")), "{left:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
