//! Auto rotate (D58): which way up a converted frame goes (0/90/180/270 counter-clockwise).
//!
//! Primary cue: upright frontal faces. The SeetaFace frontal detector (`rustface`, BSD-2-Clause,
//! model in `assets/models`, see `assets/MODELS.md`) only finds faces that are roughly upright, so it
//! runs on all four rotations and the rotation with the strongest faces wins. Without faces, a weak
//! scene cue: the top of a photo is usually brighter and smoother (sky) than the bottom. Only a
//! decision above [`MIN_CONFIDENCE`] is applied; a roll's majority breaks ties on the rest.

use lightcraft_raster::Rgb32f;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Below this the frame is left as it is (and flagged `orientation_uncertain`).
pub const MIN_CONFIDENCE: f64 = 0.6;
/// The scene cue alone stays below [`MIN_CONFIDENCE`].
pub const SKY_MAX_CONFIDENCE: f64 = 0.45;
/// A face is counted from this SeetaFace score (the detector's own default threshold is 2).
pub const FACE_SCORE: f64 = 5.0;

/// Orientation decision for one frame.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Orientation {
    /// Rotation that makes the frame upright, degrees counter-clockwise (0, 90, 180, 270).
    pub rotate_ccw: u32,
    /// 0..1; applied from [`MIN_CONFIDENCE`].
    pub confidence: f64,
    /// "up" (people's landmarks and keypoints, D83), "faces", "people", "sky", "roll" (the roll's
    /// majority broke a tie) or "none".
    pub cue: String,
    /// Evidence per rotation (0, 90, 180, 270 ccw) from the cue that decided.
    pub scores: [f64; 4],
    /// Faces found at the chosen rotation.
    pub faces: usize,
}

impl Orientation {
    pub fn confident(&self) -> bool {
        self.confidence >= MIN_CONFIDENCE
    }
}

/// Grey working image (0..255).
#[derive(Clone)]
pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>,
}

impl Gray {
    /// Box-downscaled luma of a display-referred positive, long side about `long`.
    pub fn from_positive(img: &Rgb32f, long: usize) -> Gray {
        let f = img.width.max(img.height).div_ceil(long.max(1)).max(1);
        let (w, h) = ((img.width / f).max(1), (img.height / f).max(1));
        let mut px = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0f32;
                let mut n = 0f32;
                for yy in y * f..((y + 1) * f).min(img.height) {
                    for xx in x * f..((x + 1) * f).min(img.width) {
                        acc += crate::luma(img.data[yy * img.width + xx]);
                        n += 1.0;
                    }
                }
                px[y * w + x] = (acc / n.max(1.0) * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        Gray { w, h, px }
    }

    /// Box-downscaled to a long side of about `long`.
    pub fn downscale(&self, long: usize) -> Gray {
        let f = self.w.max(self.h).div_ceil(long.max(1)).max(1);
        if f == 1 {
            return self.clone();
        }
        let (w, h) = ((self.w / f).max(1), (self.h / f).max(1));
        let mut px = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                // a side shorter than `f` (a narrow strip) keeps one cell, read from what is there
                let (mut acc, mut n) = (0u64, 0u64);
                for yy in y * f..((y + 1) * f).min(self.h) {
                    for xx in x * f..((x + 1) * f).min(self.w) {
                        acc += self.px[yy * self.w + xx] as u64;
                        n += 1;
                    }
                }
                px[y * w + x] = (acc / n.max(1)) as u8;
            }
        }
        Gray { w, h, px }
    }

    /// Binary PGM (P5), for tools.
    pub fn to_pgm(&self) -> Vec<u8> {
        let mut v = format!("P5\n{} {}\n255\n", self.w, self.h).into_bytes();
        v.extend_from_slice(&self.px);
        v
    }

    /// Reads [`Gray::to_pgm`] output.
    pub fn from_pgm(b: &[u8]) -> Option<Gray> {
        let mut fields = vec![];
        let mut i = 0;
        while fields.len() < 4 && i < b.len() {
            while i < b.len() && b[i].is_ascii_whitespace() {
                i += 1;
            }
            let s = i;
            while i < b.len() && !b[i].is_ascii_whitespace() {
                i += 1;
            }
            fields.push(std::str::from_utf8(&b[s..i]).ok()?.to_string());
        }
        let (w, h): (usize, usize) = (fields[1].parse().ok()?, fields[2].parse().ok()?);
        let px = b.get(i + 1..i + 1 + w * h)?.to_vec();
        (fields[0] == "P5").then_some(Gray { w, h, px })
    }

    /// Rotated `deg` counter-clockwise (0, 90, 180, 270).
    pub fn rotate_ccw(&self, deg: u32) -> Gray {
        let (w, h) = (self.w, self.h);
        match deg % 360 {
            90 => {
                let mut px = vec![0u8; w * h];
                // new (x, y) = (y, w - 1 - x) of the old
                for y in 0..w {
                    for x in 0..h {
                        px[y * h + x] = self.px[x * w + (w - 1 - y)];
                    }
                }
                Gray { w: h, h: w, px }
            }
            180 => Gray {
                w,
                h,
                px: self.px.iter().rev().copied().collect(),
            },
            270 => self.rotate_ccw(90).rotate_ccw(180),
            _ => self.clone(),
        }
    }

    /// Mirrored left-right.
    pub fn mirror(&self) -> Gray {
        let mut px = self.px.clone();
        for row in px.chunks_mut(self.w) {
            row.reverse();
        }
        Gray {
            w: self.w,
            h: self.h,
            px,
        }
    }
}

/// The face model, loaded once.
pub struct FaceModel(rustface::Model);

impl FaceModel {
    pub fn load(path: &Path) -> std::io::Result<FaceModel> {
        Ok(FaceModel(rustface::load_model(&path.to_string_lossy())?))
    }

    /// `$NEGCRAFT_MODELS/seeta_fd_frontal_v1.0.bin`, else the source tree's `assets/models`.
    pub fn default_path() -> PathBuf {
        let dir = std::env::var_os("NEGCRAFT_MODELS")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/models"));
        dir.join("seeta_fd_frontal_v1.0.bin")
    }

    /// The default model (`None` when it is missing: auto rotate then uses the scene cue only).
    pub fn shared() -> Option<&'static FaceModel> {
        static M: OnceLock<Option<FaceModel>> = OnceLock::new();
        M.get_or_init(|| FaceModel::load(&Self::default_path()).ok())
            .as_ref()
    }

    /// Face scores (at least [`FACE_SCORE`]) in an upright grey image.
    pub fn faces(&self, g: &Gray) -> Vec<f64> {
        if g.w < 24 || g.h < 24 {
            return vec![];
        }
        let mut d = rustface::create_detector_with_model(self.0.clone());
        d.set_min_face_size(20);
        d.set_score_thresh(2.0);
        d.set_pyramid_scale_factor(0.8);
        d.set_slide_window_step(4, 4);
        let img = rustface::ImageData::new(&g.px, g.w as u32, g.h as u32);
        d.detect(&img)
            .iter()
            .map(|f| f.score())
            .filter(|&s| s >= FACE_SCORE)
            .collect()
    }
}

/// Face evidence per rotation: the summed score of the faces found upright at each.
pub fn face_scores(model: &FaceModel, g: &Gray) -> ([f64; 4], [usize; 4]) {
    use rayon::prelude::*;
    let r: Vec<(f64, usize)> = [0u32, 90, 180, 270]
        .par_iter()
        .map(|&k| {
            let f = model.faces(&g.rotate_ccw(k));
            (f.iter().map(|s| s - FACE_SCORE + 1.0).sum(), f.len())
        })
        .collect();
    (
        [r[0].0, r[1].0, r[2].0, r[3].0],
        [r[0].1, r[1].1, r[2].1, r[3].1],
    )
}

/// Scene evidence per rotation: the top third brighter and smoother than the bottom third.
pub fn sky_scores(g: &Gray) -> [f64; 4] {
    let mut out = [0f64; 4];
    for (i, k) in [0u32, 90, 180, 270].into_iter().enumerate() {
        let r = g.rotate_ccw(k);
        let band = |y0: usize, y1: usize| {
            let (mut sum, mut tex, mut n) = (0f64, 0f64, 0f64);
            for y in y0.max(1)..y1.min(r.h - 1) {
                for x in 1..r.w - 1 {
                    let v = r.px[y * r.w + x] as f64;
                    let gx = r.px[y * r.w + x + 1] as f64 - r.px[y * r.w + x - 1] as f64;
                    let gy = r.px[(y + 1) * r.w + x] as f64 - r.px[(y - 1) * r.w + x] as f64;
                    sum += v;
                    tex += (gx * gx + gy * gy).sqrt();
                    n += 1.0;
                }
            }
            (sum / n.max(1.0), tex / n.max(1.0))
        };
        let (bt, tt) = band(0, r.h / 3);
        let (bb, tb) = band(2 * r.h / 3, r.h);
        // brightness in 0..1 of white, texture as a share of the mean texture
        let tex_scale = (tt + tb).max(1.0);
        out[i] = (bt - bb) / 255.0 + 0.5 * (tb - tt) / tex_scale;
    }
    out
}

fn best_two(s: &[f64; 4]) -> (usize, f64, f64) {
    let mut idx = [0usize, 1, 2, 3];
    idx.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
    (idx[0], s[idx[0]], s[idx[1]])
}

/// Orientation of a converted positive (display-referred, before any user rotation).
pub fn detect(positive: &Rgb32f, model: Option<&FaceModel>) -> Orientation {
    detect_gray(&Gray::from_positive(positive, 960), model)
}

/// [`detect`] on a grey copy (long side ~960). Without a confident face, the people found at each
/// rotation ([`crate::person`], the default model when present) can decide a portrait frame
/// ([`people_decision`]).
pub fn detect_gray(g: &Gray, model: Option<&FaceModel>) -> Orientation {
    detect_gray_with(g, model, crate::person::PersonModel::shared())
}

/// People thresholds (D70, D71; a 161-frame test roll): only people scoring at least
/// [`PEOPLE_MIN`] count; those on the portrait axis (90 or 270) must add up to at least
/// [`PEOPLE_TOTAL`] and [`PEOPLE_AXIS`] times those on the landscape axis, one direction
/// [`PEOPLE_SIDE`] times the other, and that direction must hold one person of at least
/// [`PEOPLE_STRONG`] (one weak person decides nothing: DSC_0248 in the fork). People also turn up
/// upside down, so 0 against 180 is not decided from them.
pub const PEOPLE_MIN: f32 = 0.45;
pub const PEOPLE_STRONG: f32 = 0.7;
pub const PEOPLE_TOTAL: f64 = 0.5;
pub const PEOPLE_AXIS: f64 = 2.0;
pub const PEOPLE_SIDE: f64 = 1.5;

/// The rotation people say (`None`: they do not decide). `people`: the scores of the people found
/// at each rotation ([`crate::person::people_by_rotation`]).
pub fn people_decision(people: &[Vec<f32>; 4]) -> Option<(u32, f64)> {
    let counted = people.clone().map(|v| {
        v.into_iter()
            .filter(|s| *s >= PEOPLE_MIN)
            .collect::<Vec<f32>>()
    });
    let scores = counted
        .clone()
        .map(|v| v.iter().map(|s| *s as f64).sum::<f64>());
    let (land, port) = (scores[0] + scores[2], scores[1] + scores[3]);
    if port < PEOPLE_TOTAL || port < PEOPLE_AXIS * land {
        return None;
    }
    let (a, b) = (scores[1], scores[3]);
    let (rot, side) = if a >= PEOPLE_SIDE * b {
        (90, a / b.max(1e-6))
    } else if b >= PEOPLE_SIDE * a {
        (270, b / a.max(1e-6))
    } else {
        return None;
    };
    let strongest = counted[rot as usize / 90]
        .iter()
        .fold(0f32, |m, s| m.max(*s));
    if strongest < PEOPLE_STRONG {
        return None;
    }
    // just confident at the thresholds, more with a clearer axis and side
    let axis = port / land.max(1e-6);
    let confidence = MIN_CONFIDENCE
        + 0.2 * ((axis / PEOPLE_AXIS - 1.0).min(1.0) + (side / PEOPLE_SIDE - 1.0).min(1.0)) / 2.0;
    Some((rot, confidence.min(0.8)))
}

/// [`people_decision`] at each of [`crate::person::FITS`]: a rotation only when every fit says
/// it (the lowest confidence), so a decision does not hang on the render's size or sampling.
/// Also returns the summed scores at the full fit.
pub fn people_decision_stable(
    model: &crate::person::PersonModel,
    g: &Gray,
) -> (Option<(u32, f64)>, [f64; 4]) {
    let mut agreed: Option<(u32, f64)> = None;
    let mut sums = [0.0; 4];
    for (i, fit) in crate::person::FITS.iter().enumerate() {
        let p = crate::person::people_by_rotation(model, g, *fit);
        if i == 0 {
            sums = p.clone().map(|v| v.iter().map(|s| *s as f64).sum());
        }
        match (people_decision(&p), agreed, i) {
            (Some(d), _, 0) => agreed = Some(d),
            (Some((r, c)), Some((ar, ac)), _) if r == ar => agreed = Some((r, c.min(ac))),
            _ => return (None, sums),
        }
    }
    (agreed, sums)
}

/// [`detect_gray`] with the models given (`people: None` leaves people out, bodies' keypoints too;
/// faces' landmarks are read whenever their model is present).
pub fn detect_gray_with(
    g: &Gray,
    model: Option<&FaceModel>,
    people: Option<&crate::person::PersonModel>,
) -> Orientation {
    // people's own geometry first (D83): faces' landmarks and bodies' keypoints, each with its
    // own models
    if let Some(u) = crate::upright::up_with(g, people)
        && let Some((rot, share)) = u.decision()
    {
        return Orientation {
            rotate_ccw: rot,
            // 0.6 at the least share (0.75), 1.0 when every vote agrees
            confidence: MIN_CONFIDENCE + (1.0 - MIN_CONFIDENCE) * (share - 0.75) / 0.25,
            cue: "up".into(),
            scores: u.votes,
            faces: u.faces,
        };
    }
    let own = detect_faces_or_scene(g, model);
    if own.confident() {
        return own;
    }
    let Some(pm) = people else {
        return own;
    };
    let (d, s) = people_decision_stable(pm, g);
    match d {
        // a face found at another rotation speaks against it
        Some((rot, confidence))
            if !(own.cue == "faces" && own.faces > 0 && own.rotate_ccw != rot) =>
        {
            Orientation {
                rotate_ccw: rot,
                confidence,
                cue: "people".into(),
                scores: s,
                faces: own.faces,
            }
        }
        _ => own,
    }
}

fn detect_faces_or_scene(g: &Gray, model: Option<&FaceModel>) -> Orientation {
    if let Some(m) = model {
        let (s, n) = face_scores(m, g);
        let (b, top, second) = best_two(&s);
        if top > 0.0 {
            // one clear face (score ~10+) is decisive; competing faces at another rotation (false
            // positives in texture) lower the confidence
            let strength = (top / 6.0).min(1.0);
            let margin = (top - second) / top;
            return Orientation {
                rotate_ccw: b as u32 * 90,
                confidence: (strength * margin).clamp(0.0, 1.0),
                cue: "faces".into(),
                scores: s,
                faces: n[b],
            };
        }
    }
    let small = g.downscale(256);
    let s = sky_scores(&small);
    let (b, top, second) = best_two(&s);
    Orientation {
        rotate_ccw: b as u32 * 90,
        // never applied on its own: on the test roll it was confidently wrong on 8 of 9 frames (holder
        // borders and indoor light defeat "bright, smooth top"); it only informs the roll tie-break
        confidence: ((top - second) * 2.0).clamp(0.0, SKY_MAX_CONFIDENCE),
        cue: "sky".into(),
        scores: s,
        faces: 0,
    }
}

/// The roll's majority among confident frames (`None` without a clear majority).
pub fn roll_majority(frames: &[Orientation]) -> Option<u32> {
    let mut n = [0usize; 4];
    for o in frames.iter().filter(|o| o.confident()) {
        n[(o.rotate_ccw / 90 % 4) as usize] += 1;
    }
    let total: usize = n.iter().sum();
    let (b, &top) = n.iter().enumerate().max_by_key(|x| x.1)?;
    (total >= 3 && top * 2 > total).then_some(b as u32 * 90)
}

/// The roll's majority breaks a tie on a frame without a confident decision: only between the
/// rotations the frame itself has evidence for (a positive score at least half its best, e.g. faces
/// found both ways up), never on a frame with no evidence for the majority's rotation.
/// The caller opts in (`roll_prior`).
pub fn with_roll_prior(o: &Orientation, majority: Option<u32>) -> Orientation {
    let Some(m) = majority else {
        return o.clone();
    };
    if o.confident() {
        return o.clone();
    }
    let s = o.scores;
    let (_, top, _) = best_two(&s);
    let mine = s[(m / 90 % 4) as usize];
    if !(top > 0.0 && mine > 0.0 && mine >= 0.5 * top) {
        return o.clone();
    }
    Orientation {
        rotate_ccw: m,
        confidence: o.confidence,
        cue: "roll".into(),
        scores: s,
        faces: o.faces,
    }
}
