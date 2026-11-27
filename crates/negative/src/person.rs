//! People for auto rotate (D69): a person detector (YOLOX-nano, Apache-2.0, run with `tract`) finds
//! upright people far more readily than sideways or upside-down ones, so the people found at each
//! rotation say which way up a frame goes when no frontal face is seen (profiles, small or turned
//! away faces, bodies). The model file is not committed (`assets/MODELS.md`).

use crate::orient::Gray;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tract_onnx::prelude::*;

/// Network input side (YOLOX-nano's export).
const SIDE: usize = 416;
/// A person counts from this score (objectness x class).
pub const PERSON_SCORE: f32 = 0.35;

/// YOLOX's output: 85 values (box, objectness, 80 classes) per anchor of the strides 8, 16, 32.
const OUTPUT_LEN: usize = 85 * ((SIDE / 8).pow(2) + (SIDE / 16).pow(2) + (SIDE / 32).pow(2));

type Plan = std::sync::Arc<TypedSimplePlan>;

/// The person model, loaded once.
pub struct PersonModel(Plan);

/// A person found: score and box (x0, y0, x1, y1) in the input image's pixels.
#[derive(Clone, Debug)]
pub struct Person {
    pub score: f32,
    pub b: [f32; 4],
}

impl PersonModel {
    pub fn load(path: &Path) -> TractResult<PersonModel> {
        let plan = tract_onnx::onnx()
            .model_for_path(path)?
            .with_input_fact(0, f32::fact([1, 3, SIDE, SIDE]).into())?
            .into_optimized()?
            .into_runnable()?;
        // a model whose output is not YOLOX's is not used
        let out = plan.run(tvec!(Tensor::zero::<f32>(&[1, 3, SIDE, SIDE])?.into()))?;
        let n = out
            .first()
            .ok_or_else(|| TractError::msg("person detector: no output"))?
            .len();
        if n != OUTPUT_LEN {
            return Err(TractError::msg(format!(
                "person detector output of {n} values, not {OUTPUT_LEN}"
            )));
        }
        Ok(PersonModel(plan))
    }

    /// `$NEGCRAFT_MODELS/yolox_nano.onnx`, else the source tree's `assets/models`.
    pub fn default_path() -> PathBuf {
        let dir = std::env::var_os("NEGCRAFT_MODELS")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/models"));
        dir.join("yolox_nano.onnx")
    }

    /// The default model (`None` when it is missing: auto rotate then does without people).
    pub fn shared() -> Option<&'static PersonModel> {
        static M: OnceLock<Option<PersonModel>> = OnceLock::new();
        M.get_or_init(|| PersonModel::load(&Self::default_path()).ok())
            .as_ref()
    }

    /// People in a grey image as it stands, the image fitted to [`SIDE`] (see [`Self::people_at`]).
    pub fn people(&self, g: &Gray) -> Vec<Person> {
        self.people_at(g, SIDE)
    }

    /// People in a grey image as it stands, the image area-resampled to fit `fit` pixels
    /// (at most [`SIDE`]) and letterboxed into the network's input: any render of a frame, whatever
    /// its size, gives the same input. Scores at least [`PERSON_SCORE`], overlaps merged; people
    /// on blank film or holder (a box with almost no texture) are left out.
    pub fn people_at(&self, g: &Gray, fit: usize) -> Vec<Person> {
        if g.w < 16 || g.h < 16 {
            return vec![];
        }
        let fit = fit.clamp(32, SIDE);
        let small = area_fit(g, fit);
        let r = small.w as f32 / g.w as f32;
        // letterbox: centred, padded with grey 114 (the model's training padding)
        let (ox, oy) = ((SIDE - small.w) / 2, (SIDE - small.h) / 2);
        let mut input = vec![114f32; 3 * SIDE * SIDE];
        for y in 0..small.h {
            for x in 0..small.w {
                let v = small.px[y * small.w + x] as f32;
                for c in 0..3 {
                    input[c * SIDE * SIDE + (y + oy) * SIDE + x + ox] = v;
                }
            }
        }
        let Ok(t) = tract_ndarray::Array4::from_shape_vec((1, 3, SIDE, SIDE), input) else {
            return vec![];
        };
        let Ok(out) = self.0.run(tvec!(Tensor::from(t).into())) else {
            return vec![];
        };
        let Some(Ok(o)) = out.first().map(|o| o.to_plain_array_view::<f32>()) else {
            return vec![];
        };
        let o = o.as_slice().unwrap_or(&[]);
        let n = 85;
        if o.len() != OUTPUT_LEN {
            return vec![];
        }
        let mut found = vec![];
        let mut i = 0;
        for stride in [8usize, 16, 32] {
            let gs = SIDE / stride;
            for gy in 0..gs {
                for gx in 0..gs {
                    let Some(a) = o.get(i * n..(i + 1) * n) else {
                        return vec![];
                    };
                    i += 1;
                    let score = a[4] * a[5];
                    if score < PERSON_SCORE {
                        continue;
                    }
                    let s = stride as f32;
                    let (cx, cy) = ((a[0] + gx as f32) * s, (a[1] + gy as f32) * s);
                    let (w, h) = (a[2].exp() * s, a[3].exp() * s);
                    let b = [
                        (cx - w / 2.0 - ox as f32) / r,
                        (cy - h / 2.0 - oy as f32) / r,
                        (cx + w / 2.0 - ox as f32) / r,
                        (cy + h / 2.0 - oy as f32) / r,
                    ];
                    if textured(&small, b.map(|v| v * r)) {
                        found.push(Person { score, b });
                    }
                }
            }
        }
        nms(found, 0.45)
    }
}

/// Grey levels' spread below which a person's box is blank film or holder (8-bit levels).
const BLANK_SPREAD: f32 = 6.0;

/// Whether box `b` (pixels of `g`) holds any texture: not blank film, fog or holder.
fn textured(g: &Gray, b: [f32; 4]) -> bool {
    let x0 = (b[0].max(0.0) as usize).min(g.w);
    let y0 = (b[1].max(0.0) as usize).min(g.h);
    let x1 = (b[2].max(0.0).ceil() as usize).min(g.w);
    let y1 = (b[3].max(0.0).ceil() as usize).min(g.h);
    if x1 <= x0 || y1 <= y0 {
        return false;
    }
    let (mut s, mut s2, mut n) = (0f64, 0f64, 0f64);
    for y in y0..y1 {
        for &v in &g.px[y * g.w + x0..y * g.w + x1] {
            let v = v as f64;
            s += v;
            s2 += v * v;
            n += 1.0;
        }
    }
    let m = s / n;
    ((s2 / n - m * m).max(0.0).sqrt() as f32) >= BLANK_SPREAD
}

/// `g` area-resampled (each output pixel the mean of the input area it covers) to fit `fit`.
fn area_fit(g: &Gray, fit: usize) -> Gray {
    let r = (fit as f64 / g.w as f64).min(fit as f64 / g.h as f64);
    let (w, h) = (
        ((g.w as f64 * r).round() as usize).clamp(1, fit),
        ((g.h as f64 * r).round() as usize).clamp(1, fit),
    );
    let (fx, fy) = (g.w as f64 / w as f64, g.h as f64 / h as f64);
    let mut px = vec![0u8; w * h];
    for y in 0..h {
        let (a0, a1) = (y as f64 * fy, (y + 1) as f64 * fy);
        for x in 0..w {
            let (b0, b1) = (x as f64 * fx, (x + 1) as f64 * fx);
            let (mut acc, mut wt) = (0f64, 0f64);
            for yy in a0.floor() as usize..(a1.ceil() as usize).min(g.h) {
                let wy = (a1.min(yy as f64 + 1.0) - a0.max(yy as f64)).max(0.0);
                for xx in b0.floor() as usize..(b1.ceil() as usize).min(g.w) {
                    let wx = (b1.min(xx as f64 + 1.0) - b0.max(xx as f64)).max(0.0);
                    acc += wx * wy * g.px[yy * g.w + xx] as f64;
                    wt += wx * wy;
                }
            }
            px[y * w + x] = (acc / wt.max(1e-9)).round().clamp(0.0, 255.0) as u8;
        }
    }
    Gray { w, h, px }
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let i = iw * ih;
    let u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i;
    if u > 0.0 { i / u } else { 0.0 }
}

fn nms(mut v: Vec<Person>, thr: f32) -> Vec<Person> {
    v.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep: Vec<Person> = vec![];
    for p in v {
        if keep.iter().all(|k| iou(&k.b, &p.b) < thr) {
            keep.push(p);
        }
    }
    keep
}

/// The input fits the people are looked for at (pixels of the 416 input): a decision must hold at
/// both, so it does not hang on one sampling of the frame.
pub const FITS: [usize; 2] = [416, 320];

/// The scores of the people found upright at each rotation (0, 90, 180, 270 counter-clockwise),
/// the frame fitted to `fit` input pixels.
pub fn people_by_rotation(model: &PersonModel, g: &Gray, fit: usize) -> [Vec<f32>; 4] {
    [0u32, 90, 180, 270].map(|k| {
        model
            .people_at(&g.rotate_ccw(k), fit)
            .iter()
            .map(|p| p.score)
            .collect()
    })
}

/// People evidence per rotation (0, 90, 180, 270 counter-clockwise): the summed scores of the
/// people found upright at each, at the full fit.
pub fn person_scores(model: &PersonModel, g: &Gray) -> [f64; 4] {
    people_by_rotation(model, g, SIDE).map(|v| v.iter().map(|s| *s as f64).sum())
}
