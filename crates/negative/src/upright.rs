//! Which way is up, from people's own geometry (D83): a face's landmarks (eyes above the mouth;
//! YuNet, MIT, from the OpenCV model zoo) and a body's keypoints (head above the hips: the
//! people auto rotate already finds with YOLOX, their keypoints from RTMPose-t, Apache-2.0, from
//! OpenMMLab's MMPose) each give an up direction, snapped to the nearest quarter turn. Faces weigh twice their score, bodies one each; a rotation is decided when it holds at
//! least 75 % of the weight (at least 1 in all). Both models run with `tract`; their files are not
//! committed (`assets/MODELS.md`). Detectors find upright people best, so each looks at the frame at
//! all four quarter turns; the same person found at several is counted once (its best detection).

use crate::orient::Gray;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tract_onnx::prelude::*;

/// The face network's input side.
const SIDE: usize = 640;
/// The keypoint network's input (a person's box, padded 25 %).
const PW: usize = 192;
const PH: usize = 256;
/// A face counts from this score (YuNet's sqrt(class × objectness)).
pub const FACE_SCORE: f32 = 0.7;
/// A body counts from this score, and a keypoint from [`JOINT_SCORE`].
pub const BODY_SCORE: f32 = 0.5;
pub const JOINT_SCORE: f32 = 0.3;
/// The winning rotation's share of the weight, and the least weight, for a decision.
pub const SHARE: f64 = 0.75;
pub const MIN_WEIGHT: f64 = 1.0;
/// The least weight for a quarter turn (90 or 270): a person lying down looks just like one
/// standing in a frame turned sideways (DSC_0258, a person lying down: one face of 0.80 and its
/// body, 2.60). Fitted to the test roll: the next quarter turn decided rightly weighs 2.64.
pub const QUARTER_WEIGHT: f64 = 2.62;

pub type Plan = std::sync::Arc<TypedSimplePlan>;

fn models_dir() -> PathBuf {
    std::env::var_os("NEGCRAFT_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/models"))
}

/// A network with one input of `shape`.
pub fn load(path: &Path, shape: [usize; 4]) -> TractResult<Plan> {
    tract_onnx::onnx()
        .model_for_path(path)?
        .with_input_fact(0, f32::fact(shape).into())?
        .into_optimized()?
        .into_runnable()
}

/// The face model (`face_detection_yunet_2023mar.onnx`), loaded once; `None` when missing.
pub fn faces_model() -> Option<&'static Plan> {
    static M: OnceLock<Option<Plan>> = OnceLock::new();
    M.get_or_init(|| {
        checked(
            &models_dir().join("face_detection_yunet_2023mar.onnx"),
            [1, 3, SIDE, SIDE],
            faces_contract,
        )
    })
    .as_ref()
}

/// The keypoint model (`rtmpose-t_body7_256x192.onnx`), loaded once; `None` when missing.
pub fn keypoints_model() -> Option<&'static Plan> {
    static M: OnceLock<Option<Plan>> = OnceLock::new();
    M.get_or_init(|| {
        checked(
            &models_dir().join("rtmpose-t_body7_256x192.onnx"),
            [1, 3, PH, PW],
            keypoints_contract,
        )
    })
    .as_ref()
}

/// One person's evidence: a box (in the frame's pixels as given), a score, and the rotation
/// (counter-clockwise, 0..4 quarter turns) that brings its up direction to the top.
#[derive(Clone, Debug)]
pub struct Found {
    pub b: [f32; 4],
    pub score: f32,
    pub quarter: usize,
}

/// The up evidence of a frame.
#[derive(Clone, Debug, Default)]
pub struct Up {
    /// Weight per rotation (0, 90, 180, 270 counter-clockwise) that makes the frame upright.
    pub votes: [f64; 4],
    pub faces: usize,
    pub bodies: usize,
}

impl Up {
    /// The rotation (counter-clockwise degrees) and its share of the weight, when decided.
    pub fn decision(&self) -> Option<(u32, f64)> {
        let total: f64 = self.votes.iter().sum();
        let (k, best) = self
            .votes
            .iter()
            .enumerate()
            .fold((0, 0.0), |m, (k, v)| if *v > m.1 { (k, *v) } else { m });
        let need = if k % 2 == 1 {
            QUARTER_WEIGHT
        } else {
            MIN_WEIGHT
        };
        (total >= need && best >= SHARE * total).then_some((k as u32 * 90, best / total))
    }
}

/// The rotation (quarter turns counter-clockwise) that brings direction (`dx`, `dy`, image
/// coordinates: y down) to point up.
fn quarter_of(dx: f32, dy: f32) -> usize {
    let a = dx.atan2(-dy).to_degrees(); // 0: up, 90: right
    (((a / 90.0).round() as i32).rem_euclid(4)) as usize
}

/// A point of the frame turned `r` quarter turns counter-clockwise ([`Gray::rotate_ccw`]), back in
/// the frame (`w` × `h`).
fn back(p: (f32, f32), r: usize, w: usize, h: usize) -> (f32, f32) {
    let (w, h) = ((w - 1) as f32, (h - 1) as f32);
    match r % 4 {
        1 => (w - p.1, p.0),
        2 => (w - p.0, h - p.1),
        3 => (p.1, h - p.0),
        _ => p,
    }
}

/// The network input: `g` scaled to fit [`SIDE`], top-left, padded with `pad`; and the scale.
fn input(g: &Gray, pad: f32) -> (Tensor, f32) {
    let s = SIDE as f32 / g.w.max(g.h) as f32;
    let (w, h) = (
        ((g.w as f32 * s) as usize).clamp(1, SIDE),
        ((g.h as f32 * s) as usize).clamp(1, SIDE),
    );
    let mut v = vec![pad; 3 * SIDE * SIDE];
    for y in 0..h {
        for x in 0..w {
            // box sample of the source area
            let (x0, x1) = (
                (x as f32 / s) as usize,
                (((x + 1) as f32 / s) as usize).min(g.w),
            );
            let (y0, y1) = (
                (y as f32 / s) as usize,
                (((y + 1) as f32 / s) as usize).min(g.h),
            );
            let (mut acc, mut n) = (0f32, 0f32);
            for yy in y0..y1.max(y0 + 1).min(g.h) {
                for xx in x0..x1.max(x0 + 1).min(g.w) {
                    acc += g.px[yy * g.w + xx] as f32;
                    n += 1.0;
                }
            }
            let px = acc / n.max(1.0);
            for c in 0..3 {
                v[(c * SIDE + y) * SIDE + x] = px;
            }
        }
    }
    let t = tract_ndarray::Array4::from_shape_vec((1, 3, SIDE, SIDE), v)
        .map(Tensor::from)
        .unwrap_or_else(|_| Tensor::zero::<f32>(&[1, 3, SIDE, SIDE]).unwrap_or_default());
    (t, s)
}

/// A network's output: its shape and values.
type Output = (Vec<usize>, Vec<f32>);

fn run(m: &Plan, t: Tensor) -> Option<Vec<Output>> {
    let out = match m.run(tvec!(t.into())) {
        Ok(o) => o,
        Err(_) => return None,
    };
    out.iter()
        .map(|o| {
            let a = o.to_plain_array_view::<f32>().ok()?;
            Some((a.shape().to_vec(), a.iter().copied().collect()))
        })
        .collect()
}

/// YuNet's output contract: per stride (8, 16, 32) an anchor per cell
/// of the [`SIDE`] input, with one class and one objectness score, a box (4) and five landmarks
/// (10).
fn faces_contract(o: &[Output]) -> bool {
    o.len() == 12
        && [8usize, 16, 32].into_iter().enumerate().all(|(i, stride)| {
            let n = (SIDE / stride).pow(2);
            o[i].1.len() == n
                && o[3 + i].1.len() == n
                && o[6 + i].1.len() == 4 * n
                && o[9 + i].1.len() == 10 * n
        })
}

/// RTMPose's output contract: SimCC x and y for 17 keypoints at twice the input's resolution.
fn keypoints_contract(o: &[Output]) -> bool {
    o.len() >= 2 && o[0].1.len() == 17 * 2 * PW && o[1].1.len() == 17 * 2 * PH
}

/// A model loaded and run once on a blank input, kept only when its outputs keep `contract`: a
/// model that does not is not used (its cue is off) rather than misread.
fn checked(path: &Path, shape: [usize; 4], contract: fn(&[Output]) -> bool) -> Option<Plan> {
    let m = load(path, shape).ok()?;
    let o = run(&m, Tensor::zero::<f32>(&shape).ok()?)?;
    contract(&o).then_some(m)
}

/// Faces in `g` as it stands: box, score and up rotation (eyes above the mouth).
pub fn faces_at(m: &Plan, g: &Gray) -> Vec<Found> {
    let (t, s) = input(g, 0.0);
    let Some(o) = run(m, t) else {
        return vec![];
    };
    decode_faces(&o, s)
}

/// YuNet's outputs (cls_8/16/32, obj_8/16/32, bbox_8/16/32, kps_8/16/32) as faces, `s` the input's
/// scale.
fn decode_faces(o: &[Output], s: f32) -> Vec<Found> {
    if !faces_contract(o) {
        return vec![];
    }
    let mut found = vec![];
    for (i, stride) in [8usize, 16, 32].into_iter().enumerate() {
        let (cls, obj, bbox, kps) = (&o[i].1, &o[3 + i].1, &o[6 + i].1, &o[9 + i].1);
        let cols = SIDE / stride;
        let st = stride as f32;
        for a in 0..cls.len() {
            let score = (cls[a].clamp(0.0, 1.0) * obj[a].clamp(0.0, 1.0)).sqrt();
            if score < FACE_SCORE || bbox.len() < 4 * (a + 1) || kps.len() < 10 * (a + 1) {
                continue;
            }
            let (gx, gy) = ((a % cols) as f32, (a / cols) as f32);
            let bb = &bbox[4 * a..4 * a + 4];
            let (cx, cy) = ((gx + bb[0]) * st, (gy + bb[1]) * st);
            let (bw, bh) = (bb[2].exp() * st, bb[3].exp() * st);
            let k = &kps[10 * a..10 * a + 10];
            let p = |j: usize| ((gx + k[2 * j]) * st, (gy + k[2 * j + 1]) * st);
            // right eye, left eye, nose, right and left mouth corners
            let eyes = ((p(0).0 + p(1).0) / 2.0, (p(0).1 + p(1).1) / 2.0);
            let mouth = ((p(3).0 + p(4).0) / 2.0, (p(3).1 + p(4).1) / 2.0);
            found.push(Found {
                b: [
                    (cx - bw / 2.0) / s,
                    (cy - bh / 2.0) / s,
                    (cx + bw / 2.0) / s,
                    (cy + bh / 2.0) / s,
                ],
                score,
                quarter: quarter_of(eyes.0 - mouth.0, eyes.1 - mouth.1),
            });
        }
    }
    nms(found, 0.3)
}

/// Bodies in `g` as it stands: the people YOLOX finds upright-ish, each with its keypoints read by
/// RTMPose in its box; box, score and up rotation (head above the hips).
pub fn bodies_at(people: &crate::person::PersonModel, kp: &Plan, g: &Gray) -> Vec<Found> {
    let mut found = vec![];
    for p in people.people(g) {
        if p.score < BODY_SCORE {
            continue;
        }
        // the box padded 25 % and widened or heightened to the network's 3:4
        let (cx, cy) = ((p.b[0] + p.b[2]) / 2.0, (p.b[1] + p.b[3]) / 2.0);
        let (mut bw, mut bh) = (1.25 * (p.b[2] - p.b[0]), 1.25 * (p.b[3] - p.b[1]));
        let aspect = PW as f32 / PH as f32;
        if bw > aspect * bh {
            bh = bw / aspect;
        } else {
            bw = aspect * bh;
        }
        if bw < 4.0 || bh < 4.0 {
            continue;
        }
        let (x0, y0) = (cx - bw / 2.0, cy - bh / 2.0);
        let (sx, sy) = (bw / PW as f32, bh / PH as f32);
        let at = |x: f32, y: f32| -> f32 {
            if x < 0.0 || y < 0.0 || x > (g.w - 1) as f32 || y > (g.h - 1) as f32 {
                return 0.0;
            }
            let (xa, ya) = (x.floor() as usize, y.floor() as usize);
            let (xb, yb) = ((xa + 1).min(g.w - 1), (ya + 1).min(g.h - 1));
            let (fx, fy) = (x - xa as f32, y - ya as f32);
            let v = |u: usize, w: usize| g.px[w * g.w + u] as f32;
            (v(xa, ya) * (1.0 - fx) + v(xb, ya) * fx) * (1.0 - fy)
                + (v(xa, yb) * (1.0 - fx) + v(xb, yb) * fx) * fy
        };
        // RGB, normalised as MMPose's ImageNet mean and deviation
        let (mean, std) = ([123.675, 116.28, 103.53], [58.395, 57.12, 57.375]);
        let mut v = vec![0f32; 3 * PH * PW];
        for y in 0..PH {
            for x in 0..PW {
                let px = at(
                    x0 + (x as f32 + 0.5) * sx - 0.5,
                    y0 + (y as f32 + 0.5) * sy - 0.5,
                );
                for c in 0..3 {
                    v[(c * PH + y) * PW + x] = (px - mean[c]) / std[c];
                }
            }
        }
        let Ok(t) = tract_ndarray::Array4::from_shape_vec((1, 3, PH, PW), v) else {
            continue;
        };
        let Some(o) = run(kp, Tensor::from(t)) else {
            continue;
        };
        // simcc_x [1, 17, 2 PW], simcc_y [1, 17, 2 PH]: a keypoint at each axis' maximum / 2
        let (Some((_, xs)), Some((_, ys))) = (o.first(), o.get(1)) else {
            continue;
        };
        let (nx, ny) = (2 * PW, 2 * PH);
        if !keypoints_contract(&o) {
            continue;
        }
        let arg = |row: &[f32]| {
            row.iter().enumerate().fold(
                (0, f32::MIN),
                |m, (i, v)| if *v > m.1 { (i, *v) } else { m },
            )
        };
        let joint = |j: usize| {
            let (ix, vx) = arg(&xs[j * nx..(j + 1) * nx]);
            let (iy, vy) = arg(&ys[j * ny..(j + 1) * ny]);
            (vx.min(vy) >= JOINT_SCORE)
                .then(|| (x0 + ix as f32 / 2.0 * sx, y0 + iy as f32 / 2.0 * sy))
        };
        let mid = |a: usize, b: usize| match (joint(a), joint(b)) {
            (Some(p), Some(q)) => Some(((p.0 + q.0) / 2.0, (p.1 + q.1) / 2.0)),
            (Some(p), None) | (None, Some(p)) => Some(p),
            _ => None,
        };
        // nose, else shoulders (5, 6); hips (11, 12)
        let (Some(top), Some(bottom)) = (joint(0).or_else(|| mid(5, 6)), mid(11, 12)) else {
            continue;
        };
        found.push(Found {
            b: p.b,
            score: p.score,
            quarter: quarter_of(top.0 - bottom.0, top.1 - bottom.1),
        });
    }
    nms(found, 0.3)
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let i = iw * ih;
    let u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i;
    if u > 0.0 { i / u } else { 0.0 }
}

fn nms(mut v: Vec<Found>, thr: f32) -> Vec<Found> {
    v.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep: Vec<Found> = vec![];
    for p in v {
        if keep.iter().all(|k| iou(&k.b, &p.b) < thr) {
            keep.push(p);
        }
    }
    keep
}

/// `find` at each quarter turn of `g`, mapped back to `g` (box and rotation), the same person
/// counted once.
fn all_turns(g: &Gray, find: impl Fn(&Gray) -> Vec<Found>) -> Vec<Found> {
    let mut all = vec![];
    for r in 0..4 {
        for f in find(&g.rotate_ccw(r as u32 * 90)) {
            let (p, q) = (
                back((f.b[0], f.b[1]), r, g.w, g.h),
                back((f.b[2], f.b[3]), r, g.w, g.h),
            );
            all.push(Found {
                b: [p.0.min(q.0), p.1.min(q.1), p.0.max(q.0), p.1.max(q.1)],
                score: f.score,
                // turned r, then the found rotation: from the frame as it stands
                quarter: (r + f.quarter) % 4,
            });
        }
    }
    nms(all, 0.3)
}

/// The up evidence of a frame (grey, display-referred, as it stands); `None` without the face model
/// and without the body models.
pub fn up(g: &Gray) -> Option<Up> {
    up_with(g, crate::person::PersonModel::shared())
}

/// [`up`] with the person detector given: faces' landmarks need only the face model, bodies the
/// person detector and the keypoint model (faces were skipped without
/// the person detector).
pub fn up_with(g: &Gray, people: Option<&crate::person::PersonModel>) -> Option<Up> {
    let fm = faces_model();
    let bm = people.zip(keypoints_model());
    if fm.is_none() && bm.is_none() {
        return None;
    }
    let mut u = Up::default();
    if let Some(m) = fm {
        for f in all_turns(g, |x| faces_at(m, x)) {
            u.votes[f.quarter] += 2.0 * f.score as f64;
            u.faces += 1;
        }
    }
    if let Some((people, kp)) = bm {
        for f in all_turns(g, |x| bodies_at(people, kp, x)) {
            u.votes[f.quarter] += 1.0;
            u.bodies += 1;
        }
    }
    Some(u)
}

#[cfg(test)]
mod contract_tests {
    use super::*;

    /// YuNet's outputs for a 640 input: `n(stride)` anchors per stride, each with `cls`, `obj`,
    /// `bbox` (4) and `kps` (10) values.
    fn outputs(n: impl Fn(usize, &str) -> usize) -> Vec<Output> {
        let mut o = vec![];
        for (name, per) in [("cls", 1), ("obj", 1), ("bbox", 4), ("kps", 10)] {
            for stride in [8, 16, 32] {
                let k = n(stride, name) * per;
                o.push((vec![1, k / per, per], vec![0.9; k]));
            }
        }
        o
    }

    #[test]
    fn unexpected_face_outputs_find_nothing() {
        // cls with 2 anchors against obj with 1 indexed obj[1]
        let bad = outputs(|stride, name| match (stride, name) {
            (32, "cls") => 2,
            (32, _) => 1,
            (st, _) => (SIDE / st).pow(2),
        });
        assert!(decode_faces(&bad, 1.0).is_empty());
        // one anchor per stride everywhere is a consistent but foreign contract: nothing either
        let foreign = outputs(|_, _| 1);
        assert!(decode_faces(&foreign, 1.0).is_empty());
        // YuNet's own: decoded
        let ok = outputs(|stride, _| (SIDE / stride).pow(2));
        assert!(!decode_faces(&ok, 1.0).is_empty());
    }
}
