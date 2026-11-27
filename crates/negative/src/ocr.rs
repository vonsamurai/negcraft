//! Edge print read as text (D82): a text-line recogniser (PaddleOCR's PP-OCRv4 English mobile
//! recogniser, Apache-2.0, converted to ONNX from the official weights, run with `tract`) reads the
//! rebate bands as drawn, turned, mirrored and mirrored-turned. Real edge print ("ILFORD HP5",
//! "25A") reads with high confidence one way and as nothing much mirrored, so the side with the
//! clearly better reading says whether the scan is mirrored. The model file is not committed
//! (`assets/MODELS.md`).

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tract_onnx::prelude::*;

/// The recogniser's input: text lines 48 px high, read in windows 320 px long.
const H: usize = 48;
const W: usize = 320;
/// Windows overlap by a quarter, so a word cut by one is whole in the next.
const STEP: usize = 240;
/// The recogniser's classes (PP-OCRv4's English model: the CTC blank, its dictionary and a space).
const CLASSES: usize = 97;
/// The CTC classes after the blank: the model's dictionary, then a space (a class past it reads as
/// a space).
const DICT: &str = "0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~!\"#$%&'()*+,-./ ";

type Plan = std::sync::Arc<TypedSimplePlan>;

/// The text recogniser, loaded once.
pub struct TextModel(Plan);

/// Readings of one band (or a frame's bands summed): as drawn, turned 180 degrees, mirrored,
/// mirrored and turned. Each is the summed [`score`] of the windows read.
pub type Readings = [f32; 4];

impl TextModel {
    pub fn load(path: &Path) -> TractResult<TextModel> {
        let plan = tract_onnx::onnx()
            .model_for_path(path)?
            .with_input_fact(0, f32::fact([4, 3, H, W]).into())?
            .into_optimized()?
            .into_runnable()?;
        // a model that does not keep the contract is not used: the cue is off, not misread
        let out = plan.run(tvec!(Tensor::zero::<f32>(&[4, 3, H, W])?.into()))?;
        let o = out
            .first()
            .ok_or_else(|| TractError::msg("recogniser: no output"))?
            .to_plain_array_view::<f32>()?;
        if !ctc_contract(o.shape(), o.len()) {
            return Err(TractError::msg(format!(
                "recogniser output {:?}, not [4, steps, {CLASSES}]",
                o.shape()
            )));
        }
        Ok(TextModel(plan))
    }

    /// `$NEGCRAFT_MODELS/en_PP-OCRv4_mobile_rec.onnx`, else the source tree's `assets/models`.
    pub fn default_path() -> PathBuf {
        let dir = std::env::var_os("NEGCRAFT_MODELS")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/models"));
        dir.join("en_PP-OCRv4_mobile_rec.onnx")
    }

    /// The default model (`None` when it is missing: auto flip then reads glyph shapes only).
    pub fn shared() -> Option<&'static TextModel> {
        static M: OnceLock<Option<TextModel>> = OnceLock::new();
        M.get_or_init(|| TextModel::load(&Self::default_path()).ok())
            .as_ref()
    }

    /// The four readings of a band: `band` is `bw` × `bh` brightness along the strip, text dark
    /// (`dark_text`) or light. The band is scaled to the recogniser's height and read in windows.
    pub fn read_band(&self, band: &[f32], bw: usize, bh: usize, dark_text: bool) -> Readings {
        sum_readings(&self.read_windows(band, bw, bh, dark_text))
    }

    /// The band's windows read four ways (as drawn, turned, mirrored, mirrored-turned): per
    /// window, the characters read each way with their probabilities.
    pub fn read_windows(
        &self,
        band: &[f32],
        bw: usize,
        bh: usize,
        dark_text: bool,
    ) -> Vec<Vec<Vec<(char, f32)>>> {
        let mut out = vec![];
        if bw < 8 || bh < 8 || band.len() < bw * bh {
            return out;
        }
        // past the budget: nothing, before resampling (a 64,000 × 8
        // edge band resampled to ~74 MB and read in ~1,600 batches)
        if window_count(bw, bh) > MAX_BAND_WINDOWS {
            return out;
        }
        // contrast from the band's own range; text dark on light for the recogniser
        let mut v: Vec<f32> = band.iter().copied().filter(|x| x.is_finite()).collect();
        let (Some(lo), Some(hi)) = (
            crate::stats::percentile_mut(&mut v, 1.0),
            crate::stats::percentile_mut(&mut v, 99.0),
        ) else {
            return out;
        };
        let (lo, hi) = (lo as f32, hi as f32);
        if hi - lo < 1e-4 {
            return out;
        }
        let s = H as f32 / bh as f32;
        let sw = ((bw as f32 * s).round() as usize).max(1);
        // bilinear resample to H rows, normalised to the model's -1..1
        let at = |x: f32, y: f32| {
            let (x, y) = (x.clamp(0.0, (bw - 1) as f32), y.clamp(0.0, (bh - 1) as f32));
            let (x0, y0) = (x.floor() as usize, y.floor() as usize);
            let (x1, y1) = ((x0 + 1).min(bw - 1), (y0 + 1).min(bh - 1));
            let (fx, fy) = (x - x0 as f32, y - y0 as f32);
            let g = |u: usize, w: usize| band[w * bw + u];
            (g(x0, y0) * (1.0 - fx) + g(x1, y0) * fx) * (1.0 - fy)
                + (g(x0, y1) * (1.0 - fx) + g(x1, y1) * fx) * fy
        };
        let line: Vec<f32> = (0..H * sw)
            .map(|i| {
                let (x, y) = (i % sw, i / sw);
                let v = at((x as f32 + 0.5) / s - 0.5, (y as f32 + 0.5) / s - 0.5);
                let t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
                let t = if dark_text { t } else { 1.0 - t };
                (t - 0.5) / 0.5
            })
            .collect();
        for x0 in window_starts(sw) {
            let win = |x: usize, y: usize| {
                let xx = x0 + x;
                if xx < sw { line[y * sw + xx] } else { 0.0 }
            };
            let mut input = vec![0f32; 4 * 3 * H * W];
            for k in 0..4 {
                for y in 0..H {
                    for x in 0..W {
                        // 1: turned 180; 2: mirrored; 3: mirrored and turned (upside down)
                        let (sx, sy) = match k {
                            0 => (x, y),
                            1 => (W - 1 - x, H - 1 - y),
                            2 => (W - 1 - x, y),
                            _ => (x, H - 1 - y),
                        };
                        let v = win(sx, sy);
                        for c in 0..3 {
                            input[((k * 3 + c) * H + y) * W + x] = v;
                        }
                    }
                }
            }
            out.push(self.recognise(input));
        }
        out
    }

    /// CTC readings of a batch of four windows: per window, the characters with their
    /// probabilities.
    fn recognise(&self, input: Vec<f32>) -> Vec<Vec<(char, f32)>> {
        let Ok(t) = tract_ndarray::Array4::from_shape_vec((4, 3, H, W), input) else {
            return vec![];
        };
        let Ok(out) = self.0.run(tvec!(Tensor::from(t).into())) else {
            return vec![];
        };
        let Ok(o) = out[0].to_plain_array_view::<f32>() else {
            return vec![];
        };
        let shape = o.shape().to_vec();
        let Some(p) = o.as_slice() else {
            return vec![];
        };
        ctc_decode(&shape, p)
    }
}

/// The recogniser's output contract: the four readings of a window
/// (as drawn, turned, mirrored, mirrored-turned), steps along it, and the model's [`CLASSES`],
/// all the values there.
fn ctc_contract(shape: &[usize], len: usize) -> bool {
    shape.len() == 3
        && shape[0] == 4
        && shape[1] > 0
        && shape[2] == CLASSES
        && len == shape.iter().product::<usize>()
}

/// Recogniser windows one band may take (edge print and scene text alike): past it, the band is
/// not read. By their geometry an edge band takes about 10 for a six-frame 135 strip (64 rows,
/// 40 columns per hole height along it) and a band beside a holder's photo 2 or 3.
pub const MAX_BAND_WINDOWS: usize = 64;

/// Windows along a line `sw` recogniser pixels long, the last one ending at its end.
fn window_starts(sw: usize) -> Vec<usize> {
    let mut starts: Vec<usize> = (0..sw.saturating_sub(W) + 1).step_by(STEP).collect();
    if sw > W && starts.last() != Some(&(sw - W)) {
        starts.push(sw - W);
    }
    starts
}

/// The windows [`TextModel::read_windows`] reads in a band `bw` × `bh`.
fn window_count(bw: usize, bh: usize) -> usize {
    if bw < 8 || bh < 8 {
        return 0;
    }
    let sw = ((bw as f32 * (H as f32 / bh as f32)).round() as usize).max(1);
    window_starts(sw).len()
}

/// The four readings of windows read four ways, summed (a window read more ways than four adds
/// nothing beyond them).
fn sum_readings(windows: &[Vec<Vec<(char, f32)>>]) -> Readings {
    let mut out = [0f32; 4];
    for w in windows {
        for (k, r) in w.iter().enumerate().take(4) {
            out[k] += score(r);
        }
    }
    out
}

/// Greedy CTC decoding of the recogniser's output (`shape`: windows, steps, classes): per window,
/// the characters with their probabilities.
/// Nothing unless the output keeps the recogniser's contract ([`ctc_contract`]).
fn ctc_decode(shape: &[usize], p: &[f32]) -> Vec<Vec<(char, f32)>> {
    if !ctc_contract(shape, p.len()) {
        return vec![];
    }
    let (n, steps, classes) = (shape[0], shape[1], shape[2]);
    let dict: Vec<char> = DICT.chars().collect();
    (0..n)
        .map(|b| {
            let mut r = vec![];
            let mut prev = 0;
            for t in 0..steps {
                let row = &p[(b * steps + t) * classes..(b * steps + t + 1) * classes];
                let (i, pr) =
                    row.iter().enumerate().fold(
                        (0, f32::MIN),
                        |m, (i, v)| {
                            if *v > m.1 { (i, *v) } else { m }
                        },
                    );
                if i != 0 && i != prev {
                    r.push((dict.get(i - 1).copied().unwrap_or(' '), pr));
                }
                prev = i;
            }
            r
        })
        .collect()
}

/// A word counts from this mean probability. Real edge print reads at 0.75–0.99 on the test roll;
/// texture and holder edges read as "2019" and the like at 0.5–0.65 (DSC_0273, mirrored, read as
/// "2019" the right way round).
pub const WORD_CONFIDENCE: f32 = 0.7;

/// A reading's worth: per word, confidence (mean probability) × characters, for words of two or
/// more characters read at [`WORD_CONFIDENCE`] or more. Edge print is capitals and digits (stock names, frame
/// numbers), so a word is a run of those: a mirrored or turned print reads as lower-case look-alikes
/// ("ItOKD Hb2 b" for "ILFORD HP5 P" turned and mirrored), which do not count.
pub fn score(r: &[(char, f32)]) -> f32 {
    let mut s = 0.0;
    for word in r.split(|(c, _)| !(c.is_ascii_uppercase() || c.is_ascii_digit())) {
        if word.len() >= 2 {
            let conf = word.iter().map(|(_, p)| p).sum::<f32>() / word.len() as f32;
            if conf >= WORD_CONFIDENCE {
                s += conf * word.len() as f32;
            }
        }
    }
    s
}

/// `Some(true)`: the text reads clearly better mirrored; `Some(false)`: clearly better as scanned
/// (turned or not); `None`: no clear reading. Clear: more than twice the other side's reading
/// plus 3.
pub fn mirrored(r: &Readings) -> Option<bool> {
    let (as_is, mir) = (r[0].max(r[1]), r[2].max(r[3]));
    if mir > 2.0 * as_is + 3.0 {
        Some(true)
    } else if as_is > 2.0 * mir + 3.0 {
        Some(false)
    } else {
        None
    }
}

/// The text detector's input (PaddleOCR's PP-OCRv4 mobile detector, Apache-2.0): a frame fitted
/// into 960 × 640 (multiples of 32), top-left.
const DW: usize = 960;
const DH: usize = 640;

/// The text detector (D84), loaded once.
pub struct TextDetector(Plan);

impl TextDetector {
    pub fn load(path: &Path) -> TractResult<TextDetector> {
        let plan = tract_onnx::onnx()
            .model_for_path(path)?
            .with_input_fact(0, f32::fact([1, 3, DH, DW]).into())?
            .into_optimized()?
            .into_runnable()?;
        // the probability map, one value per input pixel
        let out = plan.run(tvec!(Tensor::zero::<f32>(&[1, 3, DH, DW])?.into()))?;
        let o = out
            .first()
            .ok_or_else(|| TractError::msg("detector: no output"))?
            .to_plain_array_view::<f32>()?;
        if o.len() != DH * DW {
            return Err(TractError::msg(format!(
                "detector output {:?}, not [1, 1, {DH}, {DW}]",
                o.shape()
            )));
        }
        Ok(TextDetector(plan))
    }

    /// `$NEGCRAFT_MODELS/PP-OCRv4_mobile_det.onnx`, else the source tree's `assets/models`.
    pub fn default_path() -> PathBuf {
        let dir = std::env::var_os("NEGCRAFT_MODELS")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/models"));
        dir.join("PP-OCRv4_mobile_det.onnx")
    }

    /// The default model (`None` when it is missing: no scene text is read).
    pub fn shared() -> Option<&'static TextDetector> {
        static M: OnceLock<Option<TextDetector>> = OnceLock::new();
        M.get_or_init(|| TextDetector::load(&Self::default_path()).ok())
            .as_ref()
    }

    /// Text boxes in a grey frame (its pixels): DB post-processing as PaddleOCR's (probability over
    /// 0.3, a box's mean over 0.6, grown by area × 1.5 / perimeter), each region's rectangle along
    /// its principal axis (a slanted line, a banner, reads along its slant).
    pub fn boxes(&self, g: &crate::orient::Gray) -> Vec<TextBox> {
        self.boxes_checked(g).unwrap_or_default()
    }

    /// [`Self::boxes`], `None` past [`MAX_BOXES`] (an over-full map: abstain, not a partial
    /// reading).
    pub fn boxes_checked(&self, g: &crate::orient::Gray) -> Option<Vec<TextBox>> {
        if g.w == 0 || g.h == 0 || g.px.len() < g.w * g.h {
            return Some(vec![]);
        }
        let s = (DW as f32 / g.w as f32).min(DH as f32 / g.h as f32);
        let (w, h) = (
            ((g.w as f32 * s) as usize).clamp(1, DW),
            ((g.h as f32 * s) as usize).clamp(1, DH),
        );
        let (mean, std) = ([0.485f32, 0.456, 0.406], [0.229f32, 0.224, 0.225]);
        let mut v = vec![0f32; 3 * DH * DW];
        for c in 0..3 {
            let pad = (0.0 - mean[c]) / std[c];
            v[c * DH * DW..(c + 1) * DH * DW].fill(pad);
        }
        for y in 0..h {
            for x in 0..w {
                let (sx, sy) = (
                    ((x as f32 + 0.5) / s) as usize,
                    ((y as f32 + 0.5) / s) as usize,
                );
                let p = g.px[sy.min(g.h - 1) * g.w + sx.min(g.w - 1)] as f32 / 255.0;
                for c in 0..3 {
                    v[(c * DH + y) * DW + x] = (p - mean[c]) / std[c];
                }
            }
        }
        let Ok(t) = tract_ndarray::Array4::from_shape_vec((1, 3, DH, DW), v) else {
            return Some(vec![]);
        };
        let Ok(out) = self.0.run(tvec!(Tensor::from(t).into())) else {
            return Some(vec![]);
        };
        let Ok(o) = out[0].to_plain_array_view::<f32>() else {
            return Some(vec![]);
        };
        let Some(p) = o.as_slice() else {
            return Some(vec![]);
        };
        if p.len() < DH * DW {
            return Some(vec![]);
        }
        boxes_from_map(p, w, h, s, g)
    }
}

/// Text boxes a tile or a frame may hold: past it, scene text abstains (a map of specks gave ~17,000
/// boxes).
pub const MAX_BOXES: usize = 300;

/// DB post-processing of the detector's probability map `p` ([`DW`] × [`DH`], the frame's `w` × `h`
/// of it at scale `s`): the text boxes in the frame's pixels.
fn boxes_from_map(
    p: &[f32],
    w: usize,
    h: usize,
    s: f32,
    g: &crate::orient::Gray,
) -> Option<Vec<TextBox>> {
    let mask: Vec<bool> = (0..DH * DW)
        .map(|i| i % DW < w && i / DW < h && p[i] > 0.3)
        .collect();
    let mut seen = vec![false; DH * DW];
    let mut boxes = vec![];
    for start in 0..DH * DW {
        if !mask[start] || seen[start] {
            continue;
        }
        let mut px = vec![];
        let mut sum = 0f32;
        let mut stack = vec![start];
        seen[start] = true;
        while let Some(i) = stack.pop() {
            let (x, y) = (i % DW, i / DW);
            px.push((x as f32 + 0.5, y as f32 + 0.5));
            sum += p[i];
            for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                if nx < 0 || ny < 0 || nx >= DW as i32 || ny >= DH as i32 {
                    continue;
                }
                let j = ny as usize * DW + nx as usize;
                if mask[j] && !seen[j] {
                    seen[j] = true;
                    stack.push(j);
                }
            }
        }
        let n = px.len() as f32;
        if px.len() < 12 || sum / n <= 0.6 {
            continue;
        }
        if let Some(b) = TextBox::around(&px, 1.0 / s, g) {
            boxes.push(b);
            // past the budget: abstain, not a partial reading
            if boxes.len() > MAX_BOXES {
                return None;
            }
        }
    }
    Some(boxes)
}

impl TextDetector {
    /// [`TextDetector::boxes`] over a frame larger than the detector's input, in tiles of the
    /// input's size overlapping by a quarter (small text, a shirt's print, is found at the frame's
    /// full resolution); boxes found twice in an overlap are kept once.
    pub fn boxes_tiled(&self, g: &crate::orient::Gray) -> Vec<TextBox> {
        self.boxes_tiled_checked(g).unwrap_or_default()
    }

    /// [`Self::boxes_tiled`], `None` when a tile or the frame is past [`MAX_BOXES`].
    pub fn boxes_tiled_checked(&self, g: &crate::orient::Gray) -> Option<Vec<TextBox>> {
        tiled(g, |t| self.boxes_checked(t))
    }
}

/// `per_tile` over `g` in tiles of the detector's input, overlapping by a quarter, its boxes back
/// in `g`'s pixels, boxes found twice in an overlap kept once; `None` when `per_tile` is over
/// budget on a tile or the frame is past [`MAX_BOXES`].
fn tiled(
    g: &crate::orient::Gray,
    per_tile: impl Fn(&crate::orient::Gray) -> Option<Vec<TextBox>>,
) -> Option<Vec<TextBox>> {
    if g.w == 0 || g.h == 0 || g.px.len() < g.w * g.h {
        return Some(vec![]);
    }
    let starts = |len: usize, tile: usize| -> Vec<usize> {
        if len <= tile {
            return vec![0];
        }
        let step = tile * 3 / 4;
        let n = (len - tile).div_ceil(step);
        (0..=n).map(|i| (i * step).min(len - tile)).collect()
    };
    let mut out: Vec<TextBox> = vec![];
    for &y0 in &starts(g.h, DH) {
        for &x0 in &starts(g.w, DW) {
            let (w, h) = (DW.min(g.w), DH.min(g.h));
            let tile = crate::orient::Gray {
                w,
                h,
                px: (0..h)
                    .flat_map(|y| {
                        g.px[(y0 + y) * g.w + x0..(y0 + y) * g.w + x0 + w]
                            .iter()
                            .copied()
                    })
                    .collect(),
            };
            // a tile over budget silences the frame (read as empty,
            // the tile beside it decided alone)
            for mut b in per_tile(&tile)? {
                b.centre = [b.centre[0] + x0 as f32, b.centre[1] + y0 as f32];
                // the same box from the tile beside: about the same place and size
                let dup = out.iter().any(|o| {
                    let d = (o.centre[0] - b.centre[0]).hypot(o.centre[1] - b.centre[1]);
                    d < 0.25 * o.thick.max(b.thick)
                        && (o.len - b.len).abs() < 0.25 * o.len.max(b.len)
                });
                if !dup {
                    out.push(b);
                }
            }
            if out.len() > MAX_BOXES {
                return None;
            }
        }
    }
    Some(out)
}

/// A text box (D84): a rectangle along a line of text, in the grey frame's pixels: its centre,
/// the unit direction the line runs (left to right as drawn when read as is), its length along
/// that direction and its thickness across it.
#[derive(Clone, Copy, Debug)]
pub struct TextBox {
    pub centre: [f32; 2],
    pub dir: [f32; 2],
    pub len: f32,
    pub thick: f32,
}

impl TextBox {
    /// The rectangle along a region's principal axis that holds its pixels (detector pixels,
    /// scaled by `to_frame`), grown by area × 1.5 / perimeter as PaddleOCR's unclip; `None` when
    /// thinner than 3 detector pixels.
    fn around(px: &[(f32, f32)], to_frame: f32, g: &crate::orient::Gray) -> Option<TextBox> {
        let n = px.len() as f32;
        let (mx, my) = px
            .iter()
            .fold((0.0, 0.0), |a, p| (a.0 + p.0 / n, a.1 + p.1 / n));
        let (mut sxx, mut syy, mut sxy) = (0f32, 0f32, 0f32);
        for &(x, y) in px {
            let (dx, dy) = (x - mx, y - my);
            sxx += dx * dx;
            syy += dy * dy;
            sxy += dx * dy;
        }
        let a = 0.5 * (2.0 * sxy).atan2(sxx - syy);
        // the line runs rightwards, or downwards when upright (either way the four readings
        // cover the other)
        let (mut c, mut si) = (a.cos(), a.sin());
        if c < 0.0 || (c.abs() < 1e-6 && si < 0.0) {
            (c, si) = (-c, -si);
        }
        let (mut u0, mut u1, mut v0, mut v1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for &(x, y) in px {
            let (dx, dy) = (x - mx, y - my);
            let (u, v) = (dx * c + dy * si, -dx * si + dy * c);
            (u0, u1, v0, v1) = (u0.min(u), u1.max(u), v0.min(v), v1.max(v));
        }
        // pixel centres: the rectangle reaches half a pixel beyond them
        let (l, t) = (u1 - u0 + 1.0, v1 - v0 + 1.0);
        if l.min(t) < 3.0 {
            return None;
        }
        let d = l * t * 1.5 / (2.0 * (l + t));
        let (cu, cv) = (0.5 * (u0 + u1), 0.5 * (v0 + v1));
        let centre = [
            (mx + cu * c - cv * si) * to_frame,
            (my + cu * si + cv * c) * to_frame,
        ];
        let b = TextBox {
            centre,
            dir: [c, si],
            len: (l + 2.0 * d) * to_frame,
            thick: (t + 2.0 * d) * to_frame,
        };
        let [x0, y0, x1, y1] = b.bounds(g);
        (x1 > x0 && y1 > y0).then_some(b)
    }

    /// The axis-aligned bounds ([x0, y0, x1, y1]) of the part inside the frame.
    pub fn bounds(&self, g: &crate::orient::Gray) -> [usize; 4] {
        let (hx, hy) = (
            0.5 * (self.len * self.dir[0].abs() + self.thick * self.dir[1].abs()),
            0.5 * (self.len * self.dir[1].abs() + self.thick * self.dir[0].abs()),
        );
        let f = |v: f32, max: usize| (v.max(0.0) as usize).min(max);
        [
            f(self.centre[0] - hx, g.w),
            f(self.centre[1] - hy, g.h),
            f(self.centre[0] + hx, g.w),
            f(self.centre[1] + hy, g.h),
        ]
    }

    /// The box's pixels as a band along its line (row-major, `len` × `thick` rounded; nearest
    /// pixel, the frame's edge clamped): a turn of the frame, never a mirror.
    pub fn band(&self, g: &crate::orient::Gray) -> (Vec<f32>, usize, usize) {
        let (lw, lh) = (self.len.round() as usize, self.thick.round() as usize);
        let [c, s] = self.dir;
        let band = (0..lw * lh)
            .map(|i| {
                let (u, v) = (
                    (i % lw) as f32 + 0.5 - 0.5 * lw as f32,
                    (i / lw) as f32 + 0.5 - 0.5 * lh as f32,
                );
                // along the line `dir`, across it `dir` turned a quarter clockwise on screen
                let (x, y) = (
                    self.centre[0] + u * c - v * s,
                    self.centre[1] + u * s + v * c,
                );
                let (x, y) = (
                    (x.max(0.0) as usize).min(g.w - 1),
                    (y.max(0.0) as usize).min(g.h - 1),
                );
                g.px[y * g.w + x] as f32
            })
            .collect();
        (band, lw, lh)
    }
}

/// One scene word read (D84): the reading way (0 as drawn, 1 turned, 2 mirrored, 3 mirrored and
/// turned, of the box's band), whether read as dark text on a light ground, the text, its mean
/// probability and the box's bounds.
#[derive(Clone, Debug)]
pub struct SceneWord {
    pub way: usize,
    pub dark: bool,
    pub text: String,
    /// The mean of [`Self::probs`].
    pub conf: f32,
    /// Each character's probability.
    pub probs: Vec<f32>,
    pub b: [usize; 4],
}

/// Boxes that continue one another (about as thick, end to end along one line, a letter's gap
/// apart at most) joined into one box along the line through them: a banner or sign whose letters
/// the detector finds one by one (pennants, wide spacing) reads as a word.
pub fn lines(boxes: &[TextBox]) -> Vec<TextBox> {
    let n = boxes.len();
    let mut group: Vec<usize> = (0..n).collect();
    fn root(g: &mut [usize], mut i: usize) -> usize {
        while g[i] != i {
            g[i] = g[g[i]];
            i = g[i];
        }
        i
    }
    for i in 0..n {
        for j in i + 1..n {
            let (a, b) = (&boxes[i], &boxes[j]);
            let t = a.thick.max(b.thick);
            if a.thick.min(b.thick) < t / 1.6 {
                continue;
            }
            let (dx, dy) = (b.centre[0] - a.centre[0], b.centre[1] - a.centre[1]);
            // along and across the line through a
            let (u, v) = (
                (dx * a.dir[0] + dy * a.dir[1]).abs(),
                (-dx * a.dir[1] + dy * a.dir[0]).abs(),
            );
            if v <= 0.5 * t && u - 0.5 * (a.len + b.len) <= 0.6 * t {
                let (ri, rj) = (root(&mut group, i), root(&mut group, j));
                group[ri] = rj;
            }
        }
    }
    let mut members: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for i in 0..n {
        let r = root(&mut group, i);
        members.entry(r).or_default().push(i);
    }
    let mut out = vec![];
    for m in members.values().filter(|m| m.len() >= 2) {
        // the line: the members' centres' principal axis, weighted by length
        let w: f32 = m.iter().map(|&i| boxes[i].len).sum();
        let (mx, my) = m.iter().fold((0.0, 0.0), |a, &i| {
            let b = &boxes[i];
            (a.0 + b.centre[0] * b.len / w, a.1 + b.centre[1] * b.len / w)
        });
        let (mut sxx, mut syy, mut sxy) = (0f32, 0f32, 0f32);
        for &i in m {
            let b = &boxes[i];
            let (dx, dy) = (b.centre[0] - mx, b.centre[1] - my);
            sxx += b.len * dx * dx;
            syy += b.len * dy * dy;
            sxy += b.len * dx * dy;
        }
        let a = 0.5 * (2.0 * sxy).atan2(sxx - syy);
        let (mut c, mut s) = (a.cos(), a.sin());
        if c < 0.0 || (c.abs() < 1e-6 && s < 0.0) {
            (c, s) = (-c, -s);
        }
        // the members' corners along and across it
        let (mut u0, mut u1, mut v0, mut v1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for &i in m {
            let b = &boxes[i];
            let (bc, bs) = (b.dir[0], b.dir[1]);
            for (p, q) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
                let (x, y) = (
                    b.centre[0] + p * 0.5 * b.len * bc - q * 0.5 * b.thick * bs - mx,
                    b.centre[1] + p * 0.5 * b.len * bs + q * 0.5 * b.thick * bc - my,
                );
                let (u, v) = (x * c + y * s, -x * s + y * c);
                (u0, u1, v0, v1) = (u0.min(u), u1.max(u), v0.min(v), v1.max(v));
            }
        }
        let (cu, cv) = (0.5 * (u0 + u1), 0.5 * (v0 + v1));
        out.push(TextBox {
            centre: [mx + cu * c - cv * s, my + cu * s + cv * c],
            dir: [c, s],
            len: u1 - u0,
            thick: v1 - v0,
        });
    }
    out
}

/// Recogniser windows a frame may read, both polarities together.
pub const MAX_WINDOWS: usize = 600;

/// Whether reading `boxes` stays within [`MAX_BOXES`] (twice: the boxes and the lines joined from
/// them) and [`MAX_WINDOWS`] (each box read in both polarities).
fn within_budget(boxes: &[TextBox]) -> bool {
    let mut windows = 0;
    for tb in boxes {
        if tb.len < 8.0 || tb.thick < 8.0 {
            continue;
        }
        windows += 2 * window_count(tb.len.round() as usize, tb.thick.round() as usize);
    }
    boxes.len() <= 2 * MAX_BOXES && windows <= MAX_WINDOWS
}

/// Every word read in the frame's text boxes and the lines they join into ([`lines`]), each read
/// four ways in both polarities; nothing past the budget ([`within_budget`]).
pub fn scene_words(det: &TextDetector, rec: &TextModel, g: &crate::orient::Gray) -> Vec<SceneWord> {
    let mut out = vec![];
    let Some(mut boxes) = det.boxes_tiled_checked(g) else {
        return out;
    };
    boxes.extend(lines(&boxes));
    if !within_budget(&boxes) {
        return out;
    }
    for tb in boxes {
        if tb.len < 8.0 || tb.thick < 8.0 {
            continue;
        }
        let b = tb.bounds(g);
        let (band, lw, lh) = tb.band(g);
        for dark in [true, false] {
            for win in rec.read_windows(&band, lw, lh, dark) {
                for (k, r) in win.iter().enumerate() {
                    for word in r.split(|(c, _)| !c.is_ascii_alphanumeric()) {
                        if word.is_empty() {
                            continue;
                        }
                        out.push(SceneWord {
                            way: k,
                            dark,
                            text: word.iter().map(|c| c.0).collect(),
                            conf: word.iter().map(|c| c.1).sum::<f32>() / word.len() as f32,
                            probs: word.iter().map(|c| c.1).collect(),
                            b,
                        });
                    }
                }
            }
        }
    }
    out
}

/// Film-brand and edge-print words, beside the English list.
const FILM_WORDS: &[&str] = &[
    "KODAK",
    "ILFORD",
    "FUJI",
    "FUJIFILM",
    "FUJICOLOR",
    "AGFA",
    "AGFAPHOTO",
    "PORTRA",
    "EKTAR",
    "EKTACHROME",
    "KODACHROME",
    "TMAX",
    "TRIX",
    "DELTA",
    "VELVIA",
    "PROVIA",
    "SUPERIA",
    "CINESTILL",
    "LOMOGRAPHY",
    "FOMAPAN",
    "ROLLEI",
    "ULTRAMAX",
    "COLORPLUS",
    "GOLD",
    "PLUS",
    "SAFETY",
    "FILM",
];

/// English words (`$NEGCRAFT_MODELS/english_words.txt`: SCOWL levels 10–50, upper case, one per
/// line; `assets/MODELS.md`), loaded once; `None` when missing (no scene text is read).
pub fn words() -> Option<&'static std::collections::HashSet<String>> {
    static W: OnceLock<Option<std::collections::HashSet<String>>> = OnceLock::new();
    W.get_or_init(|| {
        let dir = std::env::var_os("NEGCRAFT_MODELS")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/models"));
        let text = std::fs::read_to_string(dir.join("english_words.txt")).ok()?;
        let mut set: std::collections::HashSet<String> =
            text.lines().map(|l| l.trim().to_string()).collect();
        set.extend(FILM_WORDS.iter().map(|w| w.to_string()));
        Some(set)
    })
    .as_ref()
}

/// A scene word counts from this many letters and this mean probability, and only when it is a
/// word (D84): mirrored or turned text reads as look-alike letters at high confidence ("SEYD" for
/// a mirrored "READ" turned upside down, 0.94), which a word list tells apart.
pub const SCENE_LETTERS: usize = 4;
pub const SCENE_CONFIDENCE: f32 = 0.8;

/// The words of [`SCENE_LETTERS`] or more letters in `dict` (upper case) in a run read: the run
/// whole, else its pieces split where a small letter meets a capital ("EtVOILA" for a sign's
/// "Et VOILA").
pub fn scene_pieces(text: &str, dict: &std::collections::HashSet<String>) -> Vec<String> {
    scene_piece_spans(text, dict)
        .into_iter()
        .map(|p| p.2)
        .collect()
}

/// [`scene_pieces`] with where each is in the run: its characters `start..end`.
fn scene_piece_spans(
    text: &str,
    dict: &std::collections::HashSet<String>,
) -> Vec<(usize, usize, String)> {
    let word = |t: &str| {
        let t = t.to_ascii_uppercase();
        (t.len() >= SCENE_LETTERS
            && t.chars().all(|c| c.is_ascii_alphabetic())
            && dict.contains(&t))
        .then_some(t)
    };
    let c: Vec<char> = text.chars().collect();
    if let Some(w) = word(text) {
        return vec![(0, c.len(), w)];
    }
    let mut out = vec![];
    let mut start = 0;
    for i in 1..=c.len() {
        if i == c.len() || (c[i - 1].is_ascii_lowercase() && c[i].is_ascii_uppercase()) {
            let piece: String = c[start..i].iter().collect();
            out.extend(word(&piece).map(|w| (start, i, w)));
            start = i;
        }
    }
    out
}

/// Letters of a run read that are words ([`scene_pieces`]).
pub fn scene_letters(text: &str, dict: &std::collections::HashSet<String>) -> usize {
    scene_pieces(text, dict).iter().map(String::len).sum()
}

/// The frame's scene text read four ways (as drawn, turned, mirrored, mirrored-turned): per way,
/// Σ confidence × letters of the words that count, each word once, a word's confidence its own
/// letters' mean probability.
pub fn scene_readings(det: &TextDetector, rec: &TextModel, g: &crate::orient::Gray) -> Readings {
    let Some(dict) = words() else {
        return [0f32; 4];
    };
    scene_word_readings(&scene_words(det, rec, g), dict)
}

/// [`scene_readings`] of the words read.
pub fn scene_word_readings(
    words: &[SceneWord],
    dict: &std::collections::HashSet<String>,
) -> Readings {
    let mut out = [0f32; 4];
    // each word once per way, at its best: overlapping windows, both polarities, a box and the
    // line it joins all read the same word
    let mut best: std::collections::HashMap<(usize, String), f32> = Default::default();
    for w in words {
        // a piece at its own letters' confidence, not the run's (a
        // word read at 0.10 after a prefix read at 0.99 took the run's 0.84)
        for (a, b, piece) in scene_piece_spans(&w.text, dict) {
            let Some(p) = w.probs.get(a..b).filter(|p| !p.is_empty()) else {
                continue;
            };
            let conf = p.iter().sum::<f32>() / p.len() as f32;
            if conf < SCENE_CONFIDENCE {
                continue;
            }
            let v = conf * piece.len() as f32;
            let e = best.entry((w.way, piece)).or_default();
            *e = e.max(v);
        }
    }
    for ((way, _), v) in best {
        out[way] += v;
    }
    out
}

#[cfg(test)]
mod contract_tests {
    use super::*;

    #[test]
    fn unexpected_recogniser_outputs_read_nothing() {
        // five windows ([5, 1, 97]) indexed past the four readings
        let classes = CLASSES;
        let mut p = vec![0f32; 5 * classes];
        for b in 0..5 {
            p[b * classes + 11] = 0.9; // "A"
        }
        let windows = ctc_decode(&[5, 1, classes], &p);
        assert_eq!(sum_readings(&[windows]), [0.0; 4]);
        // fewer values than the shape says, or another dictionary: nothing
        assert!(ctc_decode(&[4, 2, classes], &p[..classes]).is_empty());
        assert!(ctc_decode(&[4, 1, classes + 1], &vec![0.0; 4 * (classes + 1)]).is_empty());
        // the contract holds: read
        let ok = vec![0f32; 4 * 3 * classes];
        assert_eq!(ctc_decode(&[4, 3, classes], &ok).len(), 4);
    }

    #[test]
    fn a_map_full_of_specks_stays_within_budget() {
        // 5 × 5 islands every 6 px gave ~16,960 boxes and 143.8M pair
        // checks in `lines`
        let mut p = vec![0f32; DH * DW];
        for y in 0..DH {
            for x in 0..DW {
                if x % 6 < 5 && y % 6 < 5 {
                    p[y * DW + x] = 0.9;
                }
            }
        }
        let g = crate::orient::Gray {
            w: DW,
            h: DH,
            px: vec![128; DW * DH],
        };
        let t = std::time::Instant::now();
        let b = boxes_from_map(&p, DW, DH, 1.0, &g);
        assert!(b.is_none(), "{:?} boxes", b.map(|b| b.len()));
        assert!(t.elapsed().as_secs_f64() < 5.0, "{:?}", t.elapsed());
        // a frame's worth of long thin lines: too many windows to read
        let line = TextBox {
            centre: [480.0, 320.0],
            dir: [1.0, 0.0],
            len: 900.0,
            thick: 8.0,
        };
        assert_eq!(window_count(900, 8), 23);
        assert!(within_budget(&[line; 13]));
        assert!(!within_budget(&[line; 14]));
        assert!(!within_budget(&vec![
            TextBox { len: 4.0, ..line };
            2 * MAX_BOXES + 1
        ]));
    }

    #[test]
    fn one_tile_over_budget_silences_the_frame() {
        // an over-full tile read as empty, so the tile beside it
        // decided alone
        let g = crate::orient::Gray {
            w: 1500,
            h: DH,
            px: vec![128; 1500 * DH],
        };
        let word = TextBox {
            centre: [100.0, 100.0],
            dir: [1.0, 0.0],
            len: 120.0,
            thick: 30.0,
        };
        let calls = std::cell::Cell::new(0);
        let r = tiled(&g, |_| {
            calls.set(calls.get() + 1);
            // the first tile holds a word, the second is over budget
            if calls.get() == 1 {
                Some(vec![word])
            } else {
                None
            }
        });
        assert_eq!(calls.get(), 2);
        assert!(r.is_none(), "{r:?}");
        // both tiles within budget: each tile's word is read
        let r = tiled(&g, |_| Some(vec![word]));
        assert_eq!(r.map(|b| b.len()), Some(2));
    }

    #[test]
    fn a_long_edge_band_is_not_read_past_the_budget() {
        // edge-print bands skipped the scene budget; a 64,000 × 8 band
        // resampled to ~74 MB and ~1,600 recogniser batches
        let Some(m) = TextModel::shared() else {
            eprintln!("recogniser missing: skipped");
            return;
        };
        let (bw, bh) = (64_000, 8);
        let band: Vec<f32> = (0..bw * bh).map(|i| ((i % bw) / 7 % 2) as f32).collect();
        let t = std::time::Instant::now();
        let w = m.read_windows(&band, bw, bh, true);
        assert!(w.is_empty(), "{} windows", w.len());
        assert!(t.elapsed().as_secs_f64() < 2.0, "{:?}", t.elapsed());
        // a band within the budget is read
        let short: Vec<f32> = (0..2000 * 48)
            .map(|i| ((i % 2000) / 7 % 2) as f32)
            .collect();
        assert!(!m.read_windows(&short, 2000, 48, true).is_empty());
    }
}
