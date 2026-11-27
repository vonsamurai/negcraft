//! The photo of a scan without sprocket holes, found from the frame's own edges (D72): a 135 frame
//! is a 3:2 rectangle whose four sides are long straight steps in density (image against the
//! holder, the clear rebate or the gap to the next frame). On the test roll the holder and frame
//! detectors cut scans with a holder window, a strip in a holder or overexposed frames to part of
//! the photo, or took in the rebate, edge print and neighbouring frames; these edges place them.

use crate::stats::percentile_mut;
use lightcraft_raster::Rgb32f;

/// The search runs on a copy about this long (on its long side).
const LONG: usize = 754;
/// A step in log10 brightness per pixel (central difference, at [`LONG`]) that counts as an edge.
const EDGE: f32 = 0.08;
/// A candidate side: at least this share of the scan's middle 60 % is edge.
const LINE: f32 = 0.35;
/// Every side of the frame: at least this share of its inner 80 % is edge.
const SIDE: f32 = 0.5;
/// 135 frame aspect (36 × 24 mm), within ±8 %.
const ASPECT: f32 = 1.5;
const ASPECT_TOL: f32 = 0.08;

/// The edges' frame replaces a detector's crop only when they overlap less than this (IoU): a crop
/// that already agrees is kept as it is.
pub const REPLACE_BELOW: f64 = 0.95;

/// A holder crop trimmed to the edges' frame keeps at least this share of its area (D74).
pub const TRIM_KEEP: f64 = 0.7;

/// The holder's own frame `holder` trimmed to the edges' frame `edges` (D74): their intersection,
/// so the black border inside the holder window goes and a side the edges place outside the
/// holder crop (a part-exposed frame, the edges taking in blank film) stays. `None` when nothing
/// moves or the trim would take more than 30 % of the crop.
pub fn trim_within(edges: [f64; 4], holder: [f64; 4]) -> Option<[f64; 4]> {
    let t = [
        edges[0].max(holder[0]),
        edges[1].max(holder[1]),
        edges[2].min(holder[2]),
        edges[3].min(holder[3]),
    ];
    let area = |c: [f64; 4]| (c[2] - c[0]).max(0.0) * (c[3] - c[1]).max(0.0);
    (t != holder && area(t) >= TRIM_KEEP * area(holder)).then_some(t)
}

/// Intersection over union of two [l, t, r, b] crops.
pub fn iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let i = iw * ih;
    let u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i;
    if u > 0.0 { i / u } else { 0.0 }
}

/// Log brightness on a coarse grid.
struct Grid {
    w: usize,
    h: usize,
    l: Vec<f32>,
}

impl Grid {
    fn of(img: &Rgb32f) -> Grid {
        let k = img.width.max(img.height).div_ceil(LONG).max(1);
        let (w, h) = (img.width / k, img.height / k);
        let mut l = vec![0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0f32;
                for yy in y * k..(y + 1) * k {
                    for xx in x * k..(x + 1) * k {
                        acc += crate::luma(img.data[yy * img.width + xx]).clamp(0.0, 1.0);
                    }
                }
                l[y * w + x] = (acc / (k * k) as f32).max(1e-4).log10();
            }
        }
        Grid { w, h, l }
    }
    fn at(&self, x: usize, y: usize) -> f32 {
        self.l[y * self.w + x]
    }
}

/// Local maxima of a coverage profile at least `thr` (maxima within 3 cells merged).
fn lines(cov: &[f32], thr: f32) -> Vec<usize> {
    let mut c: Vec<usize> = vec![];
    for i in 1..cov.len().saturating_sub(1) {
        if cov[i] >= thr && cov[i] >= cov[i - 1] && cov[i] >= cov[i + 1] {
            match c.last_mut() {
                Some(last) if i - *last <= 3 => {
                    if cov[i] > cov[*last] {
                        *last = i;
                    }
                }
                _ => c.push(i),
            }
        }
    }
    c
}

fn mean(it: impl Iterator<Item = bool>) -> f32 {
    let (mut n, mut k) = (0usize, 0usize);
    for b in it {
        n += 1;
        k += b as usize;
    }
    if n == 0 { 0.0 } else { k as f32 / n as f32 }
}

fn median(mut v: Vec<f32>) -> f32 {
    percentile_mut(&mut v, 50.0).unwrap_or(0.0) as f32
}

/// The photo ([l, t, r, b] fractions of `img`, a negative scan without sprocket holes) inside the
/// frame's four edges: the rectangle whose sides are most completely edge and whose shape is
/// closest to 3:2, the largest of equals, at least 45 % of the scan along its long side and a quarter of its area. A clear-film
/// border just inside a side (the unexposed rebate, black in the positive) is left out when the
/// image is distinctly denser; then 0.5 % more is cut on each side for the soft edge. `None` when
/// no such rectangle is found.
pub fn frame_by_edges(img: &Rgb32f) -> Option<[f64; 4]> {
    let g = Grid::of(img);
    let (w, h) = (g.w, g.h);
    if w < 32 || h < 32 {
        return None;
    }
    // edges across x (vertical sides) and across y (horizontal sides), widened by one cell
    let mut ex = vec![false; w * h];
    let mut ey = vec![false; w * h];
    for y in 0..h {
        for x in 1..w - 1 {
            ex[y * w + x] = (g.at(x + 1, y) - g.at(x - 1, y)).abs() / 2.0 > EDGE;
        }
    }
    for y in 1..h - 1 {
        for x in 0..w {
            ey[y * w + x] = (g.at(x, y + 1) - g.at(x, y - 1)).abs() / 2.0 > EDGE;
        }
    }
    for y in 0..h {
        for x in (1..w).rev() {
            ex[y * w + x] |= ex[y * w + x - 1];
        }
    }
    for y in (1..h).rev() {
        for x in 0..w {
            ey[y * w + x] |= ey[(y - 1) * w + x];
        }
    }
    let exv = |x: usize, y0: usize, y1: usize| mean((y0..y1).map(|y| ex[y * w + x]));
    let eyh = |y: usize, x0: usize, x1: usize| mean((x0..x1).map(|x| ey[y * w + x]));
    let (my, mx) = ((h - 1) / 5, (w - 1) / 5);
    let colcov: Vec<f32> = (0..w).map(|x| exv(x, my, h - 1 - my)).collect();
    let rowcov: Vec<f32> = (0..h).map(|y| eyh(y, mx, w - 1 - mx)).collect();
    let cx = lines(&colcov, LINE);
    let cy = lines(&rowcov, LINE);
    let (wf, hf) = (w as f32, h as f32);
    let mut best: Option<(f32, usize, [usize; 4])> = None;
    for (i, &a) in cx.iter().enumerate() {
        for &b in &cx[i + 1..] {
            for (j, &c) in cy.iter().enumerate() {
                for &d in &cy[j + 1..] {
                    let (fw, fh) = ((b - a) as f32, (d - c) as f32);
                    if (fw >= fh && fw < 0.45 * wf)
                        || (fh > fw && fh < 0.45 * hf)
                        || fw * fh < 0.25 * wf * hf
                    {
                        continue;
                    }
                    let r = fw.max(fh) / fw.min(fh).max(1.0);
                    if (r / ASPECT - 1.0).abs() > ASPECT_TOL {
                        continue;
                    }
                    let (bw, bh) = (b - a, d - c);
                    let (iy0, iy1) = (c + bh / 10, d - bh / 10);
                    let (ix0, ix1) = (a + bw / 10, b - bw / 10);
                    let s = [
                        exv(a, iy0, iy1),
                        exv(b, iy0, iy1),
                        eyh(c, ix0, ix1),
                        eyh(d, ix0, ix1),
                    ];
                    if s.iter().any(|v| *v < SIDE) {
                        continue;
                    }
                    // a frame edge beats a holder edge just outside it: the truer 3:2 wins
                    let score: f32 = s.iter().sum::<f32>() - 2.0 * (r / ASPECT - 1.0).abs();
                    let area = bw * bh;
                    if best.is_none_or(|(bs, ba, _)| (score, area) > (bs, ba)) {
                        best = Some((score, area, [a, c, b, d]));
                    }
                }
            }
        }
    }
    let [a, c, b, d] = best?.2;
    let (bw, bh) = (b - a, d - c);
    let (iy0, iy1) = (c + bh / 10, d - bh / 10);
    let (ix0, ix1) = (a + bw / 10, b - bw / 10);
    // the clear film's level: the brightest of the frame
    let mut all: Vec<f32> = (c..d)
        .flat_map(|y| (a..b).map(move |x| (x, y)))
        .map(|(x, y)| g.at(x, y))
        .collect();
    let top = percentile_mut(&mut all, 99.5).unwrap_or(0.0) as f32;
    let inner = median(
        (c + bh / 5..d - bh / 5)
            .flat_map(|y| (a + bw / 5..b - bw / 5).map(move |x| (x, y)))
            .map(|(x, y)| g.at(x, y))
            .collect(),
    );
    let border = |v: Vec<f32>| {
        let near = mean(v.iter().map(|p| (p - top).abs() <= 0.2));
        (median(v) - top).abs() <= 0.15 && near >= 0.7
    };
    let col = |x: usize| (iy0..iy1).map(|y| g.at(x, y)).collect::<Vec<f32>>();
    let row = |y: usize| (ix0..ix1).map(|x| g.at(x, y)).collect::<Vec<f32>>();
    // from a side inward: past at most `skip` non-border lines to a border, then over it
    let trim =
        |get: &dyn Fn(usize) -> Vec<f32>, n0: usize, inward: bool, skip: usize, cap: usize| {
            let at = |i: usize| if inward { n0 + i } else { n0 - i };
            if inner > top - 0.3 {
                return n0;
            }
            let mut i = 0;
            while i < skip && !border(get(at(i))) {
                i += 1;
            }
            if i >= skip {
                return n0;
            }
            while i < cap && border(get(at(i))) {
                i += 1;
            }
            if i < cap { at(i) } else { n0 }
        };
    let (sx, sy) = (bw / 20, bh / 20);
    let (capx, capy) = (bw / 10, bh / 10);
    let na = trim(&col, a, true, sx, capx);
    let nb = trim(&col, b, false, sx, capx);
    let nc = trim(&row, c, true, sy, capy);
    let nd = trim(&row, d, false, sy, capy);
    let (ix, iy) = (0.005 * wf + 1.0, 0.005 * hf + 1.0);
    let f = [
        (na as f32 + ix) / wf,
        (nc as f32 + iy) / hf,
        (nb as f32 - ix) / wf,
        (nd as f32 - iy) / hf,
    ];
    (f[2] > f[0] && f[3] > f[1]).then(|| f.map(|v| (v as f64).clamp(0.0, 1.0)))
}
