//! Frame geometry from `detect_v3.py`: holder bbox (Otsu + morphology), sprocket-slot trimming for
//! masked-holder scans, and sprocket-band analysis for full-bleed strips. Line-for-line ports; boxes are
//! `(x0, y0, x1, y1)` with exclusive ends, in half-size preview pixels.

use crate::cv::{
    Gray, close_rect, connected_components, gaussian_blur, open_rect, otsu_threshold,
    threshold_binary,
};
use crate::stats::percentile_u8;

pub type BBox = (usize, usize, usize, usize);

/// `find_holder_bbox`: the largest bright component after Otsu + close/open (31 × 31), and a 0..1
/// confidence from its size and 3:2 aspect.
pub fn find_holder_bbox(gray: &Gray) -> (Option<BBox>, f64) {
    let (w, h) = (gray.w, gray.h);
    let blur = gaussian_blur(gray, 15);
    let mask = threshold_binary(&blur, otsu_threshold(&blur));
    let mask = open_rect(&close_rect(&mask, 31), 31);
    let comps = connected_components(&mask);
    // np.argmax: first maximum
    let mut best: Option<crate::cv::Component> = None;
    for c in comps {
        if best.is_none_or(|b| c.area > b.area) {
            best = Some(c);
        }
    }
    let Some(c) = best else { return (None, 0.0) };
    let aspect = c.w as f64 / c.h.max(1) as f64;
    let aspect_score = (1.0 - (aspect - 1.5).abs() / 1.5).max(0.0);
    let size_score = (c.area as f64 / (w * h).max(1) as f64 * 2.5).min(1.0);
    (
        Some((c.x, c.y, c.x + c.w, c.y + c.h)),
        (aspect_score + size_score) / 2.0,
    )
}

/// `_longest_run`: `[start, end)` of the first longest true run; `(0, 0)` if none.
pub fn longest_run(mask: &[bool]) -> (usize, usize) {
    let mut best = (0usize, 0usize);
    let mut found = false;
    let mut i = 0;
    while i < mask.len() {
        if mask[i] {
            let mut j = i;
            while j < mask.len() && mask[j] {
                j += 1;
            }
            if !found || j - i > best.1 - best.0 {
                best = (i, j);
                found = true;
            }
            i = j;
        } else {
            i += 1;
        }
    }
    best
}

/// Strip orientation of a full-bleed scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StripOrient {
    Horizontal,
    Vertical,
}

/// `detect_full_bleed_photo`: photo bbox between the sprocket bands, centre 3:2 frame along the strip.
pub fn detect_full_bleed_photo(gray: &Gray) -> (BBox, StripOrient) {
    let (w, h) = (gray.w, gray.h);
    let thresh = percentile_u8(&gray.data, 96.0).unwrap_or(255.0) as i64; // int(np.percentile(...))
    let mut row_count = vec![0usize; h];
    let mut col_count = vec![0usize; w];
    for y in 0..h {
        for x in 0..w {
            if gray.at(x, y) as i64 > thresh {
                row_count[y] += 1;
                col_count[x] += 1;
            }
        }
    }
    let sprocket_row: Vec<bool> = row_count
        .iter()
        .map(|&c| c as f64 / w as f64 > 0.04)
        .collect();
    let sprocket_col: Vec<bool> = col_count
        .iter()
        .map(|&c| c as f64 / h as f64 > 0.04)
        .collect();
    let count = |m: &[bool], a: usize, b: usize| {
        m[a.min(m.len())..b.min(m.len())]
            .iter()
            .filter(|&&v| v)
            .count() as i64
    };
    let (h25, h75) = ((h as f64 * 0.25) as usize, (h as f64 * 0.75) as usize);
    let (w25, w75) = ((w as f64 * 0.25) as usize, (w as f64 * 0.75) as usize);
    let h_score = count(&sprocket_row, 0, h25) + count(&sprocket_row, h75, h)
        - count(&sprocket_row, h25, h75);
    let v_score = count(&sprocket_col, 0, w25) + count(&sprocket_col, w75, w)
        - count(&sprocket_col, w25, w75);
    if h_score >= v_score {
        let photo_row: Vec<bool> = sprocket_row.iter().map(|v| !v).collect();
        let (mut y0, mut y1) = longest_run(&photo_row);
        if ((y1 - y0) as f64) < h as f64 * 0.25 {
            (y0, y1) = ((h as f64 * 0.20) as usize, (h as f64 * 0.80) as usize);
        }
        let photo_h = (y1 - y0) as i64;
        let photo_w = ((photo_h as f64 * 1.5) as i64).min(w as i64 - 40);
        let cx = (w / 2) as i64;
        let x0 = 20.max(cx - photo_w.div_euclid(2));
        let x1 = (w as i64 - 20).min(cx + photo_w.div_euclid(2));
        (
            (x0.max(0) as usize, y0, x1.max(0) as usize, y1),
            StripOrient::Horizontal,
        )
    } else {
        let photo_col: Vec<bool> = sprocket_col.iter().map(|v| !v).collect();
        let (mut x0, mut x1) = longest_run(&photo_col);
        if ((x1 - x0) as f64) < w as f64 * 0.25 {
            (x0, x1) = ((w as f64 * 0.20) as usize, (w as f64 * 0.80) as usize);
        }
        let photo_w = (x1 - x0) as i64;
        let photo_h = ((photo_w as f64 * 1.5) as i64).min(h as i64 - 40);
        let cy = (h / 2) as i64;
        let y0 = 20.max(cy - photo_h.div_euclid(2));
        let y1 = (h as i64 - 20).min(cy + photo_h.div_euclid(2));
        (
            (x0, y0.max(0) as usize, x1, y1.max(0) as usize),
            StripOrient::Vertical,
        )
    }
}

/// Trim leading/trailing "slot" lines (> 5 % saturated pixels) as `subtract_sprocket_region` does along
/// one axis. `slot[i]` per line; returns `[new0, new1)`.
fn trim_slots(slot: &[bool]) -> (usize, usize) {
    let n = slot.len();
    let mut new0 = 0usize;
    for i in 0..n {
        if slot[i] {
            new0 = i + 1;
        } else if i as i64 - new0 as i64 > 60 {
            break;
        }
    }
    let mut new1 = n;
    for i in (0..n).rev() {
        if slot[i] {
            new1 = i;
        } else if new1 as i64 - i as i64 > 60 {
            break;
        }
    }
    if (new1 as f64 - new0 as f64) < n as f64 * 0.5 {
        (0, n)
    } else {
        (new0, new1)
    }
}

/// `subtract_sprocket_region`: the negative-only bbox inside the holder.
pub fn subtract_sprocket_region(gray: &Gray, holder: BBox) -> BBox {
    let (hx0, hy0, hx1, hy1) = holder;
    if hy1 <= hy0 || hx1 <= hx0 {
        return holder;
    }
    let hg = gray.crop(hx0, hy0, hx1, hy1);
    let (hw, hh) = (hg.w, hg.h);
    let mut col = vec![0usize; hw];
    let mut row = vec![0usize; hh];
    for y in 0..hh {
        for x in 0..hw {
            if hg.at(x, y) > 200 {
                col[x] += 1;
                row[y] += 1;
            }
        }
    }
    let slot_col: Vec<bool> = col.iter().map(|&c| c as f64 / hh as f64 > 0.05).collect();
    let slot_row: Vec<bool> = row.iter().map(|&c| c as f64 / hw as f64 > 0.05).collect();
    let (nx0, nx1) = trim_slots(&slot_col);
    let (ny0, ny1) = trim_slots(&slot_row);
    (hx0 + nx0, hy0 + ny0, hx0 + nx1, hy0 + ny1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_run_first_max() {
        assert_eq!(longest_run(&[false, true, true, false, true, true]), (1, 3));
        assert_eq!(longest_run(&[false, false]), (0, 0));
        assert_eq!(longest_run(&[true, false, true, true, true]), (2, 5));
    }

    #[test]
    fn holder_bbox_of_bright_rectangle() {
        let mut g = Gray::new(300, 200);
        for y in 40..160 {
            for x in 50..230 {
                g.data[y * 300 + x] = 180;
            }
        }
        let (b, conf) = find_holder_bbox(&g);
        let (x0, y0, x1, y1) = b.unwrap();
        assert!(
            x0.abs_diff(50) <= 2
                && y0.abs_diff(40) <= 2
                && x1.abs_diff(230) <= 2
                && y1.abs_diff(160) <= 2,
            "{b:?}"
        );
        assert!(conf > 0.5);
    }
}
