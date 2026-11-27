//! The handful of OpenCV operations `detect_v3.py` uses, reimplemented to match OpenCV 4.x results on
//! 8-bit single-channel images: `GaussianBlur` (as computed by OpenCV 4.13 + KleidiCV on arm64),
//! Otsu threshold, rectangular `morphologyEx` close/open on binary masks, and
//! `connectedComponentsWithStats` (8-connectivity).

/// 8-bit single-channel image, row-major.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

impl Gray {
    pub fn new(w: usize, h: usize) -> Gray {
        Gray {
            w,
            h,
            data: vec![0; w * h],
        }
    }
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> u8 {
        self.data[y * self.w + x]
    }
    /// Sub-image `[x0, x1) × [y0, y1)` (clamped).
    pub fn crop(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> Gray {
        let (x1, y1) = (x1.min(self.w), y1.min(self.h));
        let (x0, y0) = (x0.min(x1), y0.min(y1));
        let mut out = Gray::new(x1 - x0, y1 - y0);
        for y in y0..y1 {
            out.data[(y - y0) * out.w..(y - y0 + 1) * out.w]
                .copy_from_slice(&self.data[y * self.w + x0..y * self.w + x1]);
        }
        out
    }
}

/// OpenCV `BORDER_REFLECT_101` index (`gfedcb|abcdefgh|gfedcba`).
fn reflect101(i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let n = n as isize;
    let mut i = i;
    loop {
        if i < 0 {
            i = -i;
        } else if i >= n {
            i = 2 * n - 2 - i;
        } else {
            return i as usize;
        }
    }
}

/// OpenCV's round-half-to-even `cvRound`.
fn round_even(v: f64) -> i64 {
    let r = v.round();
    if (v - v.trunc()).abs() == 0.5 {
        (2.0 * (v / 2.0).round()) as i64
    } else {
        r as i64
    }
}

/// `getGaussianKernelBitExact` + `getGaussianKernelFixedPoint_ED` with 8 fraction bits (the kernel
/// OpenCV uses for 8-bit `GaussianBlur`, sigma derived from the size). Sums to 256.
pub fn gaussian_kernel_q8(n: usize) -> Vec<i64> {
    let n = n.max(1) | 1;
    let sigma = n as f64 * 0.15 + 0.35;
    let scale2x = -0.125 / (sigma * sigma);
    let n2 = (n - 1) / 2;
    let mut values = Vec::with_capacity(n2);
    let mut sum = 0.0f64;
    for i in 0..n2 {
        let x = 1 - n as i64 + 2 * i as i64;
        let t = ((x * x) as f64 * scale2x).exp();
        values.push(t);
        sum += t;
    }
    sum = sum * 2.0 + 1.0;
    let mul1 = 1.0 / sum;
    let mut out = vec![0i64; n];
    let mut err = 0.0f64;
    let mut fixed_sum = 0i64;
    for i in 0..n2 {
        let adj = values[i] * mul1 * 256.0 + err;
        let v0 = round_even(adj);
        err = adj - v0 as f64;
        out[i] = v0;
        out[n - 1 - i] = v0;
        fixed_sum += v0;
    }
    out[n2] = 256 - fixed_sum * 2;
    out
}

/// `cv2.GaussianBlur(src, (k, k), 0)` for 8-bit input, as the reference machine computes it: OpenCV 4.13 on
/// arm64 dispatches to the KleidiCV HAL, which runs the vertical pass first and rounds to 8 bits between
/// passes (`(Σ k·v + 128) >> 8` twice), with OpenCV's 8-fraction-bit kernel and `BORDER_REFLECT_101`.
/// Verified bit-exact against cv2 on the golden previews. (OpenCV's generic path, used without
/// KleidiCV, keeps 16 fraction bits instead and differs by ±1 on a few % of pixels.)
pub fn gaussian_blur(src: &Gray, k: usize) -> Gray {
    let ker = gaussian_kernel_q8(k);
    let r = (ker.len() / 2) as isize;
    let (w, h) = (src.w, src.h);
    let round8 = |s: i64| ((s + 128) >> 8).clamp(0, 255) as u8;
    let mut tmp = Gray::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mut s = 0i64;
            for (j, &kv) in ker.iter().enumerate() {
                s += kv * src.data[reflect101(y as isize + j as isize - r, h) * w + x] as i64;
            }
            tmp.data[y * w + x] = round8(s);
        }
    }
    let mut out = Gray::new(w, h);
    for y in 0..h {
        let row = &tmp.data[y * w..(y + 1) * w];
        for x in 0..w {
            let mut s = 0i64;
            for (j, &kv) in ker.iter().enumerate() {
                s += kv * row[reflect101(x as isize + j as isize - r, w)] as i64;
            }
            out.data[y * w + x] = round8(s);
        }
    }
    out
}

/// OpenCV `getThreshVal_Otsu_8u`.
pub fn otsu_threshold(src: &Gray) -> u8 {
    let mut h = [0u64; 256];
    for &v in &src.data {
        h[v as usize] += 1;
    }
    let n = src.data.len().max(1) as f64;
    let scale = 1.0 / n;
    let mut mu = 0.0f64;
    for (i, &c) in h.iter().enumerate() {
        mu += i as f64 * c as f64;
    }
    mu *= scale;
    let (mut mu1, mut q1) = (0.0f64, 0.0f64);
    let (mut max_sigma, mut max_val) = (0.0f64, 0usize);
    let eps = f32::EPSILON as f64;
    for (i, &c) in h.iter().enumerate() {
        let p_i = c as f64 * scale;
        mu1 *= q1;
        q1 += p_i;
        let q2 = 1.0 - q1;
        if q1.min(q2) < eps || q1.max(q2) > 1.0 - eps {
            continue;
        }
        mu1 = (mu1 + i as f64 * p_i) / q1;
        let mu2 = (mu - q1 * mu1) / q2;
        let sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2);
        if sigma > max_sigma {
            max_sigma = sigma;
            max_val = i;
        }
    }
    max_val as u8
}

/// `cv2.threshold(src, t, 255, THRESH_BINARY)`: 255 where `src > t`.
pub fn threshold_binary(src: &Gray, t: u8) -> Gray {
    Gray {
        w: src.w,
        h: src.h,
        data: src
            .data
            .iter()
            .map(|&v| if v > t { 255 } else { 0 })
            .collect(),
    }
}

/// One separable pass of a rectangular min/max on a binary (0/255) mask, along rows (`horizontal`) or
/// columns. Out-of-image samples are ignored (OpenCV's default morphology border).
fn morph_pass(src: &Gray, ksize: usize, dilate: bool, horizontal: bool) -> Gray {
    let (w, h) = (src.w, src.h);
    let (len, lines) = if horizontal { (w, h) } else { (h, w) };
    let r = ksize / 2;
    let mut out = Gray::new(w, h);
    let idx = |line: usize, i: usize| {
        if horizontal {
            line * w + i
        } else {
            i * w + line
        }
    };
    let mut prefix = vec![0u32; len + 1];
    for line in 0..lines {
        for i in 0..len {
            prefix[i + 1] = prefix[i] + (src.data[idx(line, i)] != 0) as u32;
        }
        for i in 0..len {
            let a = i.saturating_sub(r);
            let b = (i + r + 1).min(len);
            let ones = prefix[b] - prefix[a];
            let on = if dilate {
                ones > 0
            } else {
                ones as usize == b - a
            };
            out.data[idx(line, i)] = if on { 255 } else { 0 };
        }
    }
    out
}

/// Rectangular dilation (`dilate = true`) or erosion of a binary mask with a `k × k` kernel.
pub fn morph_rect(src: &Gray, k: usize, dilate: bool) -> Gray {
    morph_pass(&morph_pass(src, k, dilate, true), k, dilate, false)
}

/// `cv2.morphologyEx(src, MORPH_CLOSE, rect k×k)`.
pub fn close_rect(src: &Gray, k: usize) -> Gray {
    morph_rect(&morph_rect(src, k, true), k, false)
}

/// `cv2.morphologyEx(src, MORPH_OPEN, rect k×k)`.
pub fn open_rect(src: &Gray, k: usize) -> Gray {
    morph_rect(&morph_rect(src, k, false), k, true)
}

/// Statistics of one connected component (`CC_STAT_LEFT/TOP/WIDTH/HEIGHT/AREA`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Component {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    pub area: usize,
}

/// Foreground (non-zero) components with 8-connectivity, in OpenCV's label order (background excluded).
/// OpenCV's default 8-connectivity labelling scans 2 × 2 blocks, so labels follow each component's first
/// block in block-raster order (`(y / 2, x / 2)`), not its first pixel; this matters for equal-area ties
/// in `np.argmax`. Checked against cv2 on 300 random masks.
pub fn connected_components(src: &Gray) -> Vec<Component> {
    let (w, h) = (src.w, src.h);
    let mut label = vec![u32::MAX; w * h];
    let mut comps = Vec::new();
    let mut stack = Vec::new();
    for start in 0..w * h {
        if src.data[start] == 0 || label[start] != u32::MAX {
            continue;
        }
        let id = comps.len() as u32;
        let (mut x0, mut y0, mut x1, mut y1, mut area) =
            (usize::MAX, usize::MAX, 0usize, 0usize, 0usize);
        let mut first_block = (usize::MAX, usize::MAX);
        label[start] = id;
        stack.push(start);
        while let Some(p) = stack.pop() {
            let (x, y) = (p % w, p / w);
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
            area += 1;
            first_block = first_block.min((y / 2, x / 2));
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let (nx, ny) = (x as isize + dx, y as isize + dy);
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                        continue;
                    }
                    let q = ny as usize * w + nx as usize;
                    if src.data[q] != 0 && label[q] == u32::MAX {
                        label[q] = id;
                        stack.push(q);
                    }
                }
            }
        }
        comps.push((
            first_block,
            Component {
                x: x0,
                y: y0,
                w: x1 - x0 + 1,
                h: y1 - y0 + 1,
                area,
            },
        ));
    }
    comps.sort_by_key(|(k, _)| *k);
    comps.into_iter().map(|(_, c)| c).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_15_sums_to_256_and_is_symmetric() {
        let k = gaussian_kernel_q8(15);
        assert_eq!(k.iter().sum::<i64>(), 256);
        assert!((0..15).all(|i| k[i] == k[14 - i]));
        assert!(k[7] > k[6]);
    }

    #[test]
    fn blur_of_constant_is_constant() {
        let g = Gray {
            w: 20,
            h: 9,
            data: vec![77; 180],
        };
        assert_eq!(gaussian_blur(&g, 15), g);
    }

    #[test]
    fn reflect101_indices() {
        assert_eq!(reflect101(-1, 5), 1);
        assert_eq!(reflect101(-2, 5), 2);
        assert_eq!(reflect101(5, 5), 3);
        assert_eq!(reflect101(6, 5), 2);
    }

    #[test]
    fn otsu_splits_bimodal() {
        let mut d = vec![20u8; 500];
        d.extend(vec![200u8; 500]);
        let t = otsu_threshold(&Gray {
            w: 1000,
            h: 1,
            data: d,
        });
        assert!((20..200).contains(&t));
    }

    #[test]
    fn morphology_and_components() {
        // two blobs; a 1-px gap closes with k=3
        let mut g = Gray::new(12, 5);
        for y in 1..4 {
            for x in 1..5 {
                g.data[y * 12 + x] = 255;
            }
            for x in 6..10 {
                g.data[y * 12 + x] = 255;
            }
        }
        assert_eq!(connected_components(&g).len(), 2);
        let c = close_rect(&g, 3);
        let comps = connected_components(&c);
        assert_eq!(comps.len(), 1);
        // out-of-image samples are ignored by erosion, so the dilated border rows/columns survive (OpenCV)
        assert_eq!(
            (comps[0].x, comps[0].y, comps[0].w, comps[0].h),
            (0, 0, 10, 5)
        );
        // OpenCV label order: equal 40×40 squares at (40, 41) and (140, 40) → the left one is label 1
        let mut t = Gray::new(220, 200);
        for y in 41..81 {
            for x in 40..80 {
                t.data[y * 220 + x] = 255;
            }
        }
        for y in 40..80 {
            for x in 140..180 {
                t.data[y * 220 + x] = 255;
            }
        }
        let order: Vec<(usize, usize)> = connected_components(&t)
            .iter()
            .map(|c| (c.x, c.y))
            .collect();
        assert_eq!(order, vec![(40, 41), (140, 40)]);
        // a single pixel vanishes under opening
        let mut s = Gray::new(9, 9);
        s.data[40] = 255;
        assert!(open_rect(&s, 3).data.iter().all(|&v| v == 0));
    }
}
