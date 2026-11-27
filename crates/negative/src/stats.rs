//! numpy-compatible order statistics: `np.percentile` (default "linear" method) and `np.median`.

use std::cmp::Ordering;

fn cmp(a: &f32, b: &f32) -> Ordering {
    a.total_cmp(b)
}

/// numpy's `_lerp` (exact at both ends).
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    let d = b - a;
    if t >= 0.5 {
        b - d * (1.0 - t)
    } else {
        a + d * t
    }
}

/// `np.percentile(values, q)`. Reorders `values`. `None` when empty.
pub fn percentile_mut(values: &mut [f32], q: f64) -> Option<f64> {
    let n = values.len();
    if n == 0 {
        return None;
    }
    let idx = (q / 100.0).clamp(0.0, 1.0) * (n - 1) as f64;
    let lo = (idx.floor() as usize).min(n - 1);
    let t = idx - lo as f64;
    let (_, a, right) = values.select_nth_unstable_by(lo, cmp);
    let a = *a as f64;
    if right.is_empty() {
        return Some(a);
    }
    let b = right.iter().copied().min_by(cmp).map_or(a, |v| v as f64);
    Some(lerp(a, b, t))
}

/// `np.percentile` on a copy.
pub fn percentile(values: &[f32], q: f64) -> Option<f64> {
    percentile_mut(&mut values.to_vec(), q)
}

/// `np.median(values)`: mean of the two middle values for even counts. Reorders `values`.
pub fn median_mut(values: &mut [f32]) -> Option<f64> {
    let n = values.len();
    if n == 0 {
        return None;
    }
    let (left, m, _) = values.select_nth_unstable_by(n / 2, cmp);
    let m = *m as f64;
    if n % 2 == 1 {
        return Some(m);
    }
    let l = left.iter().copied().max_by(cmp).map_or(m, |v| v as f64);
    Some((l + m) / 2.0)
}

/// Histogram of 8-bit values.
pub fn histogram_u8(data: &[u8]) -> [u64; 256] {
    let mut h = [0u64; 256];
    for &v in data {
        h[v as usize] += 1;
    }
    h
}

/// The `k`-th smallest value (0-based) from a histogram.
fn kth_u8(h: &[u64; 256], k: u64) -> f64 {
    let mut acc = 0u64;
    for (v, &c) in h.iter().enumerate() {
        acc += c;
        if acc > k {
            return v as f64;
        }
    }
    255.0
}

/// `np.percentile(u8_array, q)`.
pub fn percentile_u8(data: &[u8], q: f64) -> Option<f64> {
    let n = data.len() as u64;
    if n == 0 {
        return None;
    }
    let h = histogram_u8(data);
    let idx = (q / 100.0).clamp(0.0, 1.0) * (n - 1) as f64;
    let lo = idx.floor() as u64;
    let t = idx - lo as f64;
    let a = kth_u8(&h, lo);
    let b = if lo + 1 < n { kth_u8(&h, lo + 1) } else { a };
    Some(lerp(a, b, t))
}

/// `np.median(u8_array)`.
pub fn median_u8(data: &[u8]) -> Option<f64> {
    let n = data.len() as u64;
    if n == 0 {
        return None;
    }
    let h = histogram_u8(data);
    if n % 2 == 1 {
        Some(kth_u8(&h, n / 2))
    } else {
        Some((kth_u8(&h, n / 2 - 1) + kth_u8(&h, n / 2)) / 2.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_numpy() {
        // np.percentile([1,2,3,4], 25) == 1.75; np.percentile(..., 90) == 3.7; np.median == 2.5
        let v = [4.0f32, 1.0, 3.0, 2.0];
        assert!((percentile(&v, 25.0).unwrap() - 1.75).abs() < 1e-12);
        assert!((percentile(&v, 90.0).unwrap() - 3.7).abs() < 1e-12);
        assert_eq!(percentile(&v, 100.0).unwrap(), 4.0);
        assert_eq!(percentile(&v, 0.0).unwrap(), 1.0);
        assert_eq!(median_mut(&mut v.to_vec()).unwrap(), 2.5);
        assert_eq!(median_mut(&mut [3.0f32, 1.0, 2.0]).unwrap(), 2.0);
        let u = [4u8, 1, 3, 2];
        assert!((percentile_u8(&u, 25.0).unwrap() - 1.75).abs() < 1e-12);
        assert_eq!(median_u8(&u).unwrap(), 2.5);
        assert_eq!(percentile(&[], 50.0), None);
    }
}
