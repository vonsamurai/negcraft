#!/usr/bin/env python3
"""Score a converted positive against synth_negative.py truth.

Usage: score.py TRUTH.json OUTPUT_IMAGE [--json]

The converter may crop (detection, border buffer), so patch boxes (relative
to the image area) are aligned by searching a small crop/offset grid that
maximises gray-ramp rank agreement. Metrics, in CIELAB (D65):

  gray_c_mean / gray_c_max   chroma of the 6 neutral patches (want small)
  gray_order                 Spearman of truth vs output L* on neutrals (want 1)
  all_order                  Spearman of truth vs output L* on all 24
  hue_err_mean / max         hue-angle error on patches with truth C* > 20
  chroma_ratio_median        output C* / truth C* on those patches
  clip_frac                  fraction of channel values at 0 or max
PASS thresholds are in THRESH and apply per stock type.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import spearmanr

try:
    import tifffile
except ImportError:  # pragma: no cover
    tifffile = None

THRESH = {
    "gray_c_mean": 4.0, "gray_c_max": 8.0, "gray_order": 0.999,
    "all_order": 0.90, "hue_err_mean": 15.0, "hue_err_max": 35.0,
    "chroma_lo": 0.55, "chroma_hi": 1.6, "clip_frac": 0.005,
}


def load(path):
    p = Path(path)
    if p.suffix.lower() in (".tif", ".tiff") and tifffile:
        a = tifffile.imread(p).astype(np.float64)
        a /= 65535.0 if a.max() > 255 else 255.0
    else:
        a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=-1)
    return a[..., :3]


def srgb_to_lab(rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], axis=-1)


def sample(img, box, crop, dx, dy):
    """Mean of the central 40% of a relative box after a crop/offset guess."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw, hh = (x1 - x0) * 0.2, (y1 - y0) * 0.2
    # map image-area relative coords into output coords given symmetric crop
    def mx(x): return ((x - crop) / (1 - 2 * crop) + dx) * W
    def my(y): return ((y - crop) / (1 - 2 * crop) + dy) * H
    xa, xb = int(mx(cx - hw)), int(mx(cx + hw))
    ya, yb = int(my(cy - hh)), int(my(cy + hh))
    if xa < 0 or ya < 0 or xb > W or yb > H or xb <= xa or yb <= ya:
        return None
    return img[ya:yb, xa:xb].reshape(-1, 3).mean(axis=0)


def align(img, truth):
    patches = truth["patches"]
    true_l = np.array([srgb_to_lab(np.array(p["srgb"]) / 255.0)[0] for p in patches])
    best = None
    for crop in np.arange(0.0, 0.071, 0.01):
        for dx in np.arange(-0.03, 0.031, 0.01):
            for dy in np.arange(-0.03, 0.031, 0.01):
                vals = [sample(img, p["box"], crop, dx, dy) for p in patches]
                if any(v is None for v in vals):
                    continue
                lab = srgb_to_lab(np.array(vals))
                # within-patch uniformity proxy: rank agreement of L*
                rho = spearmanr(true_l, lab[:, 0]).statistic
                if best is None or rho > best[0]:
                    best = (rho, crop, dx, dy, lab)
    return best


def hue_deg(a, b):
    return np.degrees(np.arctan2(b, a)) % 360


def score(truth_path, out_path):
    truth = json.loads(Path(truth_path).read_text())
    img = load(out_path)
    best = align(img, truth)
    if best is None:
        return {"error": "could not align patches"}
    _, crop, dx, dy, lab = best
    patches = truth["patches"]
    true_lab = srgb_to_lab(np.array([p["srgb"] for p in patches]) / 255.0)
    gray = np.array([p["gray"] for p in patches])
    c_out = np.hypot(lab[:, 1], lab[:, 2])
    c_true = np.hypot(true_lab[:, 1], true_lab[:, 2])
    chromatic = (c_true > 20) & ~gray
    herr = np.abs((hue_deg(lab[:, 1], lab[:, 2]) - hue_deg(true_lab[:, 1], true_lab[:, 2]) + 180) % 360 - 180)
    vals = (img * 255).round()
    m = {
        "align": {"crop": round(float(crop), 3), "dx": round(float(dx), 3), "dy": round(float(dy), 3)},
        "gray_c_mean": float(c_out[gray].mean()),
        "gray_c_max": float(c_out[gray].max()),
        "gray_order": float(spearmanr(true_lab[gray, 0], lab[gray, 0]).statistic),
        "all_order": float(spearmanr(true_lab[:, 0], lab[:, 0]).statistic),
        "clip_frac": float(((vals <= 0) | (vals >= 255)).mean()),
    }
    if truth["stock"] != "bw":
        m["hue_err_mean"] = float(herr[chromatic].mean())
        m["hue_err_max"] = float(herr[chromatic].max())
        m["chroma_ratio_median"] = float(np.median(c_out[chromatic] / c_true[chromatic]))
    fails = []
    if m["gray_c_mean"] > THRESH["gray_c_mean"]: fails.append("gray_c_mean")
    if m["gray_c_max"] > THRESH["gray_c_max"]: fails.append("gray_c_max")
    if m["gray_order"] < THRESH["gray_order"]: fails.append("gray_order")
    if m["all_order"] < THRESH["all_order"]: fails.append("all_order")
    if m["clip_frac"] > THRESH["clip_frac"]: fails.append("clip_frac")
    if truth["stock"] != "bw":
        if m["hue_err_mean"] > THRESH["hue_err_mean"]: fails.append("hue_err_mean")
        if m["hue_err_max"] > THRESH["hue_err_max"]: fails.append("hue_err_max")
        if not THRESH["chroma_lo"] <= m["chroma_ratio_median"] <= THRESH["chroma_hi"]:
            fails.append("chroma_ratio_median")
    m["pass"] = not fails
    m["fails"] = fails
    return m


if __name__ == "__main__":
    res = score(sys.argv[1], sys.argv[2])
    if "--json" in sys.argv:
        print(json.dumps(res))
    else:
        for k, v in res.items():
            print(f"{k:22s} {v if not isinstance(v, float) else round(v, 3)}")
