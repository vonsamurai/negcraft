#!/usr/bin/env python3
"""Synthetic film-negative generator for independent NegCraft verification.

Our own forward model (no NLP data): a 24-patch chart plus gray ramp is
exposed onto a simulated film, then "scanned" as a 16-bit linear TIFF with a
film rebate around the image area.

Film model per stock type:
  c41  three layers with crosstalky spectral sensitivity, logistic H&D curves
       (gamma ~0.6), unwanted dye absorption, orange mask in the base.
  bw   single silver layer, neutral base, gamma ~0.65.
  e6   positive (slide) film: density falls with exposure, gamma ~1.6,
       clear base.

Writes <out>/<name>.tif (linear RGB, uint16) and <out>/<name>.json (truth:
patch layout in image-area-relative coordinates, true sRGB values).

Usage: synth_negative.py OUT_DIR
"""

import json
import sys
from pathlib import Path

import numpy as np
import tifffile

# Widely published approximate sRGB values of the 24-patch ColorChecker.
CHART = [
    ("dark_skin", (115, 82, 68)), ("light_skin", (194, 150, 130)),
    ("blue_sky", (98, 122, 157)), ("foliage", (87, 108, 67)),
    ("blue_flower", (133, 128, 177)), ("bluish_green", (103, 189, 170)),
    ("orange", (214, 126, 44)), ("purplish_blue", (80, 91, 166)),
    ("moderate_red", (193, 90, 99)), ("purple", (94, 60, 108)),
    ("yellow_green", (157, 188, 64)), ("orange_yellow", (224, 163, 46)),
    ("blue", (56, 61, 150)), ("green", (70, 148, 73)),
    ("red", (175, 54, 60)), ("yellow", (231, 199, 31)),
    ("magenta", (187, 86, 149)), ("cyan", (8, 133, 161)),
    ("white", (243, 243, 242)), ("neutral_8", (200, 200, 200)),
    ("neutral_65", (160, 160, 160)), ("neutral_5", (122, 122, 121)),
    ("neutral_35", (85, 85, 85)), ("black", (52, 52, 52)),
]
GRAYS = {"white", "neutral_8", "neutral_65", "neutral_5", "neutral_35", "black"}

IMG_W, IMG_H = 1800, 1200          # image area (3:2)
REBATE = 120                       # unexposed film border around image area
COLS, ROWS = 6, 4
CHART_Y0, CHART_Y1 = 0.08, 0.80    # chart band, relative to image height
RAMP_Y0, RAMP_Y1 = 0.86, 0.96      # gray ramp band


def srgb_to_linear(v):
    v = np.asarray(v, dtype=np.float64) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def build_scene():
    """Linear scene radiance plus truth layout (relative coordinates)."""
    scene = np.full((IMG_H, IMG_W, 3), 0.18, dtype=np.float64)
    patches = []
    cw = 1.0 / COLS
    ch = (CHART_Y1 - CHART_Y0) / ROWS
    for i, (name, rgb) in enumerate(CHART):
        r, c = divmod(i, COLS)
        # patch occupies 80% of its cell, centred
        x0 = (c + 0.1) * cw
        x1 = (c + 0.9) * cw
        y0 = CHART_Y0 + (r + 0.1) * ch
        y1 = CHART_Y0 + (r + 0.9) * ch
        scene[int(y0 * IMG_H):int(y1 * IMG_H), int(x0 * IMG_W):int(x1 * IMG_W)] = srgb_to_linear(rgb)
        patches.append({"name": name, "srgb": rgb, "gray": name in GRAYS,
                        "box": [x0, y0, x1, y1]})
    ramp = np.geomspace(0.01, 0.9, IMG_W)
    scene[int(RAMP_Y0 * IMG_H):int(RAMP_Y1 * IMG_H)] = ramp[None, :, None]
    return scene, patches


def logistic_hd(log_e, dmin, dmax, gamma, log_e_mid):
    """Smooth H&D curve: slope at midpoint equals gamma."""
    span = dmax - dmin
    k = 4.0 * gamma / span
    return dmin + span / (1.0 + np.exp(-k * (log_e - log_e_mid)))


def expose(scene, stock, stops):
    e = scene * (2.0 ** stops)
    if stock == "c41":
        sens = np.array([[0.88, 0.11, 0.01], [0.07, 0.85, 0.08], [0.01, 0.12, 0.87]])
        layer_e = np.einsum("ij,hwj->hwi", sens, e)
        log_e = np.log10(np.maximum(layer_e, 1e-6))
        gam = np.array([0.62, 0.58, 0.56])
        layers = np.stack([logistic_hd(log_e[..., k], 0.0, 2.2, gam[k], np.log10(0.6))
                           for k in range(3)], axis=-1)
        # unwanted absorptions: columns = dye layer (cyan, magenta, yellow)
        # rows = scanned channel (R, G, B)
        absorb = np.array([[1.00, 0.10, 0.02], [0.12, 1.00, 0.10], [0.04, 0.22, 1.00]])
        dens = np.einsum("ij,hwj->hwi", absorb, layers)
        base = np.array([0.22, 0.52, 0.78])       # orange mask + base fog
    elif stock == "bw":
        y = e @ np.array([0.2126, 0.7152, 0.0722])
        d = logistic_hd(np.log10(np.maximum(y, 1e-6)), 0.0, 2.2, 0.65, np.log10(0.6))
        dens = np.repeat(d[..., None], 3, axis=-1)
        base = np.array([0.20, 0.20, 0.21])
    elif stock == "e6":
        sens = np.array([[0.92, 0.08, 0.0], [0.05, 0.9, 0.05], [0.0, 0.08, 0.92]])
        layer_e = np.einsum("ij,hwj->hwi", sens, e)
        log_e = np.log10(np.maximum(layer_e, 1e-6))
        # positive: density falls with exposure
        dens = np.stack([3.2 - logistic_hd(log_e[..., k], 0.0, 3.1, 1.6, np.log10(0.18))
                         for k in range(3)], axis=-1)
        base = np.array([0.08, 0.08, 0.10])
    else:
        raise ValueError(stock)
    return dens, base


def scan(dens, base, backlight, scan_gain, rng):
    """Camera 'scan' of the film over a backlight, with rebate border."""
    H, W = IMG_H + 2 * REBATE, IMG_W + 2 * REBATE
    total = np.broadcast_to(base, (H, W, 3)).copy()
    total[REBATE:REBATE + IMG_H, REBATE:REBATE + IMG_W] += dens
    t = 10.0 ** (-total)
    img = t * np.asarray(backlight) * scan_gain
    img += rng.normal(0.0, 1.0, img.shape) * (1.5e-4 + 0.004 * img)  # read + shot-like noise
    return np.clip(img, 0.0, 1.0)


VARIANTS = [
    # name, stock, exposure stops, backlight RGB, scan gain
    ("c41_normal", "c41", 0.0, (1.00, 0.97, 0.90), 1.6),
    ("c41_under1", "c41", -1.0, (1.00, 0.97, 0.90), 1.6),
    ("c41_over2", "c41", 2.0, (1.00, 0.97, 0.90), 1.6),
    ("c41_coolback", "c41", 0.0, (0.88, 0.97, 1.00), 1.5),
    ("bw_normal", "bw", 0.0, (1.0, 1.0, 1.0), 1.4),
    ("bw_over1", "bw", 1.0, (1.0, 1.0, 1.0), 1.4),
    ("e6_normal", "e6", 0.0, (1.0, 0.98, 0.95), 1.0),
]


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scene, patches = build_scene()
    rng = np.random.default_rng(7)
    for name, stock, stops, backlight, gain in VARIANTS:
        dens, base = expose(scene, stock, stops)
        img = scan(dens, base, backlight, gain, rng)
        tifffile.imwrite(out / f"{name}.tif", (img * 65535 + 0.5).astype(np.uint16),
                         photometric="rgb")
        truth = {
            "name": name, "stock": stock, "exposure_stops": stops,
            "backlight": backlight, "rebate_px": REBATE,
            "image_area_px": [REBATE, REBATE, REBATE + IMG_W, REBATE + IMG_H],
            "patches": patches,
            "ramp_box": [0.0, RAMP_Y0, 1.0, RAMP_Y1],
            "note": "patch boxes are relative to the image area (inside the rebate)",
        }
        (out / f"{name}.json").write_text(json.dumps(truth, indent=1))
        print(name, img.shape, "min/max", img.min().round(4), img.max().round(4))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "synth")
