"""Harness self-test: a reasonable inversion must PASS, a naive one must FAIL."""
import json, sys
import numpy as np, tifffile
from PIL import Image
from pathlib import Path
from score import score

def reasonable(img, t):
    x0, y0, x1, y1 = t["image_area_px"]
    r = t["rebate_px"]
    base = img[r // 4: r // 2, x0:x1].reshape(-1, 3).mean(0)        # rebate sample
    a = img[y0:y1, x0:x1]
    d = np.log10(np.maximum(base / np.maximum(a, 1e-6), 1e-6))       # density over base
    if t["stock"] == "e6":
        d = np.log10(np.maximum(a, 1e-6) / base)                     # positive: log transmittance
    lo = np.percentile(d.reshape(-1, 3), 0.5, axis=0); hi = np.percentile(d.reshape(-1, 3), 99.5, axis=0)
    n = np.clip((d - lo) / (hi - lo), 0, 1)                          # per-channel stretch (auto WB)
    lin = 0.005 + 0.9 * n ** 2.2
    lin = np.clip(lin, 0, 1)
    s = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return (np.clip(s, 0.004, 0.996) * 255).round().astype(np.uint8)

def naive(img, t):
    x0, y0, x1, y1 = t["image_area_px"]
    a = 1 - img[y0:y1, x0:x1]                                        # plain invert, mask kept
    return (np.clip(a, 0, 1) ** (1 / 2.2) * 255).round().astype(np.uint8)

out = Path("selftest"); out.mkdir(exist_ok=True)
truths = sorted(Path("synth").glob("*.json"))
# all seven cases of synth_negative.py, or the self-test proves less than it says
WANT = {"c41_normal", "c41_under1", "c41_over2", "c41_coolback", "bw_normal", "bw_over1", "e6_normal"}
missing = sorted(WANT - {p.stem for p in truths})
if missing:
    sys.exit("missing synthetic scans in ./synth (" + ", ".join(missing) + "): run synth_negative.py synth first")
bad = []
for tj in truths:
    t = json.loads(tj.read_text()); img = tifffile.imread(tj.with_suffix(".tif")).astype(float) / 65535
    for fn in (reasonable, naive):
        p = out / f"{tj.stem}_{fn.__name__}.png"; Image.fromarray(fn(img, t)).save(p)
        m = score(tj, p)
        print(f"{tj.stem:14s} {fn.__name__:10s} pass={m['pass']} fails={m['fails']} grayC={m['gray_c_mean']:.1f} order={m['all_order']:.2f} hue={m.get('hue_err_mean', 0):.1f} chroma={m.get('chroma_ratio_median', 0):.2f}")
        # the harness must tell the two apart on colour film; on B&W it cannot (both pass)
        want = True if fn is reasonable else (None if t["stock"] == "bw" else False)
        if want is not None and bool(m["pass"]) != want:
            bad.append(f"{tj.stem} {fn.__name__}: pass={m['pass']}, expected {want}")
if bad:
    sys.exit("self-test FAILED:\n" + "\n".join(bad))
print("self-test ok")
