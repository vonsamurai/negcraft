"""Share of pixels < 3 % and > 97 % luminance in rendered JPEGs (are-bure-boke targets: 8-20 %, 2-8 %).
Usage: clip_share_check.py JPG..."""
import sys
import numpy as np
from PIL import Image
for f in sys.argv[1:]:
    a = np.asarray(Image.open(f).convert('RGB'), dtype=float) / 255.0
    lum = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    chroma = float(np.abs(a - a.mean(axis=2, keepdims=True)).max())
    print(f"{f.split('/')[-1]}: <3% {100 * (lum < 0.03).mean():.1f}%  >97% {100 * (lum > 0.97).mean():.1f}%  max chroma {chroma:.3f}")
