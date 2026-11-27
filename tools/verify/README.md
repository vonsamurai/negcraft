# Synthetic verification harness

A film model of our own makes synthetic scans, so a conversion can be scored without any
photograph. Nothing here comes from another converter's data.

```bash
python3 -m venv tools/.venv && tools/.venv/bin/pip install numpy tifffile pillow scipy
tools/.venv/bin/python tools/verify/synth_negative.py tools/verify/synth   # 7 scans: C-41 x4, B&W x2, E-6 x1 (16-bit linear TIFF)
cargo build --release
PYTHON=tools/.venv/bin/python tools/harness_cli.sh                          # convert and score all 7
(cd tools/verify && ../.venv/bin/python selftest.py)                  # self-check: a sensible inversion passes, a naive invert fails
```

## The film model

- **Spectral sensitivity:** layers are exposed through a crosstalk matrix.
- **H&D curves:** logistic characteristic curves.
- **Dyes:** unwanted dye absorption.
- **Base:** orange mask (C-41) or clear base (B&W, E-6).
- **Scan:** a backlit scan with an unexposed 120 px rebate, and noise with a read part plus a part
  proportional to the signal.

## What `score.py` checks

- **Grey neutrality:** chroma C* of the 6 neutral patches.
- **Tonal order:** Spearman correlation on L*.
- **Hue error** on the chromatic patches.
- **Chroma ratio.**
- **Clipping fraction.**

Patch alignment searches a small crop and offset grid, because converters may crop.

## Limits

- The C-41 and E-6 cases tell a sensible conversion from a naive invert. The B&W cases cannot
  judge tone quality: both pass.
- Synthetic scans are not real film. Colour on real C-41 film was checked by eye on a few public
  sample raws only.
