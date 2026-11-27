# negcraft

A film-negative conversion engine in Rust: a library (`negative`) and a command line tool
(`negcraft`). It turns camera scans and scanner files of film negatives and slides into positives.

negcraft is an independent, clean-room alternative to Negative Lab Pro. It was written from
published densitometry and from the public user documentation of what such a converter does. It
contains no code, curves, LUTs or profiles from Negative Lab Pro, and nobody who wrote it opened or
decompiled that product. negcraft is not affiliated with or endorsed by its makers. Negative Lab
Pro is a trademark of its owner and is named here only to say what negcraft is an alternative to.

A desktop app with a negative panel is built on this engine in a separate repository, a fork of
[LightCraft](https://github.com/storytold/lightcraft).

## Status

Early, and built by one person for their own scans. What has and has not been checked:

- **Checked:** B&W camera scans from a Nikon D3200 (a few hundred frames), synthetic C-41, B&W
  and E-6 scans from our own film model (`tools/verify`), and three public colour sample raws,
  judged by eye.
- **Not checked:** colour accuracy on a real, measured C-41 or E-6 roll. Cameras beyond the few
  above. Builds on Windows and Linux (see Build).

## Features

- **Inputs:** camera raws (through LightCraft's pure-Rust decoder), scanner DNGs (LinearRaw,
  colour or mono), TIFF and JPEG with a chosen input gamma.
- **Film types:** colour negative, B&W negative, positive (slides) and edit-only.
- **Frame detection and crop:** holder, sprocket strip, full bleed and open-light borders. Crop to
  the photo or to the full film width with sprocket holes and edge print. Optional straightening.
- **Film base:** sampled from the rebate, picked with an eyedropper point, or shared across a
  roll.
- **White balance:** auto neutral, warm, cool, average, mix, film-base, stock-leaning presets, and
  the bare backlight measured through the sprocket holes. A neutral picker returns the Temp and
  Tint that neutralise a spot.
- **Tone:** 14 tone profiles (lab, linear and cinematic families) or a custom curve. Brightness,
  contrast, highs, whites, lows, blacks, and black and white clip points.
- **Colour:** three colour models plus B&W and none, pre-saturation, per-zone colour balance,
  toning, looks.
- **Roll analysis:** one analysis from every frame of a roll, stored in a roll library and reused.
  Match renders frames with one master frame's analysis.
- **Orientation:** auto rotate from upright faces (optional model, see below) and auto flip from
  the handedness of the edge print. A frame without enough evidence is left alone and flagged.
- **Settings:** presets (built-in starters, your own saved as files), copy, paste and sync of
  settings, a default preset.
- **Output:** JPEG and 8 or 16-bit TIFF in sRGB, Adobe RGB or ProPhoto with an embedded profile,
  XMP sidecars, film metadata (stock, camera, lens, development) and captions made from it,
  contact sheets, per-frame JSON records.
- **Warnings:** blank frames, clipped scans and uncertain decisions are reported, not hidden. One
  corrupt file does not stop a batch.

## Build

negcraft is written in Rust and needs no system libraries. The build does need a C toolchain:
the `tract` crates assemble their maths kernels (`.S` files) through the `cc` crate. That is the
Xcode command line tools on macOS, gcc or clang on Linux and, expected but not tested, the MSVC
build tools on Windows. None of the library is C (`tests/no_c.rs` checks it).

1. Install Rust 1.91 or newer from https://rustup.rs. This is the same on macOS, Windows and
   Linux.
2. Clone and build:

```bash
git clone https://github.com/vonsamurai/negcraft && cd negcraft
```

```bash
cargo build --release
```

The first build downloads the dependencies, among them four LightCraft crates from GitHub, so it
needs a network connection.

The binary is `target/release/negcraft` (`target\release\negcraft.exe` on Windows).

| Platform | State |
|---|---|
| macOS (Apple silicon) | Built and tested by the author |
| Windows | Expected to build with the steps above. Not tested yet. The output guard matches files by path there, so it does not recognise hard links |
| Linux | Expected to build with the steps above. Not tested yet |

## Use

```bash
negcraft convert FOLDER_OR_FILE -o OUT
```

```bash
negcraft convert roll/ -o out --roll-analysis --contact out/contact.jpg
```

```bash
negcraft convert slide.tif -o out --type positive --format tiff
```

`negcraft --help` and `negcraft convert --help` list every command and option. Inputs are opened
read-only. `--json`, `--contact` and `negcraft contact -o` never write over a file the run reads
(a scan, the `--match` master, `--meta` or `--settings`, the roll library with `--roll` or
`--roll-analysis`, an image on the sheet), `--force` or not, and replace another existing file
only with `--force`.

## Optional parts

### Models for auto rotate and auto flip

Auto rotate and auto flip read cues from optional model files, none of which is in this
repository: faces with landmarks (YuNet), people and their body keypoints (YOLOX-nano,
RTMPose-t), frontal faces (SeetaFace, through the `rustface` crate), and edge print and words in
the picture (PP-OCRv4 models and a word list). `assets/MODELS.md` lists each one with its licence,
size, SHA-256 and the commands to fetch it. Put them in one folder and set `NEGCRAFT_MODELS` to
it. Each is optional: without a model the cue it feeds is off, and a frame that no remaining cue
decides is left as it is and flagged.

### Fuji compressed RAF (LGPL)

LightCraft's decoder does not read Fuji compressed RAF. An optional fallback through `rawler`
(LGPL-2.1) does:

```bash
cargo build --release -p negcraft-cli --features lgpl-raw
```

This is off by default so that a plain build links only permissively licensed code. Read
`THIRD-PARTY.md` before you hand a binary built with it to anyone. With the feature,
`negcraft to-dng` writes such raws as LinearRaw DNGs for programs that must not link LGPL code.

## Tests

```bash
cargo test --release
```

Every test in a fresh clone runs on synthetic images made in the test itself. Tests that need
files that cannot be in the repository skip and pass with a note:

- **Public sample raws** (`tests/samples.rs`, `tests/rawfallback.rs`): set `NEGCRAFT_SAMPLES` to a
  folder laid out as below. The files are other people's photographs under their own licences, so
  download them yourself from the threads on discuss.pixls.us:
  - `kirstenbosch-cr2/Kirstenbosch_Neg_35.CR2`:
    https://discuss.pixls.us/t/negadoctor-challenge-old-negative-scanned-with-a-dslr/25889
  - `autumn-superia400-arw/7C_DSC09874.arw`:
    https://discuss.pixls.us/t/autumn-scene-inversion-of-a-negative-scan-by-mirrorless-camera/38713
  - `ultramax400-raf/UltraMax400_PenF_55.raf` (needs `--features lgpl-raw`):
    https://discuss.pixls.us/t/analog-scanning-exercise-color/56693
- **Golden and look-match tests** (`tests/golden.rs`, `tests/look.rs`): they compare against the
  author's private scans and an unpublished Python reference, with data made by scripts that are
  not published either. They skip without `golden/`.
- **Frames of the author's roll** (some tests in `tests/orient.rs` and `tests/croptargets.rs`):
  they read `$NEGCRAFT_FILM_DIR/DSC_nnnn.NEF`, which are not published, and skip without it.

The synthetic harness scores colour conversions against a known chart: see `tools/verify`.

## As a library

```toml
[dependencies]
negative = { git = "https://github.com/vonsamurai/negcraft" }
```

```rust
let converted = negative::convert(path, &negative::ConvertOptions::default(), &negative::Job::default())?;
```

The API is not stable yet.

## How it works

All film maths runs on white-balanced camera RGB with no colour matrix, where the per-channel
film-base divide is physically exact. Density is taken over the film base, bounds come from the
frame or the roll, and a tone curve maps normalised density to the positive.

- `crates/negative`, the library:
  - `raw`, `source`: decoding, scanner DNG, TIFF and JPEG inputs.
  - `detect`, `autocrop`, `filmcrop`, `sprocket`, `edgeprint`: frame geometry, crops, sprocket
    light and edge print.
  - `frame`, `invert`, `tone`, `color`: film base, density, tone and colour models.
  - `roll`, `settings`, `metadata`, `warnings`: roll library, presets, film metadata, warnings.
  - `orient`: auto rotate.
  - `output`: JPEG and TIFF with ICC profiles.
  - `rawfallback`: the optional LGPL decoder.
- `crates/negcraft-cli`: the `negcraft` binary.
- `tools/verify`, `tools/harness_cli.sh`, `tools/harness.sh`: the synthetic harness.
- `tools/clip_share_check.py`: share of near-black and near-white pixels in rendered JPEGs.

The default B&W tone was fitted to the author's own earlier renders of seven frames, made with
darktable and a levels script of the author's. The first version of the frame geometry is a port
of the author's earlier Python scripts.

## Robustness rules

- Raws are rejected with a clear error, not converted wrongly, when they carry DNG opcode lists,
  have an odd active-area origin, are smaller than 64 px, or are not Bayer.
- Pedestal trimming only runs on Nikon NEFs, and only when a flat dark band ends within 64
  columns.
- Options are validated and exit 1 when invalid.

## Licence

Licensed under either of

- Apache License, Version 2.0 (`LICENSE-APACHE`)
- MIT license (`LICENSE-MIT`)

at your option. Third-party code and models: `THIRD-PARTY.md` and `assets/MODELS.md`.

Unless you state otherwise, any contribution you submit for inclusion in this work, as defined in
the Apache-2.0 licence, is dual licensed as above, without additional terms or conditions.
