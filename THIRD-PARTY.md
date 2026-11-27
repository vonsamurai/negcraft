# Third-party code with licence obligations

negcraft itself is licensed MIT OR Apache-2.0 (`LICENSE-MIT`, `LICENSE-APACHE`).

Everything a default build links is MIT, Apache-2.0, BSD or similarly permissive (`cargo tree
--format '{p} {l}'`). The one exception, rawler, is optional and described below. Model files are
listed separately in `assets/MODELS.md`.

## LightCraft crates (MIT OR Apache-2.0)

`lightcraft-raw`, `lightcraft-raster`, `lightcraft-codecs` and `lightcraft-color` come from
LightCraft (https://github.com/storytold/lightcraft), Copyright (c) 2026 ArtCraft Team and the
LightCraft contributors, pinned to one revision in `Cargo.toml`. The names LightCraft and ArtCraft
are their owners' trademarks; negcraft is not affiliated with or endorsed by them.

## tract-linalg 0.23.8, vendored (MIT OR Apache-2.0)

`vendor/tract-linalg` is a copy of `tract-linalg` 0.23.8 from crates.io (https://github.com/sonos/tract,
by Sonos), used through `[patch.crates-io]` in `Cargo.toml`. Its SVE kernels, which upstream compiles
from C on Linux aarch64, and the `build.rs` code that compiled them are removed, so the build stays
pure Rust; benches, tests, dev-dependencies and upstream's notes are not copied. The full list is in
`vendor/tract-linalg/README.md`.
Its own `LICENSE`, `LICENSE-MIT` and `LICENSE-APACHE` are kept in that folder.

## Models and the word list (not in this repository)

The ONNX models (YOLOX-nano, PP-OCRv4 recogniser and detector, YuNet, RTMPose-t) and the SCOWL-based
word list are fetched by the user; `assets/MODELS.md` has each source, licence (Apache-2.0, MIT or
SCOWL's permissive notice), size and SHA-256. SCOWL's notice is kept in the repository as
`assets/models/english_words.COPYRIGHT`. Without a model, the cue it feeds is off.

## rustface 0.1.7 and the SeetaFace model (BSD-2-Clause)

- `rustface` is a pure-Rust port of the SeetaFace frontal face detector, used for auto rotate.
- Its model file `seeta_fd_frontal_v1.0.bin` (BSD-2-Clause, (c) 2016 VIPL group, ICT, Chinese
  Academy of Sciences) is **not** in this repository and not in release binaries. You fetch it
  yourself: `assets/MODELS.md` has the URL, the size and the SHA-256. Without it, the frontal-face
  cue is off; the other auto-rotate cues (`assets/MODELS.md`) work without it.
- If you redistribute the model file, keep its BSD-2-Clause notice with it.

## rawler 0.8.0 (LGPL-2.1)

- **What it is:** the raw decoding library of dnglab (https://github.com/dnglab/dnglab), from
  crates.io, pinned `=0.8.0` with default features off (no network raw database).
  - Its 150-odd dependencies are permissively licensed. On 2026-10-08 `cargo tree -p rawler` listed no
    licence other than MIT, Apache-2.0, BSD, Zlib, Unicode, ISC or CC0, apart from rawler itself.
- **What it is used for:** a fallback decoder behind the cargo feature `lgpl-raw` of the `negative`
  crate.
  - It runs only when `lightcraft-raw` reports a raw as unsupported or not recognised, for example
    Fuji compressed RAF (`negative::rawfallback`).
  - Only its decode is used: unpacking, black and white levels, CFA layout and as-shot white
    balance. The demosaic and everything after it are lightcraft-raw's and ours.
- **Where it is on:**
  - Nowhere by default. A plain `cargo build --release` links no LGPL code, in the `negative`
    crate and in `negcraft-cli` alike. A Fuji compressed RAF then fails with "unrecognised input
    format", and `negcraft to-dng` is not available.
  - `cargo build --release -p negcraft-cli --features lgpl-raw` turns it on.
- **Building it for your own use:** fine.
- **Distributing a binary built with it:**
  - It needs LGPL-2.1 compliance: ship rawler's source (or a written offer) and its licence text.
  - The recipient must also be able to relink against a modified rawler, e.g. by shipping the
    object files or linking it dynamically. Rust links crates statically by default, so a plain
    release binary does not meet this as built.
  - Release binaries of this project are built without the feature. Anyone who hands out a build
    with it carries these duties.
- **The bridge for the desktop app (`negcraft to-dng`):**
  - The desktop app (a fork of LightCraft) keeps LightCraft's rule against GPL and LGPL code, so
    it never enables `negative/lgpl-raw` and never links rawler.
  - To bring a Fuji compressed RAF into the app, the separate `negcraft` executable (built with the
    feature) writes a LinearRaw DNG: `negcraft to-dng <files|folder> -o <dir>`. The app then
    imports the DNG as a scanner DNG.
  - Only files cross the process boundary. The app's own binary contains no LGPL code, and the DNG
    is plain image data with no rawler code in it.
  - The LGPL terms above still apply to the `negcraft` executable itself if it is distributed.
- **Not for upstreaming into LightCraft:**
  - LightCraft's clean-room rule keeps its raw decoding its own.
  - The desktop app must not enable `negative/lgpl-raw`. It uses the `to-dng` bridge above
    instead.
  - Nothing from rawler is copied into this repository's sources; it is a crates.io dependency.
