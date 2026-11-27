# tract-linalg 0.23.8, vendored without C (negcraft D87)

`negative` must build from Rust plus tract's own assembly only. Upstream tract-linalg 0.23.x
compiles and links C kernels (SVE intrinsics, `arm64/sve/*.c`) on Linux aarch64 whenever the C
compiler supports `arm_sve.h`; no feature or setting turns that off. This copy removes them.

Source: crates.io `tract-linalg` 0.23.8 (https://github.com/sonos/tract), MIT OR Apache-2.0;
`LICENSE`, `LICENSE-APACHE` and `LICENSE-MIT` are upstream's, unchanged.

## What changed

- `arm64/sve/` (the seven `.c` files) is not copied.
- `build.rs`: `include_sve`, the C compiler probes `compiler_supports_sve` and
  `compiler_sve_fp16_flag`, and the block in `main` that compiled the SVE kernels are removed
  (marked `negcraft (D87)`). The `tract_sve` / `tract_sve_fp16` cfgs are declared but never set,
  so `src/arm64/sve.rs` compiles to nothing and Linux aarch64 uses the NEON kernels, upstream's
  own path for compilers without SVE. Nothing changes on other targets (`include_sve` was
  false there already).
- `Cargo.toml`: benches, tests and dev-dependencies removed (their files are not copied).
- Not copied: `benches/`, `tests/`, upstream's notes (`*.md` besides this file, `*.xlsx`),
  `Cargo.lock`, `Cargo.toml.orig`. `src/`, `arm32/`, `arm64/` (but `sve/`), `x86_64/`,
  `riscv64/` and `build.rs` are as published apart from the edits above.

Used through `[patch.crates-io]` in the workspace's `Cargo.toml`. A patch applies only at the
workspace root: every workspace that builds `negative` needs the same entry.

## On each tract bump: re-apply

1. Copy the new `tract-linalg` from `~/.cargo/registry/src/*/tract-linalg-<version>/` (the same
   folders and files as here, without `arm64/sve/`).
2. In `build.rs`, remove every `cc::Build` on a `.c` file and any C probe (today only the SVE
   ones; check for new ones: `grep -n '\.c"' build.rs`, `find . -name '*.c'`).
3. Strip `[[test]]`, `[[bench]]` and dev-dependencies from `Cargo.toml`.
4. Bump `tract-onnx` and this copy's version together (the patch must match the version the
   lock file wants), then run `cargo test -p negative --release --test no_c` (the guard) and the
   gates.
