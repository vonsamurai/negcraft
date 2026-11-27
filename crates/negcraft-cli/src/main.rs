//! `negcraft`: film scan conversion from the command line (camera raws, scanner DNGs, TIFF, JPEG).
//! `convert` keeps the phase-1 `filmscan convert` flags; everything else is phase 2.
#![forbid(unsafe_code)]
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]

use clap::{Args, Parser, Subcommand};
use negative::metadata::{CaptionOptions, FilmMetadata};
use negative::output::{CopyFormat, CopySpace, PositiveCopy};
use negative::roll::{RollAnalysis, RollLibrary, RollMode};
use negative::settings;
use negative::warnings::{self, FrameCapture};
use negative::{ConvertOptions, FrameInfo, InvertInfo, Job, Mode};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

#[derive(Parser)]
#[command(
    name = "negcraft",
    version,
    about = "Film negative and slide conversion"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)] // parsed once at startup
enum Cmd {
    /// Convert a file or a folder (camera raws, scanner DNGs, TIFF, JPEG) to positives.
    Convert(ConvertArgs),
    /// Print frame geometry, film base and analysis for one file (JSON).
    Analyze {
        file: PathBuf,
        #[command(flatten)]
        opts: OptArgs,
    },
    /// Neutral picker: Temp/Tint that neutralise the spot at X,Y (fractions of the cropped frame).
    Neutral {
        file: PathBuf,
        #[arg(long, value_name = "X,Y")]
        point: String,
        #[command(flatten)]
        opts: OptArgs,
    },
    /// Roll analyses in the user roll library.
    Roll {
        #[command(subcommand)]
        cmd: RollCmd,
        /// Roll library file (default: the user library).
        #[arg(long, global = true)]
        library: Option<PathBuf>,
    },
    /// Settings files: copy / paste (persistent clipboard), sync, show.
    Settings {
        #[command(subcommand)]
        cmd: SettingsCmd,
    },
    /// Presets: list, show, save, make default.
    Preset {
        #[command(subcommand)]
        cmd: PresetCmd,
    },
    /// Auto-caption from a film metadata JSON file.
    Caption {
        meta: PathBuf,
        /// Groups: equipment, shooting, digitization, development, settings.
        #[arg(long, default_value = "equipment,development")]
        groups: String,
        #[arg(long, default_value = " | ")]
        sep: String,
        /// Existing caption to append to.
        #[arg(long)]
        append: Option<String>,
    },
    /// Raws lightcraft-raw cannot read (Fuji compressed RAF) as LinearRaw DNGs, decoded by the
    /// LGPL fallback (rawler, THIRD-PARTY.md): the bridge for apps that must not link it. Other
    /// inputs are skipped.
    #[cfg(feature = "lgpl-raw")]
    ToDng {
        /// Files or folders.
        inputs: Vec<PathBuf>,
        #[arg(short, long)]
        out: PathBuf,
        /// Replace existing DNGs in the output folder.
        #[arg(long)]
        force: bool,
    },
    /// Contact sheet of the images in a folder (or listed files).
    Contact {
        inputs: Vec<PathBuf>,
        /// The sheet (a JPEG). Never one of the images it shows.
        #[arg(short, long)]
        out: PathBuf,
        /// Replace an existing sheet.
        #[arg(long)]
        force: bool,
        #[arg(long, default_value_t = 6)]
        cols: usize,
        /// Cell size in px.
        #[arg(long, default_value_t = 400)]
        cell: usize,
    },
}

/// Conversion options shared by `convert` and `analyze`.
#[derive(Args, Clone, Default)]
struct OptArgs {
    /// Starting settings: default (the built-in default plus your default preset, if set),
    /// playhouse, negconvert-v4, are-bure-boke (tone-only high-contrast B&W), or a saved preset name.
    #[arg(long, default_value = "default")]
    profile: String,
    /// Settings JSON (any ConvertOptions fields) applied over the profile.
    #[arg(long)]
    settings: Option<PathBuf>,
    /// Set any option by name, e.g. --set exposure=0.3 --set tone_profile=lab-soft (repeatable).
    #[arg(long = "set", value_name = "KEY=VALUE")]
    set: Vec<String>,
    /// negative, positive (slides) or edit-only.
    #[arg(long = "type")]
    film_type: Option<String>,
    /// auto, camera, scanner-dng, tiff-jpeg.
    #[arg(long)]
    source: Option<String>,
    /// TIFF/JPEG encoding: auto, 1.0, 1.8, 2.2.
    #[arg(long)]
    input_gamma: Option<String>,
    /// basic, lab-warm, lab-neutral, bw, none.
    #[arg(long)]
    color_model: Option<String>,
    #[arg(long)]
    pre_saturation: Option<f64>,
    /// % of each edge ignored by the analysis.
    #[arg(long)]
    border_buffer: Option<f64>,
    /// Film-base eyedropper: x,y as fractions of the image (e.g. 0.02,0.5).
    #[arg(long, value_name = "X,Y")]
    base_point: Option<String>,
    /// photo (= auto: the exposed image), sprockets (full film width: holes and edge print), holder, frame, none.
    #[arg(long)]
    crop: Option<String>,
    /// Expand (+) / shrink (−) the detected frame, % of its short side.
    #[arg(long, allow_hyphen_values = true)]
    choke: Option<f64>,
    /// Straighten the detected frame.
    #[arg(long)]
    auto_level: bool,
    /// lab-standard, lab-soft, ..., linear-gamma, ..., cinematic-log, ..., custom.
    #[arg(long)]
    tone_profile: Option<String>,
    /// none, natural, lab, print, clean.
    #[arg(long)]
    look: Option<String>,
    #[arg(long)]
    look_amount: Option<f64>,
    /// B&W paper: none (the scan's grey scale), neutral, warm, cold.
    #[arg(long)]
    bw_paper: Option<String>,
    /// B&W toner: none, sepia, selenium, split.
    #[arg(long)]
    bw_toner: Option<String>,
    /// B&W toner strength, 0..100 %.
    #[arg(long)]
    toner_strength: Option<f64>,
    /// classic or refined.
    #[arg(long)]
    process: Option<String>,
    /// Rotation, degrees counter-clockwise: 0, 90, 180, 270, or auto (upright faces; uncertain
    /// frames are left as they are) (default: the profile's).
    #[arg(long)]
    rotate: Option<String>,
    /// With --rotate auto on a folder: let the folder's majority break a tie on a frame auto rotate
    /// is not sure of, only between rotations the frame has some evidence for.
    #[arg(long)]
    roll_prior: bool,
    /// Mirror the frames: off, on, or auto (from the edge print read as text, else its letter
    /// shapes, else words in the picture; a frame that cannot tell takes the decision of the frames
    /// scanned in its strip, or in its holder sitting, when they all agree).
    #[arg(long)]
    flip: Option<String>,
    /// Force B&W conversion.
    #[arg(long, conflicts_with = "color")]
    bw: bool,
    /// Force colour conversion.
    #[arg(long)]
    color: bool,
    /// WB: neutral, warm, cool, avg, mix, base/standard, kodak, fuji, cine-t, cine-d, sprocket
    /// (the backlight measured in the sprocket holes; falls back to base, then neutral).
    #[arg(long)]
    wb: Option<String>,
    #[arg(long, allow_hyphen_values = true)]
    temp: Option<f64>,
    #[arg(long, allow_hyphen_values = true)]
    tint: Option<f64>,
    /// % of pixels allowed below the black point.
    #[arg(long)]
    clip_lo: Option<f64>,
    /// % of pixels allowed above the white point.
    #[arg(long)]
    clip_hi: Option<f64>,
    /// Custom curve slope (switches the tone profile to custom).
    #[arg(long)]
    contrast: Option<f64>,
    /// Custom curve S (switches to custom).
    #[arg(long)]
    s_curve: Option<f64>,
    /// Saturation multiplier (1 = unchanged).
    #[arg(long)]
    saturation: Option<f64>,
    /// Target for the scene median (0..1): median auto-brightness (switches to custom).
    #[arg(long)]
    brightness: Option<f64>,
    /// Fixed midtone gamma on normalized density (switches to custom, auto-brightness off).
    #[arg(long, conflicts_with = "brightness")]
    gamma: Option<f64>,
}

#[derive(Args)]
struct ConvertArgs {
    /// File or folder (read only).
    target: PathBuf,
    /// Output directory.
    #[arg(short, long)]
    out: PathBuf,
    #[command(flatten)]
    opts: OptArgs,
    /// Sample the film base on every frame and use the roll median.
    #[arg(long)]
    shared_base: bool,
    /// Also write a 16-bit TIFF next to each JPEG (phase-1 flag).
    #[arg(long)]
    tiff: bool,
    /// Positive copy format: jpeg or tiff.
    #[arg(long, default_value = "jpeg")]
    format: String,
    /// TIFF bits: 8 or 16.
    #[arg(long, default_value_t = 16)]
    bits: u8,
    /// TIFF without ZIP compression.
    #[arg(long)]
    no_zip: bool,
    /// JPEG quality 0..100.
    #[arg(long, default_value_t = 92)]
    quality: u8,
    /// srgb, adobergb or prophoto.
    #[arg(long, default_value = "srgb")]
    colorspace: String,
    /// Max output width in px (0 = full size; default: the profile's).
    #[arg(long)]
    width: Option<usize>,
    /// Overwrite existing outputs.
    #[arg(long)]
    force: bool,
    #[arg(long)]
    limit: Option<usize>,
    /// Write per-frame records (JSON) here. Never onto an input; an existing file needs --force.
    #[arg(long)]
    json: Option<PathBuf>,
    /// Build a roll analysis from these frames (stored in the library) and render with it.
    #[arg(long)]
    roll_analysis: bool,
    /// Name for --roll-analysis (default: folder name and frame count).
    #[arg(long)]
    roll_name: Option<String>,
    /// Render with a stored roll ("name" or "group/name").
    #[arg(long, conflicts_with = "roll_analysis")]
    roll: Option<String>,
    /// pro, basic or darkroom.
    #[arg(long, default_value = "pro")]
    roll_mode: String,
    #[arg(long)]
    roll_library: Option<PathBuf>,
    /// Match: render every frame with this master's analysis and settings.
    #[arg(long, value_name = "MASTER", conflicts_with_all = ["roll", "roll_analysis"])]
    r#match: Option<PathBuf>,
    /// Film metadata JSON to embed (XMP) and caption from.
    #[arg(long)]
    meta: Option<PathBuf>,
    /// Also write an .xmp sidecar per output.
    #[arg(long)]
    xmp: bool,
    /// Contact sheet of the outputs at this path. Never onto an input; an existing file needs
    /// --force.
    #[arg(long)]
    contact: Option<PathBuf>,
}

#[derive(Subcommand)]
enum RollCmd {
    /// Build a roll from frames (analyses each) and store it.
    Create {
        files: Vec<PathBuf>,
        #[arg(long)]
        name: Option<String>,
        #[arg(long, default_value = "user")]
        group: String,
        #[command(flatten)]
        opts: OptArgs,
    },
    /// Single-frame calibration (e.g. a chart frame).
    Calibrate {
        file: PathBuf,
        #[arg(long)]
        name: String,
        #[arg(long, default_value = "user")]
        group: String,
        #[command(flatten)]
        opts: OptArgs,
    },
    List,
    Show {
        name: String,
    },
    Rename {
        name: String,
        new_name: String,
    },
    Group {
        name: String,
        group: String,
    },
    /// Remove a roll from the library (asks no questions: the library file is yours).
    Remove {
        name: String,
    },
    HideGroup {
        group: String,
    },
    ShowGroup {
        group: String,
    },
}

#[derive(Subcommand)]
enum SettingsCmd {
    /// Copy chosen settings of a settings file to the clipboard.
    Copy {
        file: PathBuf,
        /// Groups or fields: convert, crop, wb, tone, exposure, curve, color, advanced, output, base, all.
        #[arg(long, default_value = "all")]
        groups: String,
    },
    /// Paste the clipboard into settings files (created if missing).
    Paste {
        files: Vec<PathBuf>,
        #[arg(long)]
        only: Option<String>,
    },
    /// Copy chosen settings from a master settings file to others.
    Sync {
        master: PathBuf,
        targets: Vec<PathBuf>,
        #[arg(long, default_value = "all")]
        groups: String,
    },
    /// Print the full options of a settings file (defaults filled in).
    Show { file: Option<PathBuf> },
    /// List the setting groups.
    Groups,
}

#[derive(Subcommand)]
enum PresetCmd {
    List,
    Show {
        name: String,
    },
    /// Save the chosen settings of a settings file as a preset.
    Save {
        name: String,
        #[arg(long)]
        from: PathBuf,
        #[arg(long, default_value = "user")]
        group: String,
        #[arg(long, default_value = "convert,wb,tone,color,advanced")]
        include: String,
        /// A B&W preset.
        #[arg(long)]
        bw: bool,
    },
    /// Make a preset the default for colour (or --bw).
    Default {
        name: String,
        #[arg(long)]
        bw: bool,
    },
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}

fn run(cli: Cli) -> Res<ExitCode> {
    match cli.cmd {
        Cmd::Convert(a) => convert(a),
        Cmd::Analyze { file, opts } => {
            let o = build_options(&opts)?;
            let c = negative::convert(&file, &o, &Job::default())?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "file": file, "source": c.source, "detector": c.detector, "level_deg": c.level_deg,
                    "crop_px": c.crop_px, "frame": c.frame, "info": c.info, "camera": c.camera,
                    "software": c.software, "bits": c.bits, "linearised_by": c.linearised_by,
                    "backlight_rgb": c.sprocket.backlight_rgb, "sprocket": c.sprocket,
                    "warnings": warnings::input_checks(&file.to_string_lossy(), c.source, c.bits, c.camera.as_deref())
                        .into_iter().chain(c.warnings.iter().cloned()).collect::<Vec<_>>(),
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Neutral { file, point, opts } => {
            let o = build_options(&opts)?;
            let p = parse_xy(&point, "--point")?;
            let (temp, tint) = negative::convert::neutral_point(&file, &o, &Job::default(), p)?;
            println!("{}", serde_json::json!({"temp": temp, "tint": tint}));
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Roll { cmd, library } => roll_cmd(cmd, library),
        Cmd::Settings { cmd } => settings_cmd(cmd),
        Cmd::Preset { cmd } => preset_cmd(cmd),
        Cmd::Caption {
            meta,
            groups,
            sep,
            append,
        } => {
            let m: FilmMetadata = settings::read_json(&meta)?;
            println!("{}", m.caption(&caption_options(&groups, &sep, append)?));
            Ok(ExitCode::SUCCESS)
        }
        #[cfg(feature = "lgpl-raw")]
        Cmd::ToDng { inputs, out, force } => to_dng(inputs, &out, force),
        Cmd::Contact {
            inputs,
            out,
            force,
            cols,
            cell,
        } => {
            let mut files = vec![];
            for i in inputs {
                if i.is_dir() {
                    files.extend(negative::find_inputs(&i)?);
                } else {
                    files.push(i);
                }
            }
            let guard = || check_side_file("-o", &out, &files, force);
            guard()?;
            write_contact(&files, &out, cols, cell, &guard)?;
            Ok(ExitCode::SUCCESS)
        }
    }
}

#[cfg(feature = "lgpl-raw")]
fn to_dng(inputs: Vec<PathBuf>, out: &Path, force: bool) -> Res<ExitCode> {
    let mut files = vec![];
    for i in inputs {
        if i.is_dir() {
            files.extend(negative::find_inputs(&i)?);
        } else {
            files.push(i);
        }
    }
    std::fs::create_dir_all(out)?;
    let (mut wrote, mut failed) = (0, 0);
    for f in &files {
        let bytes = std::fs::read(f)?;
        if !negative::source::needs_fallback(&bytes) {
            eprintln!("{}: read directly (no DNG needed): skipped", f.display());
            continue;
        }
        let stem = f
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        let dst = out.join(format!("{stem}.dng"));
        if dst.exists() && (!force || same_file(&dst, f)) {
            eprintln!(
                "{}: {} exists (--force replaces it)",
                f.display(),
                dst.display()
            );
            failed += 1;
            continue;
        }
        match negative::rawfallback::to_dng(&bytes) {
            Ok(dng) => {
                std::fs::write(&dst, dng)?;
                eprintln!("{} -> {}", f.display(), dst.display());
                wrote += 1;
            }
            Err(e) => {
                eprintln!("{}: FAILED ({e})", f.display());
                failed += 1;
            }
        }
    }
    eprintln!("done: {wrote} DNG(s) written, {failed} failed");
    Ok(if failed > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    })
}

#[cfg(feature = "lgpl-raw")]
fn same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

fn caption_options(groups: &str, sep: &str, append: Option<String>) -> Res<CaptionOptions> {
    let mut c = CaptionOptions {
        equipment: false,
        shooting: false,
        digitization: false,
        development: false,
        settings: false,
        separator: sep.into(),
        append_to: append,
    };
    for g in groups.split(',').map(str::trim).filter(|g| !g.is_empty()) {
        match g {
            "equipment" => c.equipment = true,
            "shooting" => c.shooting = true,
            "digitization" => c.digitization = true,
            "development" => c.development = true,
            "settings" => c.settings = true,
            other => return Err(format!("unknown caption group '{other}'").into()),
        }
    }
    Ok(c)
}

/// `guard` is the caller's `check_side_file` for `out`, run again right before the sheet is saved.
fn write_contact(
    files: &[PathBuf],
    out: &Path,
    cols: usize,
    cell: usize,
    guard: &dyn Fn() -> Res<()>,
) -> Res<()> {
    let (sheet, failed) = negative::output::contact_sheet(files, cols, cell);
    for f in &failed {
        eprintln!("contact: could not read {f}");
    }
    let c = PositiveCopy {
        quality: 90,
        ..Default::default()
    };
    guard()?;
    negative::output::save_positive(&sheet, out, &c, None)?;
    eprintln!("contact sheet: {} ({} images)", out.display(), files.len());
    Ok(())
}

/// Options from a profile/preset, a settings file, `--set` pairs and the dedicated flags (in that
/// order; later wins).
fn build_options(a: &OptArgs) -> Res<ConvertOptions> {
    let bw_hint = a.bw || a.color_model.as_deref() == Some("bw");
    let mut o = match ConvertOptions::preset(&a.profile) {
        // "default" honours the user's default preset (colour or B&W)
        Some(_) if a.profile == "default" => settings::default_options(bw_hint),
        Some(o) => o,
        None => {
            let p = settings::find_preset(&a.profile).ok_or_else(|| {
                format!(
                    "unknown --profile {} (default, playhouse, negconvert-v4, are-bure-boke or a preset name)",
                    a.profile
                )
            })?;
            let mut o = settings::default_options(p.bw);
            p.apply(&mut o)?;
            o
        }
    };
    if let Some(f) = &a.settings {
        let v: serde_json::Value = settings::read_json(f)?;
        settings::apply(&mut o, &v)?;
    }
    for kv in &a.set {
        let (k, v) = kv
            .split_once('=')
            .ok_or_else(|| format!("--set expects KEY=VALUE, got {kv}"))?;
        settings::set_field(&mut o, k.trim(), v.trim())?;
    }
    let mut named = |key: &str, v: &Option<String>| -> Res<()> {
        if let Some(v) = v {
            settings::set_field(&mut o, key, &format!("\"{v}\""))?;
        }
        Ok(())
    };
    named("film_type", &a.film_type)?;
    named("source", &a.source)?;
    named("input_gamma", &a.input_gamma)?;
    named("color_model", &a.color_model)?;
    named("crop", &a.crop)?;
    named("tone_profile", &a.tone_profile)?;
    named("look", &a.look)?;
    named("bw_paper", &a.bw_paper)?;
    named("bw_toner", &a.bw_toner)?;
    named("color_process", &a.process)?;
    if let Some(w) = &a.wb {
        o.wb = negative::WbMode::parse(w).ok_or_else(|| format!("unknown --wb {w}"))?;
    }
    if let Some(v) = a.pre_saturation {
        o.pre_saturation = v;
    }
    if let Some(v) = a.border_buffer {
        o.border_buffer = v;
    }
    if let Some(p) = &a.base_point {
        o.base_point = Some(parse_xy(p, "--base-point")?);
    }
    if let Some(v) = a.choke {
        o.choke = v;
    }
    if a.auto_level {
        o.auto_level = true;
    }
    if let Some(v) = a.look_amount {
        o.look_amount = v;
    }
    if let Some(v) = a.toner_strength {
        o.bw_toner_strength = v;
    }
    if let Some(v) = a.temp {
        o.temp = v;
    }
    if let Some(v) = a.tint {
        o.tint = v;
    }
    if let Some(r) = &a.rotate {
        (o.rotate, o.auto_rotate) = match r.as_str() {
            "0" | "90" | "180" | "270" => (r.parse::<u32>()?, false),
            "auto" => (0, true),
            other => {
                return Err(
                    format!("--rotate must be 0, 90, 180, 270 or auto (got {other})").into(),
                );
            }
        };
    }
    if a.roll_prior {
        o.roll_prior = true;
    }
    if let Some(f) = &a.flip {
        o.flip = match f.as_str() {
            "off" => negative::FlipMode::Off,
            "on" => negative::FlipMode::On,
            "auto" => negative::FlipMode::Auto,
            other => return Err(format!("--flip must be off, on or auto (got {other})").into()),
        };
    }
    if a.bw {
        o.mode = Mode::Bw;
    } else if a.color {
        o.mode = Mode::Color;
    }
    if let Some(v) = a.clip_lo {
        o.clip_lo = v;
    }
    if let Some(v) = a.clip_hi {
        o.clip_hi = v;
    }
    if let Some(v) = a.saturation {
        o.saturation = v;
    }
    // phase-1 curve flags edit the Custom curve: start it from the profile in effect
    if a.contrast.is_some() || a.s_curve.is_some() || a.brightness.is_some() || a.gamma.is_some() {
        o.to_custom();
    }
    if let Some(v) = a.contrast {
        o.contrast = v;
    }
    if let Some(v) = a.s_curve {
        o.s_curve = v;
    }
    if let Some(b) = a.brightness {
        o.auto_gamma = true;
        o.brightness_target = b;
    }
    if let Some(g) = a.gamma {
        o.auto_gamma = false;
        o.gamma = g;
    }
    o.validate()?;
    Ok(o)
}

fn parse_xy(p: &str, flag: &str) -> Res<[f64; 2]> {
    let v: Vec<f64> = p
        .split(',')
        .map(|x| x.trim().parse::<f64>())
        .collect::<Result<_, _>>()
        .map_err(|_| format!("{flag} expects X,Y fractions, got {p}"))?;
    match v[..] {
        [x, y] => Ok([x, y]),
        _ => Err(format!("{flag} expects X,Y fractions, got {p}").into()),
    }
}

fn lib_path(p: &Option<PathBuf>) -> PathBuf {
    p.clone().unwrap_or_else(RollLibrary::default_path)
}

fn convert(a: ConvertArgs) -> Res<ExitCode> {
    let mut opts = build_options(&a.opts)?;
    if let Some(w) = a.width {
        opts.max_width = w;
    }
    let copy = PositiveCopy {
        format: match a.format.as_str() {
            "jpeg" | "jpg" => CopyFormat::Jpeg,
            "tiff" | "tif" => CopyFormat::Tiff,
            f => return Err(format!("--format must be jpeg or tiff (got {f})").into()),
        },
        bits: a.bits,
        zip: !a.no_zip,
        quality: a.quality.min(100),
        space: CopySpace::parse(&a.colorspace)
            .ok_or_else(|| format!("unknown --colorspace {}", a.colorspace))?,
        max_width: opts.max_width,
    };
    if a.tiff && copy.format == CopyFormat::Tiff {
        return Err(
            "--tiff writes <name>.tif next to the copy; with --format tiff they would collide"
                .into(),
        );
    }
    if copy.format == CopyFormat::Tiff && !matches!(copy.bits, 8 | 16) {
        return Err("--bits must be 8 or 16".into());
    }
    let roll_mode = RollMode::parse(&a.roll_mode)
        .ok_or_else(|| format!("unknown --roll-mode {}", a.roll_mode))?;
    let meta: Option<FilmMetadata> = match &a.meta {
        Some(p) => Some(settings::read_json(p)?),
        None => None,
    };
    std::fs::create_dir_all(&a.out)?;
    let folder_mode = a.target.is_dir();
    let mut files = if folder_mode {
        negative::find_inputs(&a.target)?
    } else {
        vec![a.target.clone()]
    };
    if let Some(n) = a.limit {
        files.truncate(n);
    }
    if files.is_empty() {
        eprintln!("No inputs found in {}", a.target.display());
        return Ok(ExitCode::SUCCESS);
    }
    let total = files.len();
    // no positive may land in the settings or models folder, which the run reads
    if let Some(f) = in_read_folder(&a.out.join("x"), &read_folders()) {
        return Err(format!(
            "-o {} is inside {}, which negcraft reads (never written, even with --force)",
            a.out.display(),
            f.display()
        )
        .into());
    }
    // nor may the records or the contact sheet, checked now so a long batch does not run first;
    // they also stay off the other files the run reads and off its own outputs
    // the roll library is read by --roll and read and written by --roll-analysis
    let roll_lib = (a.roll.is_some() || a.roll_analysis).then(|| lib_path(&a.roll_library));
    let reads: Vec<PathBuf> = [&a.r#match, &a.meta, &a.opts.settings, &roll_lib]
        .into_iter()
        .flatten()
        .chain(&files)
        .cloned()
        .collect();
    let side_files = [("--json", &a.json), ("--contact", &a.contact)];
    if side_files.iter().any(|(_, p)| p.is_some()) {
        let planned: Vec<PathBuf> = files
            .iter()
            .flat_map(|f| {
                let stem = f
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let out = a.out.join(format!("{stem}.{}", copy.extension()));
                output_paths(&out, &stem, a.xmp, a.tiff)
            })
            .chain(roll_lib.clone().filter(|_| a.roll_analysis))
            .collect();
        for (flag, p) in side_files {
            let Some(p) = p else { continue };
            check_side_file(flag, p, &reads, a.force)?;
            if planned.iter().any(|o| same_destination(o, p)) {
                return Err(format!("{flag} {} is an output of this run", p.display()).into());
            }
        }
        if let (Some(j), Some(c)) = (&a.json, &a.contact)
            && same_destination(j, c)
        {
            return Err(format!("--json and --contact are the same file ({})", j.display()).into());
        }
    }

    // pass 1 (only when needed): analyse every frame (shared base, roll analysis)
    let mut frames: Vec<Option<FrameInfo>> = vec![None; total];
    let mut levels: Vec<f64> = vec![0.0; total];
    let mut infos: Vec<Option<InvertInfo>> = vec![None; total];
    let mut captures: Vec<FrameCapture> = vec![];
    let mut orients: Vec<Option<negative::orient::Orientation>> = vec![None; total];
    // per frame: strip axis and the frame's own flip decision (D82)
    let mut edges: Vec<Option<(bool, Option<bool>)>> = vec![None; total];
    // and what continues a strip (axis, capture time)
    let mut strips: Vec<Option<negative::edgeprint::StripFrame>> = vec![None; total];
    // per frame: what the holder-sitting vote needs (D85), and the words read in the picture (D84)
    let mut sittings: Vec<Option<negative::edgeprint::Sitting>> = vec![None; total];
    let mut scenes: Vec<Option<[f32; 4]>> = vec![None; total];
    let roll_auto = folder_mode
        && total > 1
        && ((opts.auto_rotate && opts.roll_prior) || opts.flip == negative::FlipMode::Auto);
    let need_pass1 = a.shared_base || a.roll_analysis || roll_auto;
    if need_pass1 {
        eprintln!("== Pass 1: analysing {total} frames");
        for (i, f) in files.iter().enumerate() {
            match negative::convert(f, &opts, &Job::default()) {
                Ok(c) => {
                    captures.push(capture_of(f, &c));
                    // orientation as for the unflipped frame (a mirror turns 90 into 270)
                    orients[i] = c.orientation.clone().map(|mut o| {
                        if c.flipped {
                            o.rotate_ccw = (360 - o.rotate_ccw) % 360;
                        }
                        o
                    });
                    let (x0, y0, x1, y1) = c.crop_px;
                    let axis = c
                        .sprocket
                        .holes()
                        .map_or(x1 - x0 >= y1 - y0, |g| g.horizontal);
                    edges[i] = c.edge_print.as_ref().map(|e| (axis, e.own_verdict()));
                    strips[i] = c
                        .edge_print
                        .as_ref()
                        .map(|e| negative::edgeprint::StripFrame {
                            horizontal: axis,
                            taken: c.capture.taken,
                            own: e.own_verdict(),
                        });
                    sittings[i] = c.edge_print.as_ref().map(|e| negative::edgeprint::Sitting {
                        holder: c.sprocket.holes().is_none(),
                        taken: c.capture.taken,
                        own: e.own_verdict(),
                    });
                    // only a reading made (the edge print decided nothing): a frame whose print
                    // decided here may not in pass 2 (a shared base reads the rebate otherwise)
                    scenes[i] = c
                        .edge_print
                        .as_ref()
                        .filter(|e| {
                            e.text_verdict()
                                .or(e.verdict(negative::edgeprint::STRONG_VOTES))
                                .is_none()
                        })
                        .map(|e| e.scene);
                    frames[i] = Some(c.frame);
                    levels[i] = c.level_deg;
                    infos[i] = Some(c.info);
                }
                Err(e) => eprintln!("   {}: analysis failed ({e})", f.display()),
            }
        }
    }
    let roll_rotate = if opts.auto_rotate && opts.roll_prior && roll_auto {
        let got: Vec<_> = orients.iter().flatten().cloned().collect();
        let m = negative::orient::roll_majority(&got);
        eprintln!(
            "   orientation: {} of {} frames confident; folder majority {}",
            got.iter().filter(|o| o.confident()).count(),
            got.len(),
            m.map_or("none".into(), |m| format!("{m} degrees ccw"))
        );
        m
    } else {
        None
    };
    // frames scanned together share their mirror state: a strip's frames that read decide for
    // those that do not (D82), and so do a holder sitting's when they all agree (D85)
    let roll_flip: Vec<Option<bool>> = if opts.flip == negative::FlipMode::Auto && roll_auto {
        let v: Vec<Option<bool>> = negative::edgeprint::continuous_strip_verdicts(&strips)
            .into_iter()
            .zip(negative::edgeprint::sitting_verdicts(&sittings))
            .map(|(strip, sitting)| strip.or(sitting))
            .collect();
        let own = edges
            .iter()
            .filter(|e| e.is_some_and(|e| e.1.is_some()))
            .count();
        let taken = v
            .iter()
            .zip(&edges)
            .filter(|(s, e)| s.is_some() && e.is_some_and(|e| e.1.is_none()))
            .count();
        eprintln!(
            "   edge print: {own} frames decide on their own; {taken} more take their strip's or sitting's decision"
        );
        v
    } else {
        vec![None; total]
    };
    // (frames already analysed are converted again below with the folder's decisions; the
    // analysis is reused only when a shared base or roll analysis asked for pass 1)
    let reuse_frames = a.shared_base || a.roll_analysis;
    if !reuse_frames {
        frames.iter_mut().for_each(|f| *f = None);
        levels.iter_mut().for_each(|l| *l = 0.0);
        infos.iter_mut().for_each(|i| *i = None);
    }
    let base = if a.shared_base {
        let got: Vec<FrameInfo> = frames.iter().flatten().cloned().collect();
        let b = negative::convert::shared_base(&got);
        if let Some(b) = b {
            let n = got.iter().filter(|f| f.film_base_rgb.is_some()).count();
            eprintln!(
                "   shared base (linear) = ({:.3}, {:.3}, {:.3}) from {n}/{total} frames",
                b[0], b[1], b[2]
            );
        }
        b
    } else {
        None
    };
    // which analysis to render with
    let roll: Option<RollAnalysis> = if a.roll_analysis {
        let pairs: Vec<(String, InvertInfo)> = files
            .iter()
            .zip(&infos)
            .filter_map(|(f, i)| i.clone().map(|i| (f.to_string_lossy().into_owned(), i)))
            .collect();
        let name = a.roll_name.clone().unwrap_or_else(|| {
            let folder = if folder_mode {
                a.target.clone()
            } else {
                a.target.parent().map(Path::to_path_buf).unwrap_or_default()
            };
            negative::roll::auto_name(&folder, pairs.len())
        });
        let r = RollAnalysis::from_frames(&name, &pairs)?;
        let lp = lib_path(&a.roll_library);
        RollLibrary::update(&lp, |lib| {
            lib.put(r.clone());
            Ok(())
        })?;
        eprintln!(
            "   roll analysis '{}' from {} frames saved to {}",
            r.name,
            r.frames.len(),
            lp.display()
        );
        Some(r)
    } else if let Some(key) = &a.roll {
        let lib = RollLibrary::load(&lib_path(&a.roll_library))?;
        Some(
            lib.find(key)
                .cloned()
                .ok_or_else(|| format!("no roll '{key}' in the library"))?,
        )
    } else {
        None
    };
    let master: Option<(InvertInfo, FrameInfo)> = match &a.r#match {
        Some(m) => {
            let c = negative::convert(m, &opts, &Job::default())?;
            eprintln!(
                "   match master {}: analysis copied to every frame",
                m.display()
            );
            Some((c.info, c.frame))
        }
        None => None,
    };

    // the per-image Analysis selector, recorded in each frame's film metadata
    let analysis_ref = match (&roll, &a.r#match) {
        (Some(r), _) => format!("roll: {} ({:?})", r.name, roll_mode),
        (None, Some(m)) => format!(
            "match: {}",
            m.file_name().unwrap_or_default().to_string_lossy()
        ),
        _ => "this image only".to_string(),
    };
    let mut results = vec![];
    let mut outputs = vec![];
    let mut written: Vec<PathBuf> = vec![];
    let mut failed = 0;
    for (i, f) in files.iter().enumerate() {
        let stem = f
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let out = a.out.join(format!("{stem}.{}", copy.extension()));
        let targets = output_paths(&out, &stem, a.xmp, a.tiff);
        // no output may land on any file the run reads (e.g. a.nef's TIFF copy onto a.tif, or onto
        // the --match master), nor on the roll library --roll-analysis writes, nor on an earlier
        // frame's output (two inputs with one stem)
        let read_ids: Vec<(u64, u64)> = reads.iter().filter_map(|f| file_id(f)).collect();
        let clash = targets.iter().find_map(|t| {
            if file_id(t).is_some_and(|id| read_ids.contains(&id)) {
                Some((t, "is an input file"))
            } else if a.roll_analysis && roll_lib.as_ref().is_some_and(|l| same_destination(t, l)) {
                Some((t, "is the roll library"))
            } else if written.iter().any(|w| same_destination(t, w)) {
                Some((t, "is another frame's output"))
            } else {
                None
            }
        });
        if let Some((t, why)) = clash {
            failed += 1;
            eprintln!(
                "{}/{total} {stem}: FAILED (output {} {why})",
                i + 1,
                t.display()
            );
            continue;
        }
        written.extend(targets.iter().cloned());
        if !a.force
            && let Some(t) = targets.iter().find(|t| t.exists())
        {
            if !folder_mode {
                return Err(format!("{} exists (use --force to overwrite)", t.display()).into());
            }
            eprintln!("{}/{total} {stem}: skip ({} exists)", i + 1, t.display());
            if out.exists() {
                outputs.push(out);
            }
            continue;
        }
        // the frame's own analysis, then the roll's / master's view of it
        let analysis = match (&roll, &master, &infos[i]) {
            (Some(r), _, Some(own)) => Some(r.apply(own, roll_mode)),
            (Some(r), _, None) => match negative::convert(f, &opts, &Job::default()) {
                Ok(c) => Some(r.apply(&c.info, roll_mode)),
                Err(e) => {
                    failed += 1;
                    eprintln!("{}/{total} {stem}: FAILED ({e})", i + 1);
                    continue;
                }
            },
            (None, Some((m, _)), _) => Some(m.clone()),
            _ => None,
        };
        let job = Job {
            shared_base: base,
            frame: frames[i].take(),
            level_deg: levels[i],
            analysis,
            roll_rotate,
            roll_flip: roll_flip[i],
            scene: scenes[i],
        };
        match convert_one(
            f,
            &out,
            &stem,
            &opts,
            &job,
            &copy,
            meta.as_ref(),
            &analysis_ref,
            a.xmp,
            a.tiff,
        ) {
            Ok((v, cap, warns)) => {
                eprintln!(
                    "{}/{total} {stem}: {} {} conf={:.2} {} base={} ({}){}",
                    i + 1,
                    v["source"].as_str().unwrap_or(""),
                    v["detector"].as_str().unwrap_or(""),
                    v["confidence"].as_f64().unwrap_or(0.0),
                    if v["is_bw"].as_bool().unwrap_or(false) {
                        "bw"
                    } else {
                        "color"
                    },
                    v["film_base_rgb"],
                    v["base_source"].as_str().unwrap_or(""),
                    if v["blank"].as_bool().unwrap_or(false) {
                        " BLANK"
                    } else {
                        ""
                    }
                );
                for w in &warns {
                    eprintln!("   warning: {}", w.message);
                }
                let mut v = v;
                v["warnings"] = serde_json::to_value(&warns)?;
                if !need_pass1 {
                    captures.push(cap);
                }
                results.push(v);
                outputs.push(out);
            }
            Err(e) => {
                failed += 1;
                eprintln!("{}/{total} {stem}: FAILED ({e})", i + 1);
            }
        }
    }
    // roll checks, attached to the frames they concern (the JSON stays a flat list of records)
    for w in warnings::roll_checks(&captures) {
        eprintln!(
            "warning: {}: {}",
            w.file.as_deref().unwrap_or(""),
            w.message
        );
        if let Some(r) = results
            .iter_mut()
            .find(|r| r["file"].as_str() == w.file.as_deref())
            && let Some(list) = r["warnings"].as_array_mut()
        {
            list.push(serde_json::to_value(&w)?);
        }
    }
    // (each destination is checked once more right before its write: the batch may have run long)
    if let Some(j) = &a.json {
        let records = serde_json::to_string_pretty(&results)?;
        check_side_file("--json", j, &reads, a.force)?;
        std::fs::write(j, records)?;
    }
    if let Some(c) = &a.contact {
        let guard = || check_side_file("--contact", c, &reads, a.force);
        write_contact(&outputs, c, 6, 400, &guard)?;
    }
    eprintln!("done: {} converted, {failed} failed", results.len());
    Ok(if failed > 0 {
        ExitCode::from(2)
    } else {
        ExitCode::SUCCESS
    })
}

fn capture_of(f: &Path, c: &negative::Converted) -> FrameCapture {
    let b = c.info.film_base_rgb;
    FrameCapture {
        file: f.to_string_lossy().into_owned(),
        base_luma: (c.info.base_source == "rebate")
            .then(|| negative::luma([b[0] as f32, b[1] as f32, b[2] as f32]) as f64),
        exposure_time: c.capture.exposure_time,
        f_number: c.capture.f_number,
        iso: c.capture.iso,
    }
}

/// Every file one frame writes: the copy, the XMP sidecar, the phase-1 16-bit TIFF.
fn output_paths(out: &Path, stem: &str, xmp: bool, tiff16: bool) -> Vec<PathBuf> {
    let mut v = vec![out.to_path_buf()];
    if xmp {
        v.push(out.with_extension("xmp"));
    }
    if tiff16 {
        v.push(out.with_file_name(format!("{stem}.tif")));
    }
    v
}

/// A file's identity on disk (device, inode), so case-insensitive names, symlinks and hard links
/// match too; `None` when it does not exist yet.
#[cfg(unix)]
fn file_id(p: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(p).ok().map(|m| (m.dev(), m.ino()))
}

/// A file's identity where std has no stable file index (Windows): its canonical path, case folded,
/// hashed. Symlinks and other spellings match; hard links do not.
#[cfg(not(unix))]
fn file_id(p: &Path) -> Option<(u64, u64)> {
    use std::hash::{Hash, Hasher};
    let c = std::fs::canonicalize(p).ok()?;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    c.to_string_lossy().to_lowercase().hash(&mut h);
    Some((0, h.finish()))
}

/// Folders the run reads without naming them: the settings folder (defaults, presets, the
/// clipboard, the default roll library) and the models folder (models, the word list). Nothing
/// is ever written inside them.
fn read_folders() -> Vec<PathBuf> {
    let mut v = vec![settings::data_dir()];
    if let Some(m) = negative::person::PersonModel::default_path().parent() {
        v.push(m.to_path_buf());
    }
    v
}

/// The folder of `read_folders` that `dest` would land in, if any (compared canonical and case
/// folded, as a case-insensitive volume matches; `dest`'s own folder must exist).
fn in_read_folder(dest: &Path, folders: &[PathBuf]) -> Option<PathBuf> {
    let dir = match dest.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => Path::new("."),
    };
    let fold = |p: &Path| PathBuf::from(p.to_string_lossy().to_lowercase());
    let d = fold(&std::fs::canonicalize(dir).ok()?);
    folders
        .iter()
        .find(|f| std::fs::canonicalize(f).is_ok_and(|c| d.starts_with(fold(&c))))
        .cloned()
}

/// Refuses a file written beside the positives (`--json`, `--contact`, `contact -o`) that would
/// replace a file the run reads (never, `--force` included), a folder, or any other existing file
/// without `--force`. Its folder is created first: a path through a folder that does not exist
/// yet (`new/../scan.tif`) has no identity to compare until it does, and that goes for the files
/// read as much as for the destination, so they are identified here, not ahead of time.
fn check_side_file(flag: &str, dest: &Path, reads: &[PathBuf], force: bool) -> Res<()> {
    if let Some(d) = dest.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(d)?;
    }
    if let Some(f) = in_read_folder(dest, &read_folders()) {
        return Err(format!(
            "{flag} {} is inside {}, which negcraft reads (never written, even with --force)",
            dest.display(),
            f.display()
        )
        .into());
    }
    let m = match std::fs::metadata(dest) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("{flag} {}: {e}", dest.display()).into()),
    };
    let id = file_id(dest);
    let why = if reads.iter().any(|r| file_id(r) == id) {
        "is an input file (never replaced, even with --force)"
    } else if m.is_dir() {
        "is a folder"
    } else if !force {
        "exists (use --force to overwrite)"
    } else {
        return Ok(());
    };
    Err(format!("{flag} {} {why}", dest.display()).into())
}

/// Whether two destinations are one file: by identity when both exist (hard links), otherwise by
/// path, for files the run has yet to write.
fn same_destination(a: &Path, b: &Path) -> bool {
    match (file_id(a), file_id(b)) {
        (Some(a), Some(b)) => a == b,
        _ => planned_path(a) == planned_path(b),
    }
}

/// A path that compares equal however it is spelled, for files that may not exist yet (so have no
/// `file_id`): a symlink followed to where a write would land, the folder resolved, the name
/// lower-cased as a case-insensitive volume matches it.
fn planned_path(p: &Path) -> PathBuf {
    let mut p = p.to_path_buf();
    for _ in 0..16 {
        let Ok(to) = std::fs::read_link(&p) else {
            break;
        };
        p = p.parent().unwrap_or(Path::new("")).join(to);
    }
    let dir = match p.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => Path::new("."),
    };
    let name = p
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    std::fs::canonicalize(dir)
        .unwrap_or_else(|_| dir.to_path_buf())
        .join(name)
}

fn convert_one(
    f: &Path,
    out: &Path,
    stem: &str,
    opts: &ConvertOptions,
    job: &Job,
    copy: &PositiveCopy,
    meta: Option<&FilmMetadata>,
    analysis_ref: &str,
    xmp_sidecar: bool,
    tiff16: bool,
) -> Res<(serde_json::Value, FrameCapture, Vec<warnings::Warning>)> {
    let c = negative::convert(f, opts, job)?;
    let source = serde_json::to_value(c.source)?
        .as_str()
        .unwrap_or("")
        .to_string();
    let m = meta
        .cloned()
        .unwrap_or_default()
        .with_conversion(opts, &source);
    let m = FilmMetadata {
        analysis: Some(analysis_ref.into()),
        ..m
    };
    let caption = m.caption(&CaptionOptions::default());
    let xmp = m.to_xmp(Some(&caption), &m.keywords());
    negative::output::save_positive(&c.positive, out, copy, Some(&xmp))?;
    if xmp_sidecar {
        std::fs::write(out.with_extension("xmp"), &xmp)?;
    }
    if tiff16 {
        negative::output::save_tiff16(&c.positive, &out.with_file_name(format!("{stem}.tif")))?;
    }
    let mut warns =
        warnings::input_checks(&f.to_string_lossy(), c.source, c.bits, c.camera.as_deref());
    warns.extend(c.warnings.iter().cloned());
    let cap = capture_of(f, &c);
    Ok((record(f, &c), cap, warns))
}

/// Python's `round(v, 4)`: correctly rounded from the exact binary value, ties to even. Rust's `{:.4}`
/// formatting rounds the same way (0.03125 → 0.0312).
fn r4(v: f64) -> f64 {
    format!("{v:.4}").parse().unwrap_or(v)
}

/// The record `negconvert.py --json` writes (`{"file", **asdict(frame), **info}`, flat, with `info`'s
/// rounded values), plus the phase-2 fields.
fn record(file: &Path, c: &negative::Converted) -> serde_json::Value {
    let (f, i) = (&c.frame, &c.info);
    serde_json::json!({
        "file": file.to_string_lossy(),
        "crop_frac": f.crop_frac,
        "crop_px": c.crop_px,
        "photo_px": c.photo_px,
        "confidence": f.confidence,
        "is_full_bleed": f.is_full_bleed,
        "strip_orient": f.strip_orient,
        "film_base_rgb": i.film_base_rgb.map(r4),
        "base_source": i.base_source,
        "is_bw": i.is_bw,
        "base_spread": r4(i.base_spread),
        "chroma_ratio": r4(i.chroma_ratio),
        "density_lo": i.density_lo.map(r4),
        "density_hi": i.density_hi.map(r4),
        "median_t": r4(i.median_t),
        "auto_gamma": r4(i.auto_gamma),
        "rotation": i.rotation,
        "source": c.source,
        "detector": c.detector,
        "level_deg": c.level_deg,
        "film_type": i.film_type,
        "blank": i.blank,
        "camera": c.camera,
        "linearised_by": c.linearised_by,
        "backlight_rgb": c.sprocket.backlight_rgb.map(|b| b.map(r4)),
        "sprocket_status": c.sprocket.status,
        "orientation": c.orientation,
        "flipped": c.flipped,
        "edge_print": c.edge_print,
        "wb_fallback": i.wb_fallback,
    })
}

fn roll_cmd(cmd: RollCmd, library: Option<PathBuf>) -> Res<ExitCode> {
    let lp = lib_path(&library);
    // reads use the file as it is now; every change is one locked load-change-save
    let lib = RollLibrary::load(&lp)?;
    match cmd {
        RollCmd::Create {
            files,
            name,
            group,
            opts,
        } => {
            let o = build_options(&opts)?;
            let mut list = vec![];
            for f in &files {
                if f.is_dir() {
                    list.extend(negative::find_inputs(f)?);
                } else {
                    list.push(f.clone());
                }
            }
            let mut pairs = vec![];
            for f in &list {
                match negative::convert(f, &o, &Job::default()) {
                    Ok(c) => pairs.push((f.to_string_lossy().into_owned(), c.info)),
                    Err(e) => eprintln!("{}: skipped ({e})", f.display()),
                }
            }
            let folder = list
                .first()
                .and_then(|f| f.parent())
                .map(Path::to_path_buf)
                .unwrap_or_default();
            let name = name.unwrap_or_else(|| negative::roll::auto_name(&folder, pairs.len()));
            let mut r = RollAnalysis::from_frames(&name, &pairs)?;
            r.group = group;
            println!("{}", serde_json::to_string_pretty(&r)?);
            RollLibrary::update(&lp, |lib| {
                lib.put(r);
                Ok(())
            })?;
        }
        RollCmd::Calibrate {
            file,
            name,
            group,
            opts,
        } => {
            let o = build_options(&opts)?;
            let c = negative::convert(&file, &o, &Job::default())?;
            let mut r =
                RollAnalysis::from_frames(&name, &[(file.to_string_lossy().into_owned(), c.info)])?;
            r.group = group;
            println!("{}", serde_json::to_string_pretty(&r)?);
            RollLibrary::update(&lp, |lib| {
                lib.put(r);
                Ok(())
            })?;
        }
        RollCmd::List => {
            for r in &lib.rolls {
                let hidden = lib.hidden_groups.contains(&r.group);
                println!(
                    "{}/{}\t{} frame(s){}{}",
                    r.group,
                    r.name,
                    r.frames.len(),
                    if r.single_frame { ", single-frame" } else { "" },
                    if hidden { " (hidden group)" } else { "" }
                );
            }
        }
        RollCmd::Show { name } => {
            let r = lib.find(&name).ok_or_else(|| format!("no roll '{name}'"))?;
            println!("{}", serde_json::to_string_pretty(r)?);
        }
        RollCmd::Rename { name, new_name } => {
            RollLibrary::update(&lp, |lib| lib.rename(&name, &new_name))?;
        }
        RollCmd::Group { name, group } => {
            RollLibrary::update(&lp, |lib| lib.set_group(&name, &group))?;
        }
        RollCmd::Remove { name } => {
            let r = RollLibrary::update(&lp, |lib| lib.remove(&name))?;
            eprintln!("removed roll {}/{} from {}", r.group, r.name, lp.display());
        }
        RollCmd::HideGroup { group } => {
            RollLibrary::update(&lp, |lib| {
                if !lib.hidden_groups.contains(&group) {
                    lib.hidden_groups.push(group);
                }
                Ok(())
            })?;
        }
        RollCmd::ShowGroup { group } => {
            RollLibrary::update(&lp, |lib| {
                lib.hidden_groups.retain(|g| *g != group);
                Ok(())
            })?;
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn split(s: &str) -> Vec<&str> {
    s.split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .collect()
}

/// A settings file: partial ConvertOptions JSON over the defaults.
fn load_settings(p: &Path) -> Res<ConvertOptions> {
    let mut o = ConvertOptions::default();
    if p.exists() {
        let v: serde_json::Value = settings::read_json(p)?;
        settings::apply(&mut o, &v)?;
    }
    Ok(o)
}

fn save_settings(p: &Path, o: &ConvertOptions) -> Res<()> {
    settings::write_json(p, o)?;
    Ok(())
}

fn settings_cmd(cmd: SettingsCmd) -> Res<ExitCode> {
    match cmd {
        SettingsCmd::Copy { file, groups } => {
            let o = load_settings(&file)?;
            let f = settings::fields(&split(&groups))?;
            let c = settings::copy(&o, &f)?;
            eprintln!(
                "copied {} setting(s) to {}",
                c.fields.len(),
                settings::clipboard_path().display()
            );
        }
        SettingsCmd::Paste { files, only } => {
            let only = match &only {
                Some(s) => Some(settings::fields(&split(s))?),
                None => None,
            };
            for f in files {
                let mut o = load_settings(&f)?;
                settings::paste(&mut o, only.as_deref())?;
                save_settings(&f, &o)?;
                eprintln!("pasted into {}", f.display());
            }
        }
        SettingsCmd::Sync {
            master,
            targets,
            groups,
        } => {
            let m = load_settings(&master)?;
            let f = settings::fields(&split(&groups))?;
            for t in targets {
                let mut o = load_settings(&t)?;
                settings::sync(&m, std::slice::from_mut(&mut o), &f)?;
                save_settings(&t, &o)?;
                eprintln!("synced {} setting(s) into {}", f.len(), t.display());
            }
        }
        SettingsCmd::Show { file } => {
            let o = match file {
                Some(f) => load_settings(&f)?,
                None => ConvertOptions::default(),
            };
            println!("{}", serde_json::to_string_pretty(&o)?);
        }
        SettingsCmd::Groups => {
            for (g, f) in settings::GROUPS {
                println!("{g}: {}", f.join(", "));
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn preset_cmd(cmd: PresetCmd) -> Res<ExitCode> {
    match cmd {
        PresetCmd::List => {
            let d: settings::Defaults =
                settings::read_json(&settings::defaults_path()).unwrap_or_default();
            for p in settings::list_presets() {
                let mark =
                    if d.color.as_deref() == Some(&p.name) || d.bw.as_deref() == Some(&p.name) {
                        " (default)"
                    } else {
                        ""
                    };
                println!(
                    "{}/{}{}{}",
                    p.group,
                    p.name,
                    if p.bw { " [B&W]" } else { "" },
                    mark
                );
            }
        }
        PresetCmd::Show { name } => {
            let p = settings::find_preset(&name).ok_or_else(|| format!("no preset '{name}'"))?;
            println!("{}", serde_json::to_string_pretty(&p)?);
        }
        PresetCmd::Save {
            name,
            from,
            group,
            include,
            bw,
        } => {
            let o = load_settings(&from)?;
            let f = settings::fields(&split(&include))?;
            let p = settings::Preset::from_options(&name, &group, bw, &o, &f)?;
            let path = settings::save_preset(&p)?;
            eprintln!("saved {}", path.display());
        }
        PresetCmd::Default { name, bw } => {
            let d = settings::make_default(&name, bw)?;
            println!("{}", serde_json::to_string_pretty(&d)?);
        }
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    #[test]
    fn r4_matches_python_round() {
        // Python: round(0.03125, 4) == 0.0312; round(0.00015, 4) == 0.0001 (0.00015 is below the tie in
        // binary); round(1.23456, 4) == 1.2346; round(-0.0652, 4) == -0.0652
        assert_eq!(super::r4(0.03125), 0.0312);
        assert_eq!(super::r4(0.00015), 0.0001);
        assert_eq!(super::r4(1.23456), 1.2346);
        assert_eq!(super::r4(-0.0652), -0.0652);
    }

    #[test]
    fn bw_paper_and_toner_flags() {
        let a = super::OptArgs {
            profile: "lab-standard".into(),
            bw_paper: Some("warm".into()),
            bw_toner: Some("split".into()),
            toner_strength: Some(40.0),
            ..Default::default()
        };
        let o = super::build_options(&a).unwrap();
        assert_eq!(o.bw_paper, negative::print::BwPaper::Warm);
        assert_eq!(o.bw_toner, negative::print::BwToner::Split);
        assert_eq!(o.bw_toner_strength, 40.0);
        let bad = super::OptArgs {
            profile: "lab-standard".into(),
            toner_strength: Some(140.0),
            ..Default::default()
        };
        assert!(super::build_options(&bad).is_err(), "strength is 0..100");
        let bad = super::OptArgs {
            profile: "lab-standard".into(),
            bw_paper: Some("baryta".into()),
            ..Default::default()
        };
        assert!(super::build_options(&bad).is_err(), "unknown paper");
    }

    #[test]
    fn legacy_curve_flags_switch_to_custom_from_the_profile() {
        let a = super::OptArgs {
            profile: "lab-standard".into(),
            contrast: Some(1.1),
            ..Default::default()
        };
        let o = super::build_options(&a).unwrap();
        assert_eq!(o.tone_profile, negative::tone::ToneProfile::Custom);
        assert_eq!(o.contrast, 1.1);
        assert_eq!(o.pivot, negative::tone::CurveParams::LAB_STANDARD.pivot);
    }
}
