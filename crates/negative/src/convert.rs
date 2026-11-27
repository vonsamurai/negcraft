//! Per-file conversion: read the source, find the frame, sample the film base, analyse, render.
//!
//! [`convert`] is the general entry point (any source, crop modes, base eyedropper, a supplied
//! analysis for Match / roll analysis). [`convert_file`] keeps the phase-1 signature.

use crate::autocrop::{self, FrameDetection};
use crate::frame::{self, FrameInfo, sample_brightest};
use crate::invert::{
    ConvertOptions, CropMode, FilmType, FlipMode, InvertInfo, Renderer, WbMode, analyze,
};
use crate::output::rotate_ccw;
use crate::raw::Negative;
use crate::source::{self, Loaded, SourceKind};
use crate::{Error, Result};
use lightcraft_raster::Rgb32f;
use std::path::{Path, PathBuf};

/// Frame geometry and film base of one camera raw (`analyze_frame`, the D3200 holder detector).
pub fn analyze_file(path: &Path) -> Result<FrameInfo> {
    let neg = Negative::open(path)?;
    analyze_holder(&neg, path)
}

fn analyze_holder(neg: &Negative, path: &Path) -> Result<FrameInfo> {
    let (lin_half, gray) = neg.half_and_preview()?;
    frame::analyze(&path.to_string_lossy(), &gray, &lin_half)
}

/// Converted frame: the positive (display-referred, rotated) plus everything decided on the way.
pub struct Converted {
    pub frame: FrameInfo,
    pub info: InvertInfo,
    pub positive: Rgb32f,
    /// Crop in full-resolution pixels (x0, y0, x1, y1), after straightening.
    pub crop_px: (usize, usize, usize, usize),
    /// The photo inside it (what the analysis reads); equal to `crop_px` except with
    /// `crop: sprockets`.
    pub photo_px: (usize, usize, usize, usize),
    pub source: SourceKind,
    /// "holder", "frame", "none" or "given".
    pub detector: String,
    /// Straightening applied, degrees (counter-clockwise positive).
    pub level_deg: f64,
    /// Camera make/model and software found in the file.
    pub camera: Option<String>,
    pub software: Option<String>,
    pub bits: u8,
    /// How the values were linearised.
    pub linearised_by: String,
    pub capture: source::Capture,
    /// The sprocket holes and what they say about the light (always measured).
    pub sprocket: crate::sprocket::SprocketLight,
    /// Conversion warnings for the user (e.g. `sprocket_wb_unavailable`).
    pub warnings: Vec<crate::warnings::Warning>,
    /// Auto rotate's decision (`auto_rotate`), applied when confident or taken from the roll.
    pub orientation: Option<crate::orient::Orientation>,
    /// Edge-print evidence (`flip: auto`).
    pub edge_print: Option<crate::edgeprint::EdgePrint>,
    /// The positive was mirrored.
    pub flipped: bool,
}

/// Everything besides the options that a conversion can be given.
#[derive(Clone, Debug, Default)]
pub struct Job {
    /// Roll-wide film base (overrides per-frame sampling, not the eyedropper).
    pub shared_base: Option<[f64; 3]>,
    /// A frame analysis to reuse (crop + base) instead of detecting. Its crop is final (no choke).
    pub frame: Option<FrameInfo>,
    /// Straightening that goes with `frame` (from the run that produced it), degrees.
    pub level_deg: f64,
    /// An analysis to render with (Match, roll analysis) instead of analysing this frame.
    pub analysis: Option<InvertInfo>,
    /// The roll's majority orientation (ccw degrees, for the unflipped frame): auto rotate's
    /// tie-break for frames without a confident decision ([`crate::orient::roll_majority`]).
    pub roll_rotate: Option<u32>,
    /// The verdict of the frame's strip (`flip: auto`, D82): mirrored or not, for a frame whose own
    /// edge print decides nothing ([`crate::edgeprint::strip_verdicts`]).
    pub roll_flip: Option<bool>,
    /// The picture's words as already read for this frame (D84,
    /// [`crate::edgeprint::EdgePrint::scene`]): a folder's second pass reuses its first's reading.
    pub scene: Option<[f32; 4]>,
}

/// `process_nef` without writing files. `shared_base` overrides the per-frame base; `frame` reuses an
/// earlier analysis.
pub fn convert_file(
    path: &Path,
    o: &ConvertOptions,
    shared_base: Option<[f64; 3]>,
    frame: Option<FrameInfo>,
) -> Result<Converted> {
    convert(
        path,
        o,
        &Job {
            shared_base,
            frame,
            ..Default::default()
        },
    )
}

/// Holder-detector confidence below which Auto crop tries the generic frame detector.
const HOLDER_MIN_CONF: f64 = 0.9;

/// Convert any supported file.
pub fn convert(path: &Path, o: &ConvertOptions, job: &Job) -> Result<Converted> {
    o.validate()?;
    let loaded = source::load(path, o.source, o.input_gamma)?;
    convert_loaded(path, loaded, o, job)
}

/// [`convert`] on an already loaded source.
pub fn convert_loaded(
    path: &Path,
    loaded: Loaded,
    o: &ConvertOptions,
    job: &Job,
) -> Result<Converted> {
    let (crop, mut c) = prepare_loaded(path, loaded, o, job)?;
    let file = path.to_string_lossy().into_owned();
    let r = Renderer::new(&c.info, o);
    let mut positive = if c.photo_px == c.crop_px {
        r.render(&crop)
    } else {
        // the photo within the crop (a strip's frame bound can cut a photo crop that ran into the
        // gap)
        let (px0, py0, px1, py1) = c.photo_px;
        let (x0, y0, x1, y1) = c.crop_px;
        let inside = |v: usize, a: usize, b: usize| v.clamp(a, b) - a;
        r.render_film(
            &crop,
            (
                inside(px0, x0, x1),
                inside(py0, y0, y1),
                inside(px1, x0, x1),
                inside(py1, y0, y1),
            ),
        )
    };
    drop(crop);
    // orientation read on the frame as scanned: the cues need not hold mirrored (a person found
    // upright as scanned can fall under the people cue's threshold mirrored, DSC_0279)
    let own = o
        .auto_rotate
        .then(|| crate::orient::detect(&positive, crate::orient::FaceModel::shared()));
    // flip (D59) before rotating: a mirrored scan is mirrored the way it was scanned
    c.flipped = match o.flip {
        FlipMode::Off => false,
        FlipMode::On => true,
        FlipMode::Auto => {
            // the frame's edge print read as text (D82), else its strong glyph evidence, else the
            // words in the picture (D84), else its strip's or sitting's verdict (`roll_flip`: the
            // frames scanned with it, D82/D85), else its own weaker glyph evidence
            let own = c.edge_print.as_ref();
            let text = own.and_then(|e| e.text_verdict());
            let strong = own.and_then(|e| e.verdict(crate::edgeprint::STRONG_VOTES));
            if text.or(strong).is_none()
                && let Some(e) = c.edge_print.as_mut()
            {
                e.scene = job.scene.unwrap_or_else(|| scene_text(&positive));
            }
            let own = c.edge_print.as_ref();
            let scene = own.and_then(|e| e.scene_verdict());
            let roll = job.roll_flip;
            let weak = own.and_then(|e| e.verdict(crate::edgeprint::MIN_VOTES));
            match (text.or(strong).or(scene), roll, weak) {
                (Some(v), _, _) | (None, Some(v), _) | (None, None, Some(v)) => v,
                (None, None, None) => {
                    c.warnings.push(crate::warnings::Warning {
                        code: "flip_unknown".into(),
                        file: Some(file.clone()),
                        message: "no readable edge print: not flipped".into(),
                    });
                    false
                }
            }
        }
    };
    if c.flipped {
        use rayon::prelude::*;
        let w = positive.width;
        positive
            .data
            .par_chunks_mut(w)
            .for_each(|row| row.reverse());
    }
    let mut rotate = o.rotate;
    if let Some(mut own) = own {
        if c.flipped {
            // a mirror turns 90 into 270
            own.rotate_ccw = (360 - own.rotate_ccw) % 360;
            own.scores = [own.scores[0], own.scores[3], own.scores[2], own.scores[1]];
        }
        // the folder's majority only when asked for (`roll_prior`); it is for unflipped frames: a
        // mirror turns 90 into 270
        let majority = job
            .roll_rotate
            .filter(|_| o.roll_prior)
            .map(|r| if c.flipped { (360 - r) % 360 } else { r });
        let d = crate::orient::with_roll_prior(&own, majority);
        if d.confident() || d.cue == "roll" {
            rotate = (rotate + d.rotate_ccw) % 360;
        }
        if !d.confident() {
            c.warnings.push(crate::warnings::Warning {
                code: "orientation_uncertain".into(),
                file: Some(file),
                message: if d.cue == "roll" {
                    format!(
                        "orientation uncertain: the roll's majority ({} degrees) used",
                        d.rotate_ccw
                    )
                } else {
                    "orientation uncertain: left as it is".into()
                },
            });
        }
        c.orientation = Some(d);
    }
    if rotate != 0 {
        positive = rotate_ccw(&positive, rotate);
    }
    c.info.rotation = rotate;
    c.positive = positive;
    Ok(c)
}

/// Everything up to the render: the cropped linear frame and a [`Converted`] whose `positive` is
/// empty (crop, analysis, detection facts).
pub fn prepare(path: &Path, o: &ConvertOptions, job: &Job) -> Result<(Rgb32f, Converted)> {
    o.validate()?;
    let loaded = source::load(path, o.source, o.input_gamma)?;
    prepare_loaded(path, loaded, o, job)
}

/// Neutral picker: the Temp/Tint that make the area around `p` (fractions of the cropped, unrotated
/// frame; a 1 % window) neutral, starting from the current settings (clamped to ±200).
pub fn neutral_point(
    path: &Path,
    o: &ConvertOptions,
    job: &Job,
    p: [f64; 2],
) -> Result<(f64, f64)> {
    let (crop, c) = prepare(path, o, job)?;
    neutral_in(&crop, &c.info, o, p)
}

/// [`neutral_point`] on a prepared frame.
pub fn neutral_in(
    crop: &Rgb32f,
    info: &crate::InvertInfo,
    o: &ConvertOptions,
    p: [f64; 2],
) -> Result<(f64, f64)> {
    if !p.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)) {
        return Err(Error::Invalid(
            "neutral point must be fractions in 0..1".into(),
        ));
    }
    if info.is_bw {
        return Ok((o.temp, o.tint));
    }
    let (w, h) = (crop.width, crop.height);
    if w == 0 || h == 0 {
        return Err(Error::Invalid("empty frame".into()));
    }
    let r = (w.min(h) / 100).max(1);
    let (cx, cy) = (
        ((p[0] * w as f64) as usize).min(w - 1),
        ((p[1] * h as f64) as usize).min(h - 1),
    );
    let ren = Renderer::new(info, o);
    let mut acc = [0f64; 3];
    let mut n = 0f64;
    for y in cy.saturating_sub(r)..(cy + r + 1).min(h) {
        for x in cx.saturating_sub(r)..(cx + r + 1).min(w) {
            let t = ren.normalised(crop.data[y * w + x]);
            for k in 0..3 {
                acc[k] += t[k];
            }
            n += 1.0;
        }
    }
    let t = acc.map(|v| v / n);
    let m = (t[0] + t[1] + t[2]) / 3.0;
    // the extra shift that equalises the channels (it acts before pre-saturation, which scales
    // deviations), as Temp/Tint on top of the current values
    let f = ren.pre_saturation().max(1e-6);
    let (dt, dn) =
        crate::color::shift_to_temp_tint([(m - t[0]) / f, (m - t[1]) / f, (m - t[2]) / f]);
    Ok((
        (o.temp + dt).clamp(-200.0, 200.0),
        (o.tint + dn).clamp(-200.0, 200.0),
    ))
}

/// Where a frame was found and how to straighten it ([`detect_with`]).
#[derive(Clone, Debug)]
pub struct Detected {
    pub frame: FrameInfo,
    /// "holder", "frame" or "none".
    pub detector: &'static str,
    /// Straightening, degrees counter-clockwise (0 unless `auto_level`).
    pub level_deg: f64,
}

/// The crop policy (D34) for one image: `holder` is the holder detector's result when there is one
/// (camera raws, [`analyze_file`]); `image` is the linear scan the generic frame detector reads (any
/// size: the frame comes back in fractions). Auto uses the holder result when it is confident, or a
/// full-bleed strip shaped like a 35 mm frame; otherwise the frame detector, falling back to a weak
/// holder result when that finds no border.
/// A negative's frame-detector or full-bleed crop is then snapped to the film-base band around the
/// image ([`autocrop::trim_to_base_ring`], D47); with `auto_level` a holder crop's tilt is measured
/// too.
pub fn detect_with(
    file: &str,
    holder: Option<FrameInfo>,
    image: &Rgb32f,
    mode: CropMode,
    base: Option<[f64; 3]>,
    positive: bool,
    auto_level: bool,
) -> Detected {
    let mut d = detect_policy(file, holder, image, mode, base, positive, auto_level);
    if d.detector == "none" {
        return d;
    }
    // a confident (not full-bleed) holder crop is the D3200 holder's own frame: not snapped here
    // (D47); the frame's edges trim its border later (D74)
    let holder_frame = d.detector == "holder" && !d.frame.is_full_bleed;
    // no border found (the whole scan, confidence 0): nothing to snap to
    let no_border = d.detector == "frame" && d.frame.confidence <= 0.0;
    if !positive && !holder_frame && !no_border {
        let b = d.frame.film_base_rgb.or(base);
        let (cf, moved) = autocrop::trim_to_base_ring(image, d.frame.crop_frac, b);
        if moved.iter().any(|m| *m) {
            d.frame.crop_frac = cf;
        }
    }
    if auto_level && d.detector == "holder" {
        d.level_deg = autocrop::measure_level(image, d.frame.crop_frac);
    }
    d
}

fn detect_policy(
    file: &str,
    holder: Option<FrameInfo>,
    image: &Rgb32f,
    mode: CropMode,
    base: Option<[f64; 3]>,
    positive: bool,
    auto_level: bool,
) -> Detected {
    if mode == CropMode::None {
        return Detected {
            frame: whole(file),
            detector: "none",
            level_deg: 0.0,
        };
    }
    let holder_ok = |h: &FrameInfo| {
        let c = h.crop_frac;
        let (cw, ch) = (
            (c[2] - c[0]) * image.width as f64,
            (c[3] - c[1]) * image.height as f64,
        );
        let aspect = cw.max(ch) / cw.min(ch).max(1.0);
        // a confident holder crop, or a full-bleed strip crop shaped like a 35 mm frame
        (h.confidence >= HOLDER_MIN_CONF && !h.is_full_bleed)
            || (h.is_full_bleed && (1.38..=1.62).contains(&aspect))
    };
    let use_holder = match (&holder, mode) {
        (Some(_), CropMode::Holder) => true,
        (Some(h), CropMode::Auto) => holder_ok(h),
        _ => false,
    };
    match holder {
        Some(h) if use_holder => Detected {
            frame: h,
            detector: "holder",
            level_deg: 0.0,
        },
        holder => {
            let d = autocrop::detect_frame(image, base, positive);
            match holder {
                // the generic detector found no border: a weak holder result beats none
                Some(h) if d.confidence < 0.5 && h.confidence >= 0.5 && mode == CropMode::Auto => {
                    Detected {
                        frame: h,
                        detector: "holder",
                        level_deg: 0.0,
                    }
                }
                _ => Detected {
                    frame: frame_of(file, &d),
                    detector: "frame",
                    level_deg: if auto_level { d.angle_deg } else { 0.0 },
                },
            }
        }
    }
}

fn prepare_loaded(
    path: &Path,
    loaded: Loaded,
    o: &ConvertOptions,
    job: &Job,
) -> Result<(Rgb32f, Converted)> {
    let Loaded {
        kind,
        image,
        bits,
        negative,
        camera,
        software,
        linearised_by,
        capture,
        to_srgb,
    } = loaded;
    // a positive (or Edit Only) file is display colour: bring its primaries to sRGB, where the
    // render works; a negative's values are densities in the scanner's space and stay as stored.
    // Values over 1 are kept (a matrix or a white balance can lift a channel past 1): exposure
    // and the tone controls can still bring that detail back; the render clips at the end.
    let mut image = image;
    if let (Some(m), FilmType::Positive | FilmType::EditOnly) = (to_srgb, o.film_type) {
        use rayon::prelude::*;
        image.data.par_iter_mut().for_each(|p| {
            let v = *p;
            *p = [0, 1, 2].map(|r| (m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2]).max(0.0));
        });
    }
    let file = path.to_string_lossy().into_owned();
    // sprocket light (D55): measured on the whole scan, in the colour the render works in
    let sprocket = crate::sprocket::measure(&image);
    let mut warnings = vec![];
    let mut sprocket_base = None;
    let mut sprocket_failed = false;
    if o.wb == WbMode::Sprocket {
        match sprocket.usable() {
            // a positive's (or Edit Only) transmittance: the scan over the bare light
            Some(bl) if matches!(o.film_type, FilmType::Positive | FilmType::EditOnly) => {
                use rayon::prelude::*;
                let inv = bl.map(|v| 1.0 / v.max(1e-6) as f32);
                image
                    .data
                    .par_iter_mut()
                    .for_each(|p| *p = [p[0] * inv[0], p[1] * inv[1], p[2] * inv[2]]);
            }
            // a negative: density on the film base measured between the holes
            Some(_) => sprocket_base = sprocket.rebate_rgb,
            None => {
                sprocket_failed = true;
                let why = match sprocket.status.as_str() {
                    "clipped" => {
                        "the sprocket holes are clipped: lower the scan exposure so the sprocket holes aren't blown out"
                    }
                    "low-confidence" => "the sprocket holes could not be found reliably",
                    "covered" => {
                        "sprocket holes found, but the film is brighter than them: they are covered (a holder or mask), so no bare light shows"
                    }
                    _ => "no sprocket holes found",
                };
                warnings.push(crate::warnings::Warning {
                    code: "sprocket_wb_unavailable".into(),
                    file: Some(file.clone()),
                    message: format!("sprocket-light WB unavailable ({}): {why}", sprocket.status),
                });
            }
        }
    }
    // eyedropper first: it refers to the unrotated, uncropped image
    let point_base = o.base_point.and_then(|p| sample_point(&image, p));
    // Edit Only never detects unless a detector is asked for explicitly
    let mode = match (o.film_type, o.crop) {
        (FilmType::EditOnly, CropMode::Auto) => CropMode::None,
        (_, m) => m,
    };
    // the sprockets crop is placed around the photo crop
    let sprockets = mode == CropMode::Sprockets;
    let mode = if sprockets { CropMode::Auto } else { mode };
    let (frame, detector, level) = match (&job.frame, mode) {
        (Some(f), _) => (f.clone(), "given", job.level_deg),
        (None, mode) => {
            let holder = match (&negative, mode) {
                (Some(neg), CropMode::Holder | CropMode::Auto) => analyze_holder(neg, path).ok(),
                _ => None,
            };
            let d = detect_with(
                &file,
                holder,
                &image,
                mode,
                point_base.or(job.shared_base),
                o.film_type == FilmType::Positive,
                o.auto_level,
            );
            (d.frame, d.detector, d.level_deg)
        }
    };
    drop(negative);
    if level != 0.0 {
        image = autocrop::rotate(&image, -level);
    }
    // a detector crop that took in the sprocket holes (a strip scan): the photo inside them
    let mut frame = frame;
    if job.frame.is_none()
        && detector != "none"
        && let Some(g) = sprocket.holes()
        && let Some(f) = crate::filmcrop::photo_in_strip(&image, frame.crop_frac, g)
    {
        frame.crop_frac = f;
    }
    // no holes: the frame's own edges (D72), on an automatic crop of a negative, when they differ
    // materially from the detector's crop; on the D3200 holder's own frame they only trim its
    // black border (D74: the holder crop is right where a frame is part-exposed); not on a scan
    // where the frame detector found no border at all
    let holder_frame = detector == "holder" && !frame.is_full_bleed;
    let no_border = detector == "frame" && frame.confidence <= 0.0;
    if job.frame.is_none()
        && mode == CropMode::Auto
        && matches!(detector, "holder" | "frame")
        && !no_border
        && o.film_type == FilmType::Negative
        && sprocket.holes().is_none()
        && let Some(f) = crate::edgeframe::frame_by_edges(&image)
        && let Some(f) = if holder_frame {
            crate::edgeframe::trim_within(f, frame.crop_frac)
        } else {
            (crate::edgeframe::iou(f, frame.crop_frac) < crate::edgeframe::REPLACE_BELOW)
                .then_some(f)
        }
    {
        if holder_frame {
            // the look is read on the whole holder frame still (D47)
            frame.analysed_frac = Some(autocrop::choke(
                frame.crop_frac,
                image.width,
                image.height,
                o.choke,
            ));
        }
        frame.crop_frac = f;
    }
    // a given frame is final; its photo is the one it carries (a `sprockets` frame keeps the
    // photo separately, so the holes never enter the analysis when the frame is reused)
    let crop_frac = match (&job.frame, frame.photo_frac) {
        (Some(_), Some(p)) => p,
        (Some(_), None) => frame.crop_frac,
        (None, _) => autocrop::choke(frame.crop_frac, image.width, image.height, o.choke),
    };
    let photo = FrameInfo {
        crop_frac,
        photo_frac: None,
        ..frame.clone()
    };
    let photo_px = photo.crop_px(image.width, image.height);
    {
        let (x0, y0, x1, y1) = photo_px;
        if x1 <= x0 || y1 <= y0 {
            return Err(Error::Invalid(format!("empty crop {:?}", (x0, y0, x1, y1))));
        }
    }
    // sprockets (D57): the film around the photo frame; choke applies to it as well
    // (a given frame is final: it is reused as it is)
    let cf = if sprockets && job.frame.is_none() {
        let geo = sprocket.holes();
        let base = point_base
            .or(job.shared_base)
            .or(sprocket.rebate_rgb)
            .or(frame.film_base_rgb);
        let fc = crate::filmcrop::film_crop(&image, frame.crop_frac, geo, base);
        if !fc.from_holes {
            warnings.push(crate::warnings::Warning {
                code: "sprockets_not_visible".into(),
                file: Some(file.clone()),
                message: "no sprocket holes visible: the sprockets crop runs to the film edges or the holder window".into(),
            });
        }
        FrameInfo {
            crop_frac: autocrop::choke(fc.crop_frac, image.width, image.height, o.choke),
            photo_frac: Some(photo.crop_frac),
            ..frame.clone()
        }
    } else if job.frame.is_some() {
        // reused as given (with its photo, if it carries one)
        frame.clone()
    } else {
        photo.clone()
    };
    let (x0, y0, x1, y1) = cf.crop_px(image.width, image.height);
    if x1 <= x0 || y1 <= y0 {
        return Err(Error::Invalid(format!("empty crop {:?}", (x0, y0, x1, y1))));
    }
    // edge print (flip: auto), read in the rebate: beside the holes, else between the photo and the
    // film edges or holder window
    let edge_print = (o.flip == FlipMode::Auto).then(|| {
        let negative = o.film_type == FilmType::Negative;
        match sprocket.holes() {
            Some(g) => crate::edgeprint::read(&image, g, negative),
            None => {
                let p = photo.crop_frac;
                let horizontal =
                    (p[2] - p[0]) * image.width as f64 >= (p[3] - p[1]) * image.height as f64;
                // the base measured on its own (eyedropper, roll, rebate sample, detector)
                let base = point_base
                    .or(job.shared_base)
                    .or(sprocket.rebate_rgb)
                    .or(frame.film_base_rgb);
                crate::edgeprint::read_rebate(&image, p, horizontal, negative, base)
            }
        }
    });
    // the analysis always reads the photo (plus the border buffer), never the holes or rebate; a
    // holder frame trimmed to its edges is read whole (D74)
    let analysed_px = match photo.analysed_frac {
        Some(a) => FrameInfo {
            crop_frac: a,
            ..photo.clone()
        }
        .crop_px(image.width, image.height),
        None => photo_px,
    };
    let photo_img = (analysed_px != (x0, y0, x1, y1)).then(|| {
        let (px0, py0, px1, py1) = analysed_px;
        Rgb32f {
            width: px1 - px0,
            height: py1 - py0,
            data: (py0..py1)
                .flat_map(|y| {
                    image.data[y * image.width + px0..y * image.width + px1]
                        .iter()
                        .copied()
                })
                .collect(),
        }
    });
    let crop = image.into_crop(x0, y0, x1 - x0, y1 - y0);
    let mut info = match &job.analysis {
        Some(a) => {
            let mut a = a.clone();
            a.rotation = o.rotate;
            a
        }
        None => {
            let (base, src) = match (point_base, job.shared_base, sprocket_base) {
                (Some(b), _, _) => (Some(b), Some("point")),
                (None, Some(b), _) => (Some(b), Some("roll")),
                (None, None, Some(b)) => (Some(b), Some("sprocket")),
                (None, None, None) => (frame.film_base_rgb, None),
            };
            let mut i = analyze(photo_img.as_ref().unwrap_or(&crop), base, o);
            if let Some(s) = src {
                i.base_source = s.into();
            }
            i
        }
    };
    info.rotation = o.rotate;
    info.backlight_rgb = sprocket.backlight_rgb;
    info.backlight_confidence = sprocket.confidence;
    // no sprocket light: the film base when one was measured (rebate, eyedropper, roll), else
    // Auto-Neutral; a positive goes to Auto-Neutral
    info.wb_fallback = sprocket_failed.then(|| {
        let has_base = o.film_type == FilmType::Negative
            && (point_base.is_some()
                || job.shared_base.is_some()
                || frame.film_base_rgb.is_some()
                || sprocket.rebate_rgb.is_some());
        if has_base {
            WbMode::Base
        } else {
            WbMode::Neutral
        }
    });
    let c = Converted {
        frame: cf,
        info,
        positive: Rgb32f {
            width: 0,
            height: 0,
            data: vec![],
        },
        crop_px: (x0, y0, x1, y1),
        photo_px,
        source: kind,
        detector: detector.into(),
        level_deg: level,
        camera,
        software,
        bits,
        linearised_by,
        capture,
        sprocket,
        warnings,
        orientation: None,
        edge_print,
        flipped: false,
    };
    Ok((crop, c))
}

fn whole(file: &str) -> FrameInfo {
    FrameInfo {
        file: file.into(),
        crop_frac: [0.0, 0.0, 1.0, 1.0],
        confidence: 0.0,
        is_full_bleed: false,
        strip_orient: None,
        film_base_rgb: None,
        photo_frac: None,
        analysed_frac: None,
        debug: Default::default(),
    }
}

fn frame_of(file: &str, d: &FrameDetection) -> FrameInfo {
    FrameInfo {
        file: file.into(),
        crop_frac: d.crop_frac,
        confidence: d.confidence,
        is_full_bleed: false,
        strip_orient: None,
        film_base_rgb: d.film_base_rgb,
        photo_frac: None,
        analysed_frac: None,
        debug: Default::default(),
    }
}

/// Film-base eyedropper: median of a small window (1 % of the short side) at `p` (fractions). `None`
/// (auto fallback) when the spot is clipped or too dark to be film base.
pub fn sample_point(img: &Rgb32f, p: [f64; 2]) -> Option<[f64; 3]> {
    let (w, h) = (img.width, img.height);
    if w == 0 || h == 0 {
        return None;
    }
    let r = (w.min(h) / 200).max(2);
    let cx = ((p[0] * w as f64) as usize).min(w - 1);
    let cy = ((p[1] * h as f64) as usize).min(h - 1);
    let mut px = vec![];
    for y in cy.saturating_sub(r)..(cy + r + 1).min(h) {
        for x in cx.saturating_sub(r)..(cx + r + 1).min(w) {
            px.push(img.data[y * w + x]);
        }
    }
    let n = px.len();
    let b = sample_brightest(&px, 1.0, n.min(9))?;
    // blown out (all clipped is filtered by sample_brightest) or nearly black: not a usable base
    if crate::luma(b.map(|v| v as f32)) < 0.01 {
        return None;
    }
    Some(b)
}

/// Supported input files in a folder (camera raws, DNG, TIFF, JPEG), sorted.
pub fn find_inputs(folder: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(folder)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .filter(|p| {
            p.extension().is_some_and(|e| {
                let e = e.to_string_lossy().to_lowercase();
                source::INPUT_EXTENSIONS.contains(&e.as_str())
            })
        })
        .collect();
    v.sort();
    v.dedup();
    Ok(v)
}

/// `*.NEF` / `*.nef` in a folder, sorted.
pub fn find_nefs(folder: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(folder)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "NEF" || e == "nef"))
        .collect();
    v.sort();
    v.dedup();
    Ok(v)
}

/// Roll-wide film base: per-channel median of the frames' bases (`--shared-base`).
pub fn shared_base(frames: &[FrameInfo]) -> Option<[f64; 3]> {
    let bases: Vec<[f64; 3]> = frames.iter().filter_map(|f| f.film_base_rgb).collect();
    if bases.is_empty() {
        return None;
    }
    let med = |c: usize| {
        let mut v: Vec<f64> = bases.iter().map(|b| b[c]).collect();
        v.sort_by(f64::total_cmp);
        let n = v.len();
        if n % 2 == 1 {
            v[n / 2]
        } else {
            (v[n / 2 - 1] + v[n / 2]) / 2.0
        }
    };
    Some([med(0), med(1), med(2)])
}

/// The words in a positive (D84, [`crate::ocr::scene_readings`]): all 0 without the models.
fn scene_text(positive: &Rgb32f) -> [f32; 4] {
    match (
        crate::ocr::TextDetector::shared(),
        crate::ocr::TextModel::shared(),
    ) {
        (Some(det), Some(rec)) => {
            let g = crate::orient::Gray::from_positive(positive, 960);
            crate::ocr::scene_readings(det, rec, &g)
        }
        _ => [0.0; 4],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_picker_neutralises_the_point() {
        // an orange-masked negative with a cast patch in the middle
        let base = [0.8f32, 0.42, 0.22];
        let crop = Rgb32f::from_fn(200, 120, |x, y| {
            let d = if (80..120).contains(&x) && (40..80).contains(&y) {
                [0.55, 0.62, 0.58]
            } else {
                let k = ((x / 9 + y / 7) % 6) as f32;
                [0.3 + 0.1 * k, 0.35 + 0.09 * k, 0.4 + 0.08 * k]
            };
            [0, 1, 2].map(|c| base[c] * 10f32.powf(-d[c]))
        });
        let o = ConvertOptions::default();
        let info = crate::analyze(&crop, Some(base.map(|v| v as f64)), &o);
        let (temp, tint) = neutral_in(&crop, &info, &o, [0.5, 0.5]).unwrap();
        let o2 = ConvertOptions { temp, tint, ..o };
        let t = Renderer::new(&info, &o2).normalised(crop.data[60 * 200 + 100]);
        assert!(
            (t[0] - t[1]).abs() < 1e-3 && (t[1] - t[2]).abs() < 1e-3,
            "temp {temp} tint {tint}: {t:?}"
        );
    }
}
