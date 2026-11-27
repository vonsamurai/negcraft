//! Colour models, looks, B&W papers and toners (D76–D81) on synthetic negatives: every option is
//! visible, each carries its documented signature, neutrals stay neutral where the description
//! says so, nothing clips, and the defaults are untouched.

use negative::color::{ColorModel, Look, hue_deg};
use negative::print::{BwPaper, BwToner};
use negative::{ConvertOptions, Mode, Rgb32f, invert_frame, luma};

const P: usize = 16;
const COLS: usize = 4;

/// Scene patches (linear reflectance).
const NEUTRALS: [f32; 7] = [0.03, 0.06, 0.12, 0.18, 0.36, 0.6, 0.85];
const COLOURS: [(&str, [f32; 3]); 9] = [
    ("red", [0.45, 0.06, 0.05]),
    ("green", [0.08, 0.3, 0.06]),
    ("blue", [0.05, 0.1, 0.4]),
    ("yellow", [0.6, 0.5, 0.06]),
    ("cyan", [0.06, 0.35, 0.45]),
    ("sky", [0.25, 0.4, 0.6]),
    ("skin", [0.5, 0.32, 0.22]),
    ("magenta", [0.4, 0.08, 0.35]),
    ("orange", [0.6, 0.25, 0.05]),
];

fn scene() -> Vec<[f32; 3]> {
    NEUTRALS
        .iter()
        .map(|&v| [v; 3])
        .chain(COLOURS.iter().map(|c| c.1))
        .collect()
}

/// A camera scan of a negative of `scene()`: density 0.6 per decade of exposure on `base`.
fn negative(base: [f32; 3]) -> Rgb32f {
    let s = scene();
    let rows = s.len().div_ceil(COLS);
    let (w, h) = (COLS * P, rows * P);
    let mut data = vec![[0f32; 3]; w * h];
    for y in 0..h {
        for x in 0..w {
            let k = (y / P) * COLS + x / P;
            let e = s.get(k).copied().unwrap_or([0.18; 3]);
            data[y * w + x] =
                [0, 1, 2].map(|c| base[c] * 10f32.powf(-0.6 * (e[c] / 0.18).log10() - 0.4));
        }
    }
    Rgb32f {
        width: w,
        height: h,
        data,
    }
}

const ORANGE: [f32; 3] = [0.8, 0.45, 0.3];
const CLEAR: [f32; 3] = [0.8, 0.8, 0.8];

/// Mean rendered value of each patch (inner 8×8).
fn render(frame: &Rgb32f, base: [f32; 3], o: &ConvertOptions) -> Vec<[f32; 3]> {
    let (out, _) = invert_frame(frame, Some(base.map(|v| v as f64)), o);
    assert!(
        out.data
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v))),
        "values in range"
    );
    (0..scene().len())
        .map(|k| {
            let (x0, y0) = ((k % COLS) * P + 4, (k / COLS) * P + 4);
            let mut s = [0f32; 3];
            for y in y0..y0 + 8 {
                for x in x0..x0 + 8 {
                    let p = out.data[y * out.width + x];
                    for c in 0..3 {
                        s[c] += p[c] / 64.0;
                    }
                }
            }
            s
        })
        .collect()
}

fn colour(o: ConvertOptions) -> Vec<[f32; 3]> {
    render(&negative(ORANGE), ORANGE, &o)
}

fn bw(o: ConvertOptions) -> Vec<[f32; 3]> {
    render(
        &negative(CLEAR),
        CLEAR,
        &ConvertOptions {
            mode: Mode::Bw,
            ..o
        },
    )
}

fn idx(name: &str) -> usize {
    NEUTRALS.len()
        + COLOURS
            .iter()
            .position(|c| c.0 == name)
            .unwrap_or_else(|| panic!("{name}"))
}

/// Index of the 18 % grey patch.
const GREY: usize = 3;

fn mad(a: &[[f32; 3]], b: &[[f32; 3]]) -> f32 {
    let n = (a.len() * 3) as f32;
    a.iter()
        .zip(b)
        .map(|(p, q)| (0..3).map(|c| (p[c] - q[c]).abs()).sum::<f32>())
        .sum::<f32>()
        / n
        * 255.0
}

fn chroma(p: [f32; 3]) -> f32 {
    p.iter().cloned().fold(f32::MIN, f32::max) - p.iter().cloned().fold(f32::MAX, f32::min)
}

/// Signed hue change b − a in degrees (RGB hue: red 0, yellow 60, green 120, cyan 180, blue 240).
fn dh(a: [f32; 3], b: [f32; 3]) -> f32 {
    (hue_deg(b) - hue_deg(a) + 540.0).rem_euclid(360.0) - 180.0
}

fn with_model(m: ColorModel) -> ConvertOptions {
    ConvertOptions {
        color_model: m,
        ..Default::default()
    }
}

fn with_look(l: Look) -> ConvertOptions {
    ConvertOptions {
        look: l,
        ..Default::default()
    }
}

#[test]
fn every_colour_model_and_look_is_visible() {
    let base = colour(ConvertOptions::default());
    let mut seen: Vec<(&str, Vec<[f32; 3]>)> = vec![];
    for (name, o, min) in [
        ("lab-warm", with_model(ColorModel::LabWarm), 6.0),
        ("lab-neutral", with_model(ColorModel::LabNeutral), 4.0),
        ("bw", with_model(ColorModel::Bw), 6.0),
        // None only drops pre-saturation: a saturation signature, smaller
        ("none", with_model(ColorModel::None), 1.5),
        ("natural", with_look(Look::Natural), 3.0),
        ("lab", with_look(Look::Lab), 4.0),
        ("print", with_look(Look::Print), 5.0),
        ("clean", with_look(Look::Clean), 5.0),
    ] {
        let r = colour(o);
        let d = mad(&base, &r);
        eprintln!("{name}: mean abs difference {d:.2} (0-255)");
        assert!(d >= min, "{name} differs by only {d:.2}");
        for (other, r2) in &seen {
            let d = mad(&r, r2);
            assert!(d >= 1.5, "{name} and {other} look alike ({d:.2})");
        }
        seen.push((name, r));
    }
}

#[test]
fn lab_models_turn_blues_teal_and_yellows_golden_and_warm_up() {
    let base = colour(ConvertOptions::default());
    let warm = colour(with_model(ColorModel::LabWarm));
    let neutral = colour(with_model(ColorModel::LabNeutral));
    for r in [&warm, &neutral] {
        // teal blues: blue and sky turn toward cyan (RGB hue down)
        assert!(
            dh(base[idx("blue")], r[idx("blue")]) < -4.0,
            "blue {:?}",
            r[idx("blue")]
        );
        assert!(dh(base[idx("sky")], r[idx("sky")]) < -3.0);
        // golden yellows: yellow turns toward orange and gets richer
        assert!(dh(base[idx("yellow")], r[idx("yellow")]) < -2.0);
        assert!(chroma(r[idx("yellow")]) > chroma(base[idx("yellow")]) * 1.1);
    }
    // warm tint: the grey goes warm (R over B); the neutral variant much less
    let warmth = |p: [f32; 3]| p[0] - p[2];
    let (w0, ww, wn) = (
        warmth(base[GREY]),
        warmth(warm[GREY]),
        warmth(neutral[GREY]),
    );
    eprintln!("grey R-B: basic {w0:.4}, lab-warm {ww:.4}, lab-neutral {wn:.4}");
    assert!(ww - w0 > 0.02, "lab-warm is warm");
    assert!(
        (wn - w0).abs() < 0.5 * (ww - w0),
        "lab-neutral is less warm"
    );
}

#[test]
fn looks_carry_their_signatures() {
    let base = colour(ConvertOptions::default());
    // Natural: less cyan (cyan less saturated, turned toward blue), truer blues
    let nat = colour(with_look(Look::Natural));
    assert!(chroma(nat[idx("cyan")]) < 0.92 * chroma(base[idx("cyan")]));
    assert!(dh(base[idx("cyan")], nat[idx("cyan")]) > 4.0);
    assert!(dh(base[idx("sky")], nat[idx("sky")]) > 2.0);
    // Lab: richer colour, purer neutrals, less cherry red, less cyan sky, peachier (lighter) skin
    let lab = colour(with_look(Look::Lab));
    let mean_c = |r: &[[f32; 3]]| COLOURS.iter().map(|c| chroma(r[idx(c.0)])).sum::<f32>();
    assert!(mean_c(&lab) > 1.1 * mean_c(&base));
    assert!(dh(base[idx("red")], lab[idx("red")]) > 2.0, "less cherry");
    assert!(dh(base[idx("sky")], lab[idx("sky")]) > 3.0, "less cyan sky");
    assert!(
        luma(lab[idx("skin")]) > luma(base[idx("skin")]),
        "peachier skin"
    );
    // Print: saturated colours print denser, greenish shadows
    let print = colour(with_look(Look::Print));
    for c in ["red", "green", "blue", "magenta"] {
        assert!(
            luma(print[idx(c)]) < luma(base[idx(c)]),
            "{c} denser in print"
        );
    }
    let green_cast = |p: [f32; 3]| p[1] - (p[0] + p[2]) / 2.0;
    assert!(
        green_cast(print[0]) - green_cast(base[0]) > 0.004,
        "greenish shadows: {:?} vs {:?}",
        print[0],
        base[0]
    );
    // Clean: more luminosity
    let clean = colour(with_look(Look::Clean));
    for c in ["red", "green", "blue", "magenta", "orange"] {
        assert!(
            luma(clean[idx(c)]) > luma(base[idx(c)]),
            "{c} lighter in clean"
        );
    }
}

#[test]
fn neutrals_stay_neutral_where_the_description_says_so() {
    let grey_cast = |r: &[[f32; 3]], k: usize| chroma(r[k]);
    let base = colour(ConvertOptions::default());
    for (name, o) in [
        ("lab-neutral", with_model(ColorModel::LabNeutral)),
        ("natural", with_look(Look::Natural)),
        ("lab", with_look(Look::Lab)),
        ("print", with_look(Look::Print)),
        ("clean", with_look(Look::Clean)),
    ] {
        let r = colour(o);
        // mid-tone greys (Print keeps its green only in the shadows)
        for k in [GREY, 4, 5] {
            let (c0, c1) = (grey_cast(&base, k), grey_cast(&r, k));
            assert!(
                c1 <= c0 + 0.012,
                "{name}: grey {k} {:?} vs {:?}",
                r[k],
                base[k]
            );
        }
    }
}

#[test]
fn nothing_clips_at_white() {
    let white = NEUTRALS.len() - 1;
    for o in [
        with_model(ColorModel::LabWarm),
        with_model(ColorModel::LabNeutral),
        with_look(Look::Natural),
        with_look(Look::Lab),
        with_look(Look::Print),
        with_look(Look::Clean),
    ] {
        let r = colour(o);
        assert!(r[white].iter().all(|v| *v < 0.998), "{:?}", r[white]);
        assert!(r[0].iter().all(|v| *v > 0.002), "black {:?}", r[0]);
    }
}

#[test]
fn the_default_is_untouched() {
    let d = ConvertOptions::default();
    assert_eq!(d.bw_paper, BwPaper::None);
    assert_eq!(d.bw_toner, BwToner::None);
    assert_eq!(d.bw_toner_strength, 100.0);
    assert_eq!(d.color_model, ColorModel::Basic);
    assert_eq!(d.look, Look::None);
    // a toner strength with no toner and no paper changes nothing; B&W stays grey
    let a = bw(ConvertOptions::default());
    let b = bw(ConvertOptions {
        bw_toner_strength: 37.0,
        ..Default::default()
    });
    assert_eq!(a, b);
    assert!(a.iter().all(|p| p[0] == p[1] && p[1] == p[2]));
    // B&W papers never reach colour film
    let c = colour(ConvertOptions::default());
    let c2 = colour(ConvertOptions {
        bw_paper: BwPaper::Warm,
        bw_toner: BwToner::Sepia,
        ..Default::default()
    });
    assert_eq!(c, c2);
}

#[test]
fn bw_papers_and_toners_are_distinct() {
    let base = bw(ConvertOptions::default());
    let mut all: Vec<(String, Vec<[f32; 3]>)> = vec![];
    for paper in BwPaper::ALL {
        for toner in [
            BwToner::None,
            BwToner::Sepia,
            BwToner::Selenium,
            BwToner::Split,
        ] {
            if paper == BwPaper::None && toner == BwToner::None {
                continue;
            }
            let r = bw(ConvertOptions {
                bw_paper: paper,
                bw_toner: toner,
                ..Default::default()
            });
            let d = mad(&base, &r);
            eprintln!("{paper:?} {toner:?}: {d:.2}");
            assert!(d >= 1.0, "{paper:?} {toner:?} differs by only {d:.2}");
            for (k, r2) in &all {
                let d = mad(&r, r2);
                assert!(d >= 0.6, "{paper:?} {toner:?} vs {k}: {d:.2}");
            }
            all.push((format!("{paper:?} {toner:?}"), r));
        }
    }
}

#[test]
fn bw_papers_and_toners_have_their_colours() {
    let opt = |paper, toner| ConvertOptions {
        bw_paper: paper,
        bw_toner: toner,
        ..Default::default()
    };
    // b*-like proxy (yellow +) and a*-like proxy (red/magenta +)
    let yb = |p: [f32; 3]| (p[0] + p[1]) / 2.0 - p[2];
    let rg = |p: [f32; 3]| (p[0] + p[2]) / 2.0 - p[1];
    let mid = GREY;
    let warm = bw(opt(BwPaper::Warm, BwToner::None));
    let cold = bw(opt(BwPaper::Cold, BwToner::None));
    let neutral = bw(opt(BwPaper::Neutral, BwToner::None));
    assert!(yb(warm[mid]) > 0.015, "warm: brown-black {:?}", warm[mid]);
    assert!(yb(cold[mid]) < -0.008, "cold: blue-black {:?}", cold[mid]);
    assert!(
        yb(neutral[mid]).abs() < 0.012,
        "neutral: near neutral {:?}",
        neutral[mid]
    );
    // the warm paper has the lowest maximum density, the cold the highest
    assert!(luma(warm[0]) > luma(neutral[0]) && luma(neutral[0]) >= luma(cold[0]) - 1e-3);
    let sepia = bw(opt(BwPaper::Neutral, BwToner::Sepia));
    assert!(yb(sepia[mid]) > 0.04 && sepia[mid][0] > sepia[mid][1]);
    // selenium: deeper blacks, purple-ish shadows (most on the warm paper)
    let sel = bw(opt(BwPaper::Neutral, BwToner::Selenium));
    assert!(luma(sel[0]) < luma(neutral[0]), "selenium deepens blacks");
    let wsel = bw(opt(BwPaper::Warm, BwToner::Selenium));
    assert!(
        rg(wsel[1]) > rg(warm[1]) + 0.002,
        "purple-brown shadows {:?} vs {:?}",
        wsel[1],
        warm[1]
    );
    // split: warm highlights-to-midtones, cooler/purple shadows than sepia
    let split = bw(opt(BwPaper::Neutral, BwToner::Split));
    assert!(
        yb(split[5]) > yb(neutral[5]) + 0.004,
        "warm highlights {:?}",
        split[5]
    );
    assert!(yb(split[1]) < yb(sepia[1]), "shadows not sepia");
    // strength 0 = the paper alone; 50 lies between
    let s0 = bw(ConvertOptions {
        bw_toner_strength: 0.0,
        ..opt(BwPaper::Neutral, BwToner::Sepia)
    });
    assert_eq!(s0, neutral);
    let s50 = bw(ConvertOptions {
        bw_toner_strength: 50.0,
        ..opt(BwPaper::Neutral, BwToner::Sepia)
    });
    assert!(yb(s50[mid]) > yb(neutral[mid]) && yb(s50[mid]) < yb(sepia[mid]));
}

#[test]
fn bw_options_by_name_and_validated() {
    let mut o = ConvertOptions::default();
    negative::settings::set_field(&mut o, "bw_paper", "cold").unwrap();
    negative::settings::set_field(&mut o, "bw_toner", "selenium").unwrap();
    negative::settings::set_field(&mut o, "bw_toner_strength", "25").unwrap();
    assert_eq!(
        (o.bw_paper, o.bw_toner, o.bw_toner_strength),
        (BwPaper::Cold, BwToner::Selenium, 25.0)
    );
    assert!(negative::settings::set_field(&mut o, "bw_toner_strength", "101").is_err());
    assert!(negative::settings::set_field(&mut o, "bw_paper", "fibre").is_err());
    let f = negative::settings::fields(&["color"]).unwrap();
    for k in ["bw_paper", "bw_toner", "bw_toner_strength"] {
        assert!(f.iter().any(|x| x == k), "{k} is in the color group");
    }
    let v = serde_json::to_value(&o).unwrap();
    assert_eq!(v["bw_paper"], "cold");
    assert_eq!(v["bw_toner"], "selenium");
}
