//! Film metadata: our own XMP namespace for the film-side facts (equipment, shooting, digitization,
//! development) plus the conversion settings, kept apart from the camera EXIF of the scan; keywords,
//! the 35 mm-equivalent focal length, and auto-captions ("Kodak Portra 400 @ 800, +1 dev").

use crate::invert::ConvertOptions;
use serde::{Deserialize, Serialize};

/// XMP namespace URI and prefix.
pub const NS: &str = "http://ns.negcraft.org/film/1.0/";
pub const PREFIX: &str = "negfilm";

/// Film metadata. Every field is optional; empty fields are not written.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FilmMetadata {
    // conversion (filled automatically)
    /// "Converted" / "Positive Copy".
    pub image_status: Option<String>,
    pub engine_version: Option<String>,
    pub source: Option<String>,
    pub color_model: Option<String>,
    pub pre_saturation: Option<f64>,
    pub tone_profile: Option<String>,
    pub white_balance: Option<String>,
    pub look: Option<String>,
    /// Which analysis rendered the frame: "this image only", "roll: <name> (<mode>)",
    /// "match: <master file>".
    pub analysis: Option<String>,
    // equipment
    pub camera_make: Option<String>,
    pub camera_model: Option<String>,
    pub lens_make: Option<String>,
    pub lens_model: Option<String>,
    pub film_stock: Option<String>,
    pub film_iso: Option<u32>,
    /// "35mm", "Half frame", "645", "6x6", "6x7", "6x9", "4x5", ...
    pub film_format: Option<String>,
    pub gear_notes: Option<String>,
    // shooting
    /// ISO the film was shot at (blank = box speed).
    pub shot_iso: Option<u32>,
    pub aperture: Option<f64>,
    pub shutter_speed: Option<String>,
    pub focal_length: Option<f64>,
    /// YYYY/MM/DD.
    pub date: Option<String>,
    pub shooting_notes: Option<String>,
    // digitization
    pub scan_method: Option<String>,
    pub scan_equipment: Option<String>,
    pub light_source: Option<String>,
    pub film_holder: Option<String>,
    pub digitization_notes: Option<String>,
    // development
    /// Stops: +1 = pushed one stop.
    pub push_pull: Option<i32>,
    pub developed_at: Option<String>,
    pub developer: Option<String>,
    pub dilution: Option<String>,
    pub dev_time_temp: Option<String>,
    pub dev_method: Option<String>,
    pub dev_notes: Option<String>,
}

/// Field name in the namespace (camelCase) for each struct field, in a stable order.
const FIELDS: &[&str] = &[
    "image_status",
    "engine_version",
    "source",
    "color_model",
    "pre_saturation",
    "tone_profile",
    "white_balance",
    "look",
    "analysis",
    "camera_make",
    "camera_model",
    "lens_make",
    "lens_model",
    "film_stock",
    "film_iso",
    "film_format",
    "gear_notes",
    "shot_iso",
    "aperture",
    "shutter_speed",
    "focal_length",
    "date",
    "shooting_notes",
    "scan_method",
    "scan_equipment",
    "light_source",
    "film_holder",
    "digitization_notes",
    "push_pull",
    "developed_at",
    "developer",
    "dilution",
    "dev_time_temp",
    "dev_method",
    "dev_notes",
];

fn camel(s: &str) -> String {
    let mut out = String::new();
    let mut up = false;
    for ch in s.chars() {
        if ch == '_' {
            up = true;
        } else if up {
            out.extend(ch.to_uppercase());
            up = false;
        } else {
            out.push(ch);
        }
    }
    out
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn unesc(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

impl FilmMetadata {
    /// Fill the conversion fields from options.
    pub fn with_conversion(mut self, o: &ConvertOptions, source: &str) -> FilmMetadata {
        let name = |v: serde_json::Value| v.as_str().map(str::to_string);
        self.image_status = Some("Converted".into());
        self.engine_version = Some(format!("negcraft {}", env!("CARGO_PKG_VERSION")));
        self.source = Some(source.into());
        self.color_model = serde_json::to_value(o.color_model).ok().and_then(name);
        self.pre_saturation = Some(o.pre_saturation);
        self.tone_profile = Some(o.tone_profile.name().into());
        self.white_balance = Some(o.wb.name().into());
        self.look = serde_json::to_value(o.look).ok().and_then(name);
        self
    }

    fn values(&self) -> Vec<(&'static str, String)> {
        let v = serde_json::to_value(self).unwrap_or_default();
        FIELDS
            .iter()
            .filter_map(|f| {
                let x = v.get(*f)?;
                let s = match x {
                    serde_json::Value::Null => return None,
                    serde_json::Value::String(s) if s.trim().is_empty() => return None,
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                Some((*f, s))
            })
            .collect()
    }

    /// An XMP packet: our namespace, plus `dc:description` (caption), `dc:subject` (keywords) and
    /// `exif:FocalLengthIn35mmFilm` when known.
    pub fn to_xmp(&self, caption: Option<&str>, keywords: &[String]) -> String {
        let mut attrs = String::new();
        for (k, v) in self.values() {
            attrs.push_str(&format!("\n    {PREFIX}:{}=\"{}\"", camel(k), esc(&v)));
        }
        if let Some(f) = self.focal_35mm() {
            attrs.push_str(&format!(
                "\n    exif:FocalLengthIn35mmFilm=\"{}\"",
                f.round() as i64
            ));
        }
        let mut body = String::new();
        if let Some(c) = caption.filter(|c| !c.is_empty()) {
            body.push_str(&format!(
                "\n   <dc:description><rdf:Alt><rdf:li xml:lang=\"x-default\">{}</rdf:li></rdf:Alt></dc:description>",
                esc(c)
            ));
        }
        if !keywords.is_empty() {
            body.push_str("\n   <dc:subject><rdf:Bag>");
            for k in keywords {
                body.push_str(&format!("<rdf:li>{}</rdf:li>", esc(k)));
            }
            body.push_str("</rdf:Bag></dc:subject>");
        }
        format!(
            "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n  <rdf:Description rdf:about=\"\"\n    xmlns:{PREFIX}=\"{NS}\"\n    xmlns:dc=\"http://purl.org/dc/elements/1.1/\"\n    xmlns:exif=\"http://ns.adobe.com/exif/1.0/\"{attrs}>{body}\n  </rdf:Description>\n </rdf:RDF>\n</x:xmpmeta>\n"
        )
    }

    /// Read our namespace's attributes back from an XMP packet (other content is ignored).
    pub fn from_xmp(xmp: &str) -> FilmMetadata {
        let mut m = serde_json::Map::new();
        for f in FIELDS {
            let key = format!("{PREFIX}:{}=\"", camel(f));
            if let Some(i) = xmp.find(&key) {
                let rest = &xmp[i + key.len()..];
                if let Some(j) = rest.find('"') {
                    let raw = unesc(&rest[..j]);
                    let v = serde_json::from_str::<serde_json::Value>(&raw)
                        .ok()
                        .filter(|v| v.is_number())
                        .unwrap_or(serde_json::Value::String(raw));
                    m.insert(f.to_string(), v);
                }
            }
        }
        serde_json::from_value(serde_json::Value::Object(m)).unwrap_or_default()
    }

    /// 35 mm-equivalent focal length from the focal length and the film format (diagonal ratio).
    pub fn focal_35mm(&self) -> Option<f64> {
        let f = self.focal_length?;
        let d = format_diagonal_mm(self.film_format.as_deref().unwrap_or("35mm"))?;
        Some(f * 43.27 / d)
    }

    /// Keywords: film stock, format, camera, lens, developer, plus "film".
    pub fn keywords(&self) -> Vec<String> {
        let mut k: Vec<String> = [
            self.film_stock.clone(),
            self.film_format.clone(),
            self.camera_model.clone(),
            self.lens_model.clone(),
            self.developer.clone(),
        ]
        .into_iter()
        .flatten()
        .filter(|s| !s.trim().is_empty())
        .collect();
        k.push("film".into());
        k.dedup();
        k
    }

    /// Auto-caption from the chosen groups.
    pub fn caption(&self, c: &CaptionOptions) -> String {
        let mut parts: Vec<String> = vec![];
        if c.equipment {
            if let Some(stock) = &self.film_stock {
                let mut s = stock.clone();
                if let (Some(shot), box_iso) = (self.shot_iso, self.film_iso)
                    && Some(shot) != box_iso
                {
                    s.push_str(&format!(" @ {shot}"));
                }
                if let Some(p) = self.push_pull.filter(|p| *p != 0) {
                    s.push_str(&format!(", {}{p} dev", if p > 0 { "+" } else { "" }));
                }
                parts.push(s);
            }
            let cam = [self.camera_make.as_deref(), self.camera_model.as_deref()]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>()
                .join(" ");
            if !cam.is_empty() {
                parts.push(cam);
            }
            if let Some(l) = &self.lens_model {
                parts.push(l.clone());
            }
            if let Some(f) = &self.film_format {
                parts.push(f.clone());
            }
        }
        if c.shooting {
            let mut s = vec![];
            if let Some(f) = self.focal_length {
                s.push(format!("{}mm", trim_num(f)));
            }
            if let Some(a) = self.aperture {
                s.push(format!("f/{}", trim_num(a)));
            }
            if let Some(t) = &self.shutter_speed {
                s.push(format!("{t}s"));
            }
            if !s.is_empty() {
                parts.push(s.join(" "));
            }
        }
        if c.development {
            let mut dev = vec![];
            if let Some(d) = &self.developer {
                dev.push(match &self.dilution {
                    Some(x) => format!("{d} {x}"),
                    None => d.clone(),
                });
            }
            if let Some(a) = &self.developed_at {
                dev.push(format!("dev. {a}"));
            }
            if !dev.is_empty() {
                parts.push(dev.join(", "));
            }
        }
        if c.digitization {
            let d = [
                self.scan_method.as_deref(),
                self.scan_equipment.as_deref(),
                self.light_source.as_deref(),
            ]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join(" / ");
            if !d.is_empty() {
                parts.push(format!("scanned: {d}"));
            }
        }
        if c.settings
            && let Some(m) = &self.color_model
        {
            parts.push(format!(
                "negcraft {m}, {}",
                self.tone_profile.as_deref().unwrap_or("")
            ));
        }
        let text = parts.join(&c.separator);
        match &c.append_to {
            Some(prev) if !prev.is_empty() && !text.is_empty() => {
                format!("{prev}{}{text}", c.separator)
            }
            Some(prev) if text.is_empty() => prev.clone(),
            _ => text,
        }
    }
}

/// Which groups go into a caption.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CaptionOptions {
    pub equipment: bool,
    pub shooting: bool,
    pub digitization: bool,
    pub development: bool,
    /// The conversion settings (colour model, tone profile).
    pub settings: bool,
    pub separator: String,
    /// Append to an existing caption.
    pub append_to: Option<String>,
}

impl Default for CaptionOptions {
    fn default() -> Self {
        CaptionOptions {
            equipment: true,
            shooting: false,
            digitization: false,
            development: true,
            settings: false,
            separator: " | ".into(),
            append_to: None,
        }
    }
}

fn trim_num(v: f64) -> String {
    let s = format!("{v:.1}");
    s.trim_end_matches(".0").to_string()
}

/// Image-area diagonal of common film formats, mm.
pub fn format_diagonal_mm(f: &str) -> Option<f64> {
    let k = f
        .to_lowercase()
        .replace([' ', '-', '×'], "")
        .replace("mm", "");
    let (w, h) = match k.as_str() {
        "35" | "135" | "36x24" => (36.0, 24.0),
        "halfframe" | "half" | "18x24" => (18.0, 24.0),
        "aps" | "apsc" | "advantix" => (30.2, 16.7),
        "645" | "6x4.5" => (56.0, 41.5),
        "6x6" | "66" => (56.0, 56.0),
        "6x7" | "67" => (70.0, 56.0),
        "6x8" => (77.0, 56.0),
        "6x9" | "69" => (84.0, 56.0),
        "6x12" => (112.0, 56.0),
        "6x17" => (168.0, 56.0),
        "4x5" | "45" => (120.0, 95.0),
        "5x7" => (170.0, 120.0),
        "8x10" => (245.0, 195.0),
        "110" => (17.0, 13.0),
        "126" => (28.0, 28.0),
        "127" => (40.0, 40.0),
        _ => return None,
    };
    Some(f64::sqrt(w * w + h * h))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> FilmMetadata {
        FilmMetadata {
            camera_make: Some("Olympus".into()),
            camera_model: Some("OM-1".into()),
            lens_model: Some("Zuiko 50mm f/1.8".into()),
            film_stock: Some("Kodak Portra 400".into()),
            film_iso: Some(400),
            shot_iso: Some(800),
            push_pull: Some(1),
            film_format: Some("35mm".into()),
            focal_length: Some(50.0),
            developer: Some("C-41 & co <lab>".into()),
            ..Default::default()
        }
    }

    #[test]
    fn caption_rules() {
        let m = sample();
        let c = m.caption(&CaptionOptions {
            development: false,
            separator: ", ".into(),
            ..Default::default()
        });
        assert_eq!(
            c,
            "Kodak Portra 400 @ 800, +1 dev, Olympus OM-1, Zuiko 50mm f/1.8, 35mm"
        );
        let box_speed = FilmMetadata {
            shot_iso: Some(400),
            push_pull: None,
            ..sample()
        };
        assert!(
            box_speed
                .caption(&CaptionOptions::default())
                .starts_with("Kodak Portra 400 | ")
        );
        let appended = m.caption(&CaptionOptions {
            append_to: Some("Lisbon".into()),
            ..Default::default()
        });
        assert!(appended.starts_with("Lisbon | Kodak"));
    }

    #[test]
    fn xmp_round_trip_and_escaping() {
        let m = sample().with_conversion(&ConvertOptions::default(), "camera-raw");
        let x = m.to_xmp(Some("cap <1>"), &m.keywords());
        assert!(x.contains("negfilm:filmStock=\"Kodak Portra 400\""));
        assert!(x.contains("exif:FocalLengthIn35mmFilm=\"50\""));
        assert!(x.contains("&lt;lab&gt;"));
        let back = FilmMetadata::from_xmp(&x);
        assert_eq!(back, m);
    }

    #[test]
    fn focal_equivalents() {
        let m = FilmMetadata {
            focal_length: Some(80.0),
            film_format: Some("6x6".into()),
            ..Default::default()
        };
        let f = m.focal_35mm().unwrap();
        assert!((f - 43.7).abs() < 0.5, "{f}");
    }
}
