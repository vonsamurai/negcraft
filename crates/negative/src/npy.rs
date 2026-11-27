//! Minimal `.npy` reader/writer (little-endian `f4`, `u2`, `u1`, C order), for golden data and debugging.

use crate::{Error, Result};
use std::io::Write;
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub enum NpyData {
    F32(Vec<f32>),
    U16(Vec<u16>),
    U8(Vec<u8>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Npy {
    pub shape: Vec<usize>,
    pub data: NpyData,
}

fn bad(m: &str) -> Error {
    Error::Invalid(format!("npy: {m}"))
}

pub fn read(path: &Path) -> Result<Npy> {
    parse(&std::fs::read(path)?)
}

pub fn parse(b: &[u8]) -> Result<Npy> {
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(bad("not an npy file"));
    }
    let (hlen, start) = match b[6] {
        1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10),
        2 | 3 => {
            let s = b.get(8..12).ok_or_else(|| bad("short header"))?;
            (u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize, 12)
        }
        _ => return Err(bad("unknown version")),
    };
    let header = std::str::from_utf8(
        b.get(start..start + hlen)
            .ok_or_else(|| bad("short header"))?,
    )
    .map_err(|_| bad("header utf8"))?;
    if header.contains("'fortran_order': True") {
        return Err(bad("fortran order"));
    }
    let descr = header
        .split("'descr':")
        .nth(1)
        .and_then(|s| s.split('\'').nth(1))
        .ok_or_else(|| bad("descr"))?;
    let shape_s = header
        .split("'shape':")
        .nth(1)
        .and_then(|s| s.split('(').nth(1))
        .and_then(|s| s.split(')').next())
        .ok_or_else(|| bad("shape"))?;
    let shape: Vec<usize> = shape_s
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(|_| bad("shape value")))
        .collect::<Result<_>>()?;
    let n: usize = shape.iter().product();
    let body = &b[start + hlen..];
    let data = match descr {
        "<f4" => NpyData::F32(
            body.as_chunks::<4>()
                .0
                .iter()
                .take(n)
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
        ),
        "<u2" => NpyData::U16(
            body.as_chunks::<2>()
                .0
                .iter()
                .take(n)
                .map(|c| u16::from_le_bytes(*c))
                .collect(),
        ),
        "|u1" | "<u1" => NpyData::U8(body.iter().copied().take(n).collect()),
        d => return Err(bad(&format!("dtype {d}"))),
    };
    let len = match &data {
        NpyData::F32(v) => v.len(),
        NpyData::U16(v) => v.len(),
        NpyData::U8(v) => v.len(),
    };
    if len != n {
        return Err(bad("truncated data"));
    }
    Ok(Npy { shape, data })
}

/// Write little-endian `f4` / `u2` data with `shape`.
pub fn write(path: &Path, shape: &[usize], data: &NpyData) -> Result<()> {
    let (descr, bytes): (&str, Vec<u8>) = match data {
        NpyData::F32(v) => ("<f4", v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        NpyData::U16(v) => ("<u2", v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        NpyData::U8(v) => ("|u1", v.clone()),
    };
    let shape_s = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        format!(
            "({})",
            shape
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let mut header =
        format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_s}, }}");
    let total = 10 + header.len() + 1;
    header.push_str(&" ".repeat((64 - total % 64) % 64));
    header.push('\n');
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(header.len() as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    f.write_all(&bytes)?;
    Ok(())
}
