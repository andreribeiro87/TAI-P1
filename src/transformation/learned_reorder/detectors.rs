//! Heuristic detectors for data type classification.

use crate::prng::analyze_glibc_random_bytes;

use super::weights::ReorderDomain;

pub fn is_likely_random_or_encrypted(data: &[u8]) -> bool {
    if data.len() < 64 {
        return false;
    }

    if analyze_glibc_random_bytes(data).is_confident_glibc_like() {
        return true;
    }

    let mut hist = [0u32; 256];
    for &b in data {
        hist[b as usize] += 1;
    }
    let n = data.len() as f64;
    let entropy: f64 = hist
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / n;
            -p * p.log2()
        })
        .sum();

    entropy > 7.9
}

pub fn looks_like_precompressed_media_container(data: &[u8]) -> bool {
    data.starts_with(b"\x89PNG\r\n\x1a\n")
        || data.starts_with(b"\xff\xd8\xff")
        || data.starts_with(b"GIF87a")
        || data.starts_with(b"GIF89a")
        || data.starts_with(b"ID3")
        || data.starts_with(b"fLaC")
        || data.starts_with(b"OggS")
        || data.starts_with(&[0x1A, 0x45, 0xDF, 0xA3])
        || looks_like_riff_form(data, b"AVI ")
        || looks_like_riff_form(data, b"WEBP")
        || looks_like_iso_base_media(data)
}

pub fn detect_reorder_domain(data: &[u8]) -> ReorderDomain {
    if looks_like_media_container(data) {
        return ReorderDomain::Media;
    }
    ReorderDomain::TextBinary
}

fn looks_like_riff_form(data: &[u8], form_type: &[u8]) -> bool {
    data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == form_type
}

fn looks_like_form_aiff(data: &[u8]) -> bool {
    data.len() >= 12 && &data[0..4] == b"FORM" && &data[8..12] == b"AIFF"
}

fn looks_like_iso_base_media(data: &[u8]) -> bool {
    if data.len() < 12 || &data[4..8] != b"ftyp" {
        return false;
    }

    let brand = &data[8..12];
    brand == b"isom"
        || brand == b"iso2"
        || brand == b"mp41"
        || brand == b"mp42"
        || brand == b"M4A "
        || brand == b"M4V "
        || brand == b"qt  "
        || brand == b"avif"
        || brand == b"heic"
        || brand == b"heix"
        || brand == b"hevc"
        || brand == b"mif1"
        || brand == b"msf1"
}

fn looks_like_media_container(data: &[u8]) -> bool {
    looks_like_precompressed_media_container(data)
        || data.starts_with(b"BM")
        || looks_like_riff_form(data, b"WAVE")
        || looks_like_form_aiff(data)
}
