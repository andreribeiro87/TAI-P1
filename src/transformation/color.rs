//! Reversible YCoCg-R color decorrelation for RGB/RGBA-like byte streams.

use crate::transformation::{Transformation, TransformationKind};

const MIN_PIXELS: usize = 16;
const STRIDE_CANDIDATES: [usize; 4] = [3, 4, 6, 8];

pub struct ColorTransform;

impl ColorTransform {
    pub fn should_apply(data: &[u8]) -> bool {
        Self::best_stride(data).is_some()
    }

    fn bytes_per_channel(stride: usize) -> Option<usize> {
        match stride {
            3 | 4 => Some(1),
            6 | 8 => Some(2),
            _ => None,
        }
    }

    fn best_stride(data: &[u8]) -> Option<u8> {
        let mut best: Option<(usize, u64, u64)> = None;

        for stride in STRIDE_CANDIDATES {
            let pixels = data.len() / stride;
            if pixels < MIN_PIXELS {
                continue;
            }

            let sample_pixels = pixels.min(256);
            let (raw_score, transformed_score) = Self::score_stride(data, stride, sample_pixels);
            if transformed_score.saturating_mul(100) >= raw_score.saturating_mul(92) {
                continue;
            }

            match best {
                None => best = Some((stride, raw_score, transformed_score)),
                Some((_, best_raw, best_transformed)) => {
                    if transformed_score.saturating_mul(best_raw)
                        < best_transformed.saturating_mul(raw_score)
                    {
                        best = Some((stride, raw_score, transformed_score));
                    }
                }
            }
        }

        best.map(|(stride, _, _)| stride as u8)
    }

    fn score_stride(data: &[u8], stride: usize, sample_pixels: usize) -> (u64, u64) {
        match Self::bytes_per_channel(stride) {
            Some(1) => Self::score_stride_u8(data, stride, sample_pixels),
            Some(2) => Self::score_stride_u16(data, stride, sample_pixels),
            _ => (u64::MAX / 4, u64::MAX / 4),
        }
    }

    fn score_stride_u8(data: &[u8], stride: usize, sample_pixels: usize) -> (u64, u64) {
        let mut raw_score = 0u64;
        let mut transformed_score = 0u64;
        let mut previous_raw: Option<(i16, i16, i16)> = None;
        let mut previous_transformed: Option<(i16, i16, i16)> = None;

        for pixel_idx in 0..sample_pixels {
            let base = pixel_idx * stride;
            if base + 2 >= data.len() {
                break;
            }

            let r = data[base] as i16;
            let g = data[base + 1] as i16;
            let b = data[base + 2] as i16;

            let co = r - b;
            let tmp = b + (co >> 1);
            let cg = g - tmp;
            let y = tmp + (cg >> 1);

            raw_score += (r - g).unsigned_abs() as u64 + (g - b).unsigned_abs() as u64;
            transformed_score += co.unsigned_abs() as u64 + cg.unsigned_abs() as u64;

            if let Some((prev_r, prev_g, prev_b)) = previous_raw {
                raw_score += (r - prev_r).unsigned_abs() as u64;
                raw_score += (g - prev_g).unsigned_abs() as u64;
                raw_score += (b - prev_b).unsigned_abs() as u64;
            }
            if let Some((prev_y, prev_co, prev_cg)) = previous_transformed {
                transformed_score += (y - prev_y).unsigned_abs() as u64;
                transformed_score += (co - prev_co).unsigned_abs() as u64;
                transformed_score += (cg - prev_cg).unsigned_abs() as u64;
            }

            previous_raw = Some((r, g, b));
            previous_transformed = Some((y, co, cg));
        }

        (raw_score.max(1), transformed_score)
    }

    fn load_u16_le(data: &[u8], offset: usize) -> u16 {
        u16::from_le_bytes([data[offset], data[offset + 1]])
    }

    fn store_u16_le(output: &mut [u8], offset: usize, value: u16) {
        let bytes = value.to_le_bytes();
        output[offset] = bytes[0];
        output[offset + 1] = bytes[1];
    }

    fn score_stride_u16(data: &[u8], stride: usize, sample_pixels: usize) -> (u64, u64) {
        let mut raw_score = 0u64;
        let mut transformed_score = 0u64;
        let mut previous_raw: Option<(i32, i32, i32)> = None;
        let mut previous_transformed: Option<(i32, i32, i32)> = None;

        for pixel_idx in 0..sample_pixels {
            let base = pixel_idx * stride;
            if base + 5 >= data.len() {
                break;
            }

            let r = Self::load_u16_le(data, base) as i32;
            let g = Self::load_u16_le(data, base + 2) as i32;
            let b = Self::load_u16_le(data, base + 4) as i32;

            let (y, co, cg) = Self::forward_rgb16(r as u16, g as u16, b as u16);
            let y = y as i32;
            let co = co as i16 as i32;
            let cg = cg as i16 as i32;

            raw_score += (r - g).unsigned_abs() as u64 + (g - b).unsigned_abs() as u64;
            transformed_score += co.unsigned_abs() as u64 + cg.unsigned_abs() as u64;

            if let Some((prev_r, prev_g, prev_b)) = previous_raw {
                raw_score += (r - prev_r).unsigned_abs() as u64;
                raw_score += (g - prev_g).unsigned_abs() as u64;
                raw_score += (b - prev_b).unsigned_abs() as u64;
            }
            if let Some((prev_y, prev_co, prev_cg)) = previous_transformed {
                transformed_score += (y - prev_y).unsigned_abs() as u64;
                transformed_score += (co - prev_co).unsigned_abs() as u64;
                transformed_score += (cg - prev_cg).unsigned_abs() as u64;
            }

            previous_raw = Some((r, g, b));
            previous_transformed = Some((y, co, cg));
        }

        (raw_score.max(1), transformed_score)
    }

    fn forward_rgb(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
        let co = (r as i16 - b as i16) as i8;
        let tmp = (b as i16).wrapping_add((co as i16) >> 1);
        let cg = (g as i16).wrapping_sub(tmp) as i8;
        let y = tmp.wrapping_add((cg as i16) >> 1);
        (y as u8, co as u8, cg as u8)
    }

    fn inverse_rgb(y: u8, co: u8, cg: u8) -> (u8, u8, u8) {
        let co = co as i8 as i16;
        let cg = cg as i8 as i16;
        let tmp = (y as i16).wrapping_sub(cg >> 1);
        let g = cg.wrapping_add(tmp);
        let b = tmp.wrapping_sub(co >> 1);
        let r = b.wrapping_add(co);
        (r as u8, g as u8, b as u8)
    }

    fn forward_rgb16(r: u16, g: u16, b: u16) -> (u16, u16, u16) {
        let co = (r as i32 - b as i32) as i16;
        let tmp = ((b as i32) + ((co as i32) >> 1)) as i16;
        let cg = (g as i32 - tmp as i32) as i16;
        let y = ((tmp as i32) + ((cg as i32) >> 1)) as u16;
        (y, co as u16, cg as u16)
    }

    fn inverse_rgb16(y: u16, co: u16, cg: u16) -> (u16, u16, u16) {
        let co = co as i16 as i32;
        let cg = cg as i16 as i32;
        let tmp = (y as i32 - (cg >> 1)) as i16 as i32;
        let g = (cg + tmp) as u16;
        let b = (tmp - (co >> 1)) as u16;
        let r = (b as i32 + co) as u16;
        (r, g, b)
    }

    fn transform_stride(data: &[u8], stride: usize) -> Vec<u8> {
        match Self::bytes_per_channel(stride) {
            Some(1) => Self::transform_stride_u8(data, stride),
            Some(2) => Self::transform_stride_u16(data, stride),
            _ => data.to_vec(),
        }
    }

    fn transform_stride_u8(data: &[u8], stride: usize) -> Vec<u8> {
        let mut output = data.to_vec();
        let complete_len = (data.len() / stride) * stride;

        let mut index = 0usize;
        while index + 2 < complete_len {
            let (y, co, cg) = Self::forward_rgb(data[index], data[index + 1], data[index + 2]);
            output[index] = y;
            output[index + 1] = co;
            output[index + 2] = cg;
            index += stride;
        }

        output
    }

    fn transform_stride_u16(data: &[u8], stride: usize) -> Vec<u8> {
        let mut output = data.to_vec();
        let complete_len = (data.len() / stride) * stride;

        let mut index = 0usize;
        while index + 5 < complete_len {
            let r = Self::load_u16_le(data, index);
            let g = Self::load_u16_le(data, index + 2);
            let b = Self::load_u16_le(data, index + 4);
            let (y, co, cg) = Self::forward_rgb16(r, g, b);
            Self::store_u16_le(&mut output, index, y);
            Self::store_u16_le(&mut output, index + 2, co);
            Self::store_u16_le(&mut output, index + 4, cg);
            index += stride;
        }

        output
    }

    fn inverse_stride(data: &[u8], stride: usize) -> Vec<u8> {
        match Self::bytes_per_channel(stride) {
            Some(1) => Self::inverse_stride_u8(data, stride),
            Some(2) => Self::inverse_stride_u16(data, stride),
            _ => data.to_vec(),
        }
    }

    fn inverse_stride_u8(data: &[u8], stride: usize) -> Vec<u8> {
        let mut output = data.to_vec();
        let complete_len = (data.len() / stride) * stride;

        let mut index = 0usize;
        while index + 2 < complete_len {
            let (r, g, b) = Self::inverse_rgb(data[index], data[index + 1], data[index + 2]);
            output[index] = r;
            output[index + 1] = g;
            output[index + 2] = b;
            index += stride;
        }

        output
    }

    fn inverse_stride_u16(data: &[u8], stride: usize) -> Vec<u8> {
        let mut output = data.to_vec();
        let complete_len = (data.len() / stride) * stride;

        let mut index = 0usize;
        while index + 5 < complete_len {
            let y = Self::load_u16_le(data, index);
            let co = Self::load_u16_le(data, index + 2);
            let cg = Self::load_u16_le(data, index + 4);
            let (r, g, b) = Self::inverse_rgb16(y, co, cg);
            Self::store_u16_le(&mut output, index, r);
            Self::store_u16_le(&mut output, index + 2, g);
            Self::store_u16_le(&mut output, index + 4, b);
            index += stride;
        }

        output
    }
}

impl Transformation for ColorTransform {
    fn kind(&self) -> TransformationKind {
        TransformationKind::ColorYCoCg
    }

    fn transform(&self, data: &[u8]) -> (Option<Vec<u8>>, Vec<u8>) {
        match Self::best_stride(data) {
            Some(stride) => (
                Some(Self::transform_stride(data, stride as usize)),
                vec![stride],
            ),
            None => (None, Vec::new()),
        }
    }

    fn inverse(&self, data: Vec<u8>, extra: &[u8]) -> Vec<u8> {
        let Some(&stride) = extra.first() else {
            return data;
        };
        Self::inverse_stride(&data, stride as usize)
    }

    fn extra_data_size(&self) -> usize {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_rgb_and_rgba() {
        let rgb: Vec<u8> = (0u8..120)
            .flat_map(|x| [x, x.wrapping_mul(3), 255u8.wrapping_sub(x)])
            .collect();
        let rgba: Vec<u8> = (0u8..120)
            .flat_map(|x| [x, x.wrapping_mul(3), 255u8.wrapping_sub(x), 255])
            .collect();

        for (data, stride) in [(&rgb, 3usize), (&rgba, 4usize)] {
            let transformed = ColorTransform::transform_stride(data, stride);
            let recovered = ColorTransform::inverse_stride(&transformed, stride);
            assert_eq!(recovered, *data);
        }
    }

    #[test]
    fn roundtrip_rgb16_and_rgba16() {
        let mut rgb16 = Vec::new();
        let mut rgba16 = Vec::new();

        for value in 0u16..120 {
            let r = value.to_le_bytes();
            let g = value.wrapping_mul(3).to_le_bytes();
            let b = (u16::MAX - value).to_le_bytes();
            rgb16.extend_from_slice(&r);
            rgb16.extend_from_slice(&g);
            rgb16.extend_from_slice(&b);

            rgba16.extend_from_slice(&r);
            rgba16.extend_from_slice(&g);
            rgba16.extend_from_slice(&b);
            rgba16.extend_from_slice(&u16::MAX.to_le_bytes());
        }

        for (data, stride) in [(&rgb16, 6usize), (&rgba16, 8usize)] {
            let transformed = ColorTransform::transform_stride(data, stride);
            let recovered = ColorTransform::inverse_stride(&transformed, stride);
            assert_eq!(recovered, *data);
        }
    }
}
