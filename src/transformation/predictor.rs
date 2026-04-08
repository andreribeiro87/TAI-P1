//! PNG-style row predictors for image-like byte streams.

use crate::transformation::{Transformation, TransformationKind};

const BPP_CANDIDATES: [usize; 6] = [1, 2, 3, 4, 6, 8];
const WIDTH_CANDIDATES: [usize; 35] = [
    8, 12, 16, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512, 640, 768, 1024, 1152,
    1280, 1366, 1440, 1536, 1600, 1920, 2048, 2560, 3072, 3840, 4096, 5120, 7680, 8192,
];
const MIN_ROWS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PredictorKind {
    Sub = 0,
    Average = 1,
    Paeth = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PredictorConfig {
    predictor: PredictorKind,
    bytes_per_pixel: u8,
    width_pixels: u16,
}

pub struct RowPredictorTransformation;

impl RowPredictorTransformation {
    pub fn should_apply(data: &[u8]) -> bool {
        Self::best_config(data).is_some()
    }

    fn best_config(data: &[u8]) -> Option<PredictorConfig> {
        let baseline = Self::raw_score(data).max(1);
        let mut best: Option<(PredictorConfig, u64)> = None;

        for &bytes_per_pixel in &BPP_CANDIDATES {
            for &width_pixels in &WIDTH_CANDIDATES {
                let row_bytes = width_pixels.saturating_mul(bytes_per_pixel);
                if row_bytes == 0 || data.len() < row_bytes.saturating_mul(MIN_ROWS) {
                    continue;
                }
                if width_pixels > u16::MAX as usize {
                    continue;
                }

                for predictor in [
                    PredictorKind::Sub,
                    PredictorKind::Average,
                    PredictorKind::Paeth,
                ] {
                    let score = Self::score_config(data, row_bytes, bytes_per_pixel, predictor);
                    if score.saturating_mul(100) >= baseline.saturating_mul(90) {
                        continue;
                    }

                    match best {
                        None => {
                            best = Some((
                                PredictorConfig {
                                    predictor,
                                    bytes_per_pixel: bytes_per_pixel as u8,
                                    width_pixels: width_pixels as u16,
                                },
                                score,
                            ));
                        }
                        Some((_, best_score)) if score < best_score => {
                            best = Some((
                                PredictorConfig {
                                    predictor,
                                    bytes_per_pixel: bytes_per_pixel as u8,
                                    width_pixels: width_pixels as u16,
                                },
                                score,
                            ));
                        }
                        _ => {}
                    }
                }
            }
        }

        best.map(|(config, _)| config)
    }

    fn raw_score(data: &[u8]) -> u64 {
        let sample_len = data.len().min(4096);
        data[..sample_len]
            .iter()
            .map(|&byte| (byte as i8 as i16).unsigned_abs() as u64)
            .sum()
    }

    fn paeth(left: u8, up: u8, up_left: u8) -> u8 {
        let left = left as i32;
        let up = up as i32;
        let up_left = up_left as i32;
        let base = left + up - up_left;
        let left_cost = (base - left).abs();
        let up_cost = (base - up).abs();
        let up_left_cost = (base - up_left).abs();

        if left_cost <= up_cost && left_cost <= up_left_cost {
            left as u8
        } else if up_cost <= up_left_cost {
            up as u8
        } else {
            up_left as u8
        }
    }

    fn predictor_value(
        data: &[u8],
        row_start: usize,
        column: usize,
        row_bytes: usize,
        bytes_per_pixel: usize,
        predictor: PredictorKind,
    ) -> u8 {
        let left = if column >= bytes_per_pixel {
            data[row_start + column - bytes_per_pixel]
        } else {
            0
        };
        let up = if row_start >= row_bytes {
            data[row_start - row_bytes + column]
        } else {
            0
        };
        let up_left = if row_start >= row_bytes && column >= bytes_per_pixel {
            data[row_start - row_bytes + column - bytes_per_pixel]
        } else {
            0
        };

        match predictor {
            PredictorKind::Sub => left,
            PredictorKind::Average => ((left as u16 + up as u16) / 2) as u8,
            PredictorKind::Paeth => Self::paeth(left, up, up_left),
        }
    }

    fn score_config(
        data: &[u8],
        row_bytes: usize,
        bytes_per_pixel: usize,
        predictor: PredictorKind,
    ) -> u64 {
        let sample_len = data.len().min(row_bytes.saturating_mul(8));
        if sample_len < row_bytes.saturating_mul(MIN_ROWS) {
            return u64::MAX / 4;
        }

        let mut score = 0u64;
        let mut row_start = 0usize;
        while row_start < sample_len {
            let row_end = (row_start + row_bytes).min(sample_len);
            for column in 0..(row_end - row_start) {
                let predicted = Self::predictor_value(
                    data,
                    row_start,
                    column,
                    row_bytes,
                    bytes_per_pixel,
                    predictor,
                );
                let residual = data[row_start + column].wrapping_sub(predicted);
                score += (residual as i8 as i16).unsigned_abs() as u64;
            }
            row_start += row_bytes;
        }

        score.max(1)
    }

    fn transform_with_config(data: &[u8], config: PredictorConfig) -> Vec<u8> {
        let mut output = vec![0u8; data.len()];
        let row_bytes = config.width_pixels as usize * config.bytes_per_pixel as usize;
        let bytes_per_pixel = config.bytes_per_pixel as usize;

        let mut row_start = 0usize;
        while row_start < data.len() {
            let row_end = (row_start + row_bytes).min(data.len());
            for column in 0..(row_end - row_start) {
                let predicted = Self::predictor_value(
                    data,
                    row_start,
                    column,
                    row_bytes,
                    bytes_per_pixel,
                    config.predictor,
                );
                output[row_start + column] = data[row_start + column].wrapping_sub(predicted);
            }
            row_start += row_bytes;
        }

        output
    }

    fn inverse_with_config(data: &[u8], config: PredictorConfig) -> Vec<u8> {
        let mut output = vec![0u8; data.len()];
        let row_bytes = config.width_pixels as usize * config.bytes_per_pixel as usize;
        let bytes_per_pixel = config.bytes_per_pixel as usize;

        let mut row_start = 0usize;
        while row_start < data.len() {
            let row_end = (row_start + row_bytes).min(data.len());
            for column in 0..(row_end - row_start) {
                let left = if column >= bytes_per_pixel {
                    output[row_start + column - bytes_per_pixel]
                } else {
                    0
                };
                let up = if row_start >= row_bytes {
                    output[row_start - row_bytes + column]
                } else {
                    0
                };
                let up_left = if row_start >= row_bytes && column >= bytes_per_pixel {
                    output[row_start - row_bytes + column - bytes_per_pixel]
                } else {
                    0
                };
                let predicted = match config.predictor {
                    PredictorKind::Sub => left,
                    PredictorKind::Average => ((left as u16 + up as u16) / 2) as u8,
                    PredictorKind::Paeth => Self::paeth(left, up, up_left),
                };
                output[row_start + column] = data[row_start + column].wrapping_add(predicted);
            }
            row_start += row_bytes;
        }

        output
    }

    fn encode_metadata(config: PredictorConfig) -> Vec<u8> {
        let width = config.width_pixels.to_le_bytes();
        vec![
            config.predictor as u8,
            config.bytes_per_pixel,
            width[0],
            width[1],
        ]
    }

    fn decode_metadata(extra: &[u8]) -> Option<PredictorConfig> {
        if extra.len() < 4 {
            return None;
        }
        let predictor = match extra[0] {
            0 => PredictorKind::Sub,
            1 => PredictorKind::Average,
            2 => PredictorKind::Paeth,
            _ => return None,
        };
        Some(PredictorConfig {
            predictor,
            bytes_per_pixel: extra[1],
            width_pixels: u16::from_le_bytes([extra[2], extra[3]]),
        })
    }
}

impl Transformation for RowPredictorTransformation {
    fn kind(&self) -> TransformationKind {
        TransformationKind::RowPredictor
    }

    fn transform(&self, data: &[u8]) -> (Option<Vec<u8>>, Vec<u8>) {
        match Self::best_config(data) {
            Some(config) => (
                Some(Self::transform_with_config(data, config)),
                Self::encode_metadata(config),
            ),
            None => (None, Vec::new()),
        }
    }

    fn inverse(&self, data: Vec<u8>, extra: &[u8]) -> Vec<u8> {
        let Some(config) = Self::decode_metadata(extra) else {
            return data;
        };
        Self::inverse_with_config(&data, config)
    }

    fn extra_data_size(&self) -> usize {
        4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_predictor() {
        let width = 32usize;
        let height = 16usize;
        let mut data = Vec::with_capacity(width * height * 3);
        for y in 0..height as u8 {
            for x in 0..width as u8 {
                data.extend_from_slice(&[x, x.wrapping_add(y), y.wrapping_mul(4)]);
            }
        }

        let config = PredictorConfig {
            predictor: PredictorKind::Paeth,
            bytes_per_pixel: 3,
            width_pixels: width as u16,
        };
        let transformed = RowPredictorTransformation::transform_with_config(&data, config);
        let recovered = RowPredictorTransformation::inverse_with_config(&transformed, config);
        assert_eq!(recovered, data);
    }

    #[test]
    fn roundtrip_predictor_rgb16() {
        let width = 8usize;
        let height = 8usize;
        let mut data = Vec::with_capacity(width * height * 6);
        for y in 0..height as u16 {
            for x in 0..width as u16 {
                data.extend_from_slice(&(x.wrapping_mul(257)).to_le_bytes());
                data.extend_from_slice(&(x.wrapping_add(y).wrapping_mul(129)).to_le_bytes());
                data.extend_from_slice(&(y.wrapping_mul(513)).to_le_bytes());
            }
        }

        let config = PredictorConfig {
            predictor: PredictorKind::Paeth,
            bytes_per_pixel: 6,
            width_pixels: width as u16,
        };
        let transformed = RowPredictorTransformation::transform_with_config(&data, config);
        let recovered = RowPredictorTransformation::inverse_with_config(&transformed, config);
        assert_eq!(recovered, data);

        let predictor = RowPredictorTransformation {};
        let (transformed, meta) = predictor.transform(&data);
        let transformed = transformed.expect("predictor should activate for 16-bit RGB rows");
        let recovered = predictor.inverse(transformed, &meta);
        assert_eq!(recovered, data);
    }
}
