//! Run-Length Encoding (RLE) transformation.
//!
//! RLE collapses runs of repeated bytes (especially zeros after MTF) into compact
//! (value, count) pairs. This is particularly effective after BWT+MTF where
//! runs of zeros dominate.
//!
//! # Encoding Format
//!
//! Uses escape byte `255` with the following rules:
//!
//! | Pattern | Meaning |
//! |---------|---------|
//! | `255, 0` | Single literal `255` byte |
//! | `255, n (1-254)` | Run of `(n + 3)` zeros (4-257 zeros in 2 bytes) |
//! | `255, 255, v, len` | Run of `v` repeated `(len + 4)` times |
//! | other byte | Literal byte |
//!
//! # Efficiency
//!
//! - Zero runs (most common after MTF): 2 bytes for 4-257 zeros
//! - Other runs: 4 bytes for any run of 4+ bytes
//! - Single 255: 2 bytes (escape)
//!
//! # Selective Application
//!
//! RLE should only be applied when the output entropy is dominated by zero-runs
//! (checked by a histogram scan).

use crate::transformation::{Transformation, TransformationKind};

const ESCAPE: u8 = 255;

pub struct RleTransformation;

impl RleTransformation {
    pub fn rle_encode(data: &[u8]) -> Vec<u8> {
        if data.is_empty() {
            return Vec::new();
        }

        let mut output = Vec::with_capacity(data.len());
        let mut i = 0;

        while i < data.len() {
            let byte = data[i];

            let mut run_length = 1;
            while i + run_length < data.len() && data[i + run_length] == byte && run_length < 259 {
                run_length += 1;
            }

            if run_length >= 4 {
                if byte == 0 {
                    if run_length <= 257 {
                        output.push(ESCAPE);
                        output.push((run_length - 3) as u8);
                    } else {
                        output.push(ESCAPE);
                        output.push(254);
                        let remaining = run_length - 257;
                        for _ in 0..remaining {
                            output.push(0);
                        }
                    }
                } else {
                    output.push(ESCAPE);
                    output.push(ESCAPE);
                    output.push(byte);
                    output.push((run_length - 4) as u8);
                }
                i += run_length;
            } else if byte == ESCAPE {
                output.push(ESCAPE);
                output.push(0);
                i += 1;
            } else {
                output.push(byte);
                i += 1;
            }
        }

        output
    }

    pub fn rle_decode(data: &[u8]) -> Vec<u8> {
        let mut output = Vec::with_capacity(data.len() * 2);
        let mut i = 0;

        while i < data.len() {
            if data[i] == ESCAPE {
                if i + 1 >= data.len() {
                    break;
                }

                let code = data[i + 1];

                if code == 0 {
                    output.push(ESCAPE);
                    i += 2;
                } else if code < 255 {
                    let zero_count = (code as usize) + 3;
                    output.extend(std::iter::repeat(0).take(zero_count));
                    i += 2;
                } else {
                    if i + 3 >= data.len() {
                        break;
                    }
                    let value = data[i + 2];
                    let count = (data[i + 3] as usize) + 4;
                    output.extend(std::iter::repeat(value).take(count));
                    i += 4;
                }
            } else {
                output.push(data[i]);
                i += 1;
            }
        }

        output
    }

    pub fn should_apply(data: &[u8]) -> bool {
        if data.is_empty() {
            return false;
        }

        let mut zero_count = 0;
        let mut zero_runs = 0;

        let mut i = 0;
        while i < data.len() {
            if data[i] == 0 {
                zero_count += 1;
                let mut run_len = 1;
                while i + run_len < data.len() && data[i + run_len] == 0 {
                    run_len += 1;
                }
                if run_len >= 4 {
                    zero_runs += 1;
                }
                i += run_len;
            } else {
                i += 1;
            }
        }

        let zero_ratio = zero_count as f64 / data.len() as f64;
        zero_ratio > 0.3 || zero_runs > data.len() / 32
    }
}

impl Transformation for RleTransformation {
    fn kind(&self) -> TransformationKind {
        TransformationKind::Rle
    }

    fn transform(&self, data: &[u8]) -> (Option<Vec<u8>>, Vec<u8>) {
        if data.is_empty() {
            return (None, Vec::new());
        }

        if Self::should_apply(data) {
            (Some(Self::rle_encode(data)), Vec::new())
        } else {
            (None, Vec::new())
        }
    }

    fn inverse(&self, data: Vec<u8>, _extra: &[u8]) -> Vec<u8> {
        if data.is_empty() {
            return data;
        }
        Self::rle_decode(&data)
    }

    fn extra_data_size(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rle_roundtrip() {
        let test_cases: &[&[u8]] = &[
            b"",
            b"a",
            b"aaaa",
            b"aaaaa",
            &[0, 0, 0, 0],
            &[0, 0, 0, 0, 0],
            &[255],
            &[255, 255],
            &[1, 2, 3, 4],
            &[0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0],
        ];

        for case in test_cases {
            let encoded = RleTransformation::rle_encode(case);
            let decoded = RleTransformation::rle_decode(&encoded);
            assert_eq!(decoded, *case, "Failed for input: {:?}", case);
        }
    }

    #[test]
    fn test_rle_zero_runs() {
        let zeros: &[u8] = &[0, 0, 0, 0, 0, 0, 0, 0];
        let encoded = RleTransformation::rle_encode(zeros);
        assert!(encoded.len() < zeros.len(), "RLE should compress zero runs");
        let decoded = RleTransformation::rle_decode(&encoded);
        assert_eq!(decoded, zeros);
    }

    #[test]
    fn test_rle_escape() {
        let with_escape: &[u8] = &[1, 255, 2, 255, 255, 3];
        let encoded = RleTransformation::rle_encode(with_escape);
        let decoded = RleTransformation::rle_decode(&encoded);
        assert_eq!(decoded, with_escape);
    }

    #[test]
    fn test_should_apply() {
        let many_zeros: &[u8] = &[0, 0, 0, 0, 0, 0, 0, 0, 1, 2];
        assert!(RleTransformation::should_apply(many_zeros));

        let few_zeros: &[u8] = &[1, 2, 3, 4, 5, 6, 7, 8, 0, 1];
        assert!(!RleTransformation::should_apply(few_zeros));
    }
}
