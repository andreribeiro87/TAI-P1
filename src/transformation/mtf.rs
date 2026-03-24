//! Move-To-Front (MTF) transformation.
//!
//! MTF converts the BWT output's clustered repeated bytes into a sequence with
//! many small integers (mostly zeros), sharpening the probability distribution
//! for entropy coders.
//!
//! # Algorithm
//!
//! 1. Initialize a list `L = [0, 1, 2, ..., 255]`
//! 2. For each input byte `b`:
//!    - Output the position (rank) of `b` in `L`
//!    - Move `b` to the front of `L`
//!
//! # Properties
//!
//! - BWT output typically has clustered repeated bytes
//! - MTF converts these clusters to runs of zeros and small integers
//! - Inverse is symmetric: no metadata required
//! - O(256) per symbol, vectorizable with SIMD

use crate::transformation::{Transformation, TransformationKind};

pub struct MtfTransformation;

impl MtfTransformation {
    pub fn mtf_encode(data: &[u8]) -> Vec<u8> {
        let mut list: [u8; 256] = {
            let mut arr = [0u8; 256];
            for (i, item) in arr.iter_mut().enumerate() {
                *item = i as u8;
            }
            arr
        };

        let mut output = Vec::with_capacity(data.len());
        for &byte in data {
            let pos = list.iter().position(|&x| x == byte).unwrap() as u8;
            output.push(pos);

            if pos > 0 {
                let val = list[pos as usize];
                for i in (1..=pos as usize).rev() {
                    list[i] = list[i - 1];
                }
                list[0] = val;
            }
        }
        output
    }

    pub fn mtf_decode(data: &[u8]) -> Vec<u8> {
        let mut list: [u8; 256] = {
            let mut arr = [0u8; 256];
            for (i, item) in arr.iter_mut().enumerate() {
                *item = i as u8;
            }
            arr
        };

        let mut output = Vec::with_capacity(data.len());
        for &rank in data {
            let byte = list[rank as usize];
            output.push(byte);

            if rank > 0 {
                for i in (1..=rank as usize).rev() {
                    list[i] = list[i - 1];
                }
                list[0] = byte;
            }
        }
        output
    }
}

impl Transformation for MtfTransformation {
    fn kind(&self) -> TransformationKind {
        TransformationKind::Mtf
    }

    fn transform(&self, data: &[u8]) -> (Option<Vec<u8>>, Vec<u8>) {
        if data.is_empty() {
            return (None, Vec::new());
        }
        (Some(Self::mtf_encode(data)), Vec::new())
    }

    fn inverse(&self, data: Vec<u8>, _extra: &[u8]) -> Vec<u8> {
        if data.is_empty() {
            return data;
        }
        Self::mtf_decode(&data)
    }

    fn extra_data_size(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mtf_roundtrip() {
        let test_cases: &[&[u8]] = &[
            b"",
            b"a",
            b"aa",
            b"abc",
            b"aaaa",
            b"abcdabcd",
            b"hello world",
            &[0, 1, 2, 3, 255, 254, 253],
        ];

        for case in test_cases {
            let encoded = MtfTransformation::mtf_encode(case);
            let decoded = MtfTransformation::mtf_decode(&encoded);
            assert_eq!(decoded, *case, "Failed for input: {:?}", case);
        }
    }

    #[test]
    fn test_mtf_bwt_like_output() {
        let bwt_like: &[u8] = &[b'a', b'a', b'a', b'a', b'b', b'b', b'c', b'c', b'c'];
        let encoded = MtfTransformation::mtf_encode(bwt_like);

        assert_eq!(encoded[0], 97);
        assert!(encoded.iter().all(|&x| x < 100));
    }

    #[test]
    fn test_transformation_trait() {
        let t = MtfTransformation;
        let data = b"hello world".to_vec();

        let (encoded, meta) = t.transform(&data);
        assert!(meta.is_empty());

        let encoded = encoded.unwrap();
        let decoded = t.inverse(encoded, &meta);
        assert_eq!(decoded, data);
    }
}
