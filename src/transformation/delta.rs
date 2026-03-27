//! Delta Encoding transformation.
//!
//! Delta encoding applies differencing to numerical or time-series data,
//! dramatically reducing magnitude and making downstream entropy coding
//! more efficient.
//!
//! # Variants
//!
//! | Variant | Formula | Use Case |
//! |---------|---------|----------|
//! | First-order | `d[i] = x[i] - x[i-1]` | Monotonic sequences, sensor data |
//! | Second-order | `d²[i] = d[i] - d[i-1]` | Smoothly varying signals |
//! | XOR | `d[i] = x[i] XOR x[i-1]` | Floating-point, non-monotone |
//!
//! # Detection Heuristic
//!
//! Delta encoding is applied when:
//! - Variance of raw data > threshold
//! - Variance of delta < threshold (indicating smooth changes)
//!
//! # Metadata
//!
//! The first byte (or first two bytes for second-order) must be stored
//! to enable exact reconstruction.

use crate::transformation::{Transformation, TransformationKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaVariant {
    FirstOrder,
    SecondOrder,
    Xor,
}

pub struct DeltaTransformation {
    variant: DeltaVariant,
}

impl DeltaTransformation {
    pub fn first_order() -> Self {
        Self {
            variant: DeltaVariant::FirstOrder,
        }
    }

    pub fn second_order() -> Self {
        Self {
            variant: DeltaVariant::SecondOrder,
        }
    }

    pub fn xor() -> Self {
        Self {
            variant: DeltaVariant::Xor,
        }
    }

    pub fn delta_encode_first_order(data: &[u8]) -> (Vec<u8>, u8) {
        if data.is_empty() {
            return (Vec::new(), 0);
        }

        let first = data[0];
        let mut output = Vec::with_capacity(data.len());

        output.push(first);
        for i in 1..data.len() {
            let delta = data[i].wrapping_sub(data[i - 1]);
            output.push(delta);
        }

        (output, first)
    }

    pub fn delta_decode_first_order(data: &[u8], _first: u8) -> Vec<u8> {
        if data.is_empty() {
            return Vec::new();
        }

        let mut output = Vec::with_capacity(data.len());
        output.push(data[0]);

        for i in 1..data.len() {
            let original = output[i - 1].wrapping_add(data[i]);
            output.push(original);
        }

        output
    }

    pub fn delta_encode_second_order(data: &[u8]) -> (Vec<u8>, [u8; 2]) {
        if data.is_empty() {
            return (Vec::new(), [0, 0]);
        }
        if data.len() == 1 {
            return (data.to_vec(), [data[0], 0]);
        }

        let first = data[0];
        let first_delta = data[1].wrapping_sub(data[0]);

        let mut first_order = Vec::with_capacity(data.len());
        first_order.push(first);
        first_order.push(first_delta);
        for i in 2..data.len() {
            first_order.push(data[i].wrapping_sub(data[i - 1]));
        }

        let mut output = Vec::with_capacity(data.len());
        output.push(first);
        output.push(first_delta);
        for i in 2..first_order.len() {
            output.push(first_order[i].wrapping_sub(first_order[i - 1]));
        }

        (output, [first, first_delta])
    }

    pub fn delta_decode_second_order(data: &[u8], _initial: [u8; 2]) -> Vec<u8> {
        if data.is_empty() {
            return Vec::new();
        }
        if data.len() == 1 {
            return data.to_vec();
        }

        let mut first_order = Vec::with_capacity(data.len());
        first_order.push(data[0]);
        first_order.push(data[1]);
        for i in 2..data.len() {
            let val = first_order[i - 1].wrapping_add(data[i]);
            first_order.push(val);
        }

        let mut output = Vec::with_capacity(data.len());
        output.push(first_order[0]);
        for i in 1..first_order.len() {
            output.push(output[i - 1].wrapping_add(first_order[i]));
        }

        output
    }

    pub fn delta_encode_xor(data: &[u8]) -> (Vec<u8>, u8) {
        if data.is_empty() {
            return (Vec::new(), 0);
        }

        let first = data[0];
        let mut output = Vec::with_capacity(data.len());

        output.push(first);
        for i in 1..data.len() {
            output.push(data[i] ^ data[i - 1]);
        }

        (output, first)
    }

    pub fn delta_decode_xor(data: &[u8], _first: u8) -> Vec<u8> {
        if data.is_empty() {
            return Vec::new();
        }

        let mut output = Vec::with_capacity(data.len());
        output.push(data[0]);

        for i in 1..data.len() {
            output.push(data[i] ^ output[i - 1]);
        }

        output
    }

    pub fn compute_variance(data: &[u8]) -> f64 {
        if data.is_empty() {
            return 0.0;
        }

        let n = data.len() as f64;
        let mean = data.iter().map(|&x| x as f64).sum::<f64>() / n;
        let variance = data
            .iter()
            .map(|&x| {
                let d = x as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / n;

        variance
    }

    pub fn should_apply_first_order(data: &[u8]) -> bool {
        if data.len() < 16 {
            return false;
        }

        let raw_var = Self::compute_variance(data);

        let (delta, _) = Self::delta_encode_first_order(data);
        let delta_var = if delta.len() > 1 {
            Self::compute_variance(&delta[1..])
        } else {
            0.0
        };

        raw_var > 500.0 && delta_var < raw_var * 0.5
    }

    pub fn should_apply_xor(data: &[u8]) -> bool {
        if data.len() < 16 {
            return false;
        }

        let raw_var = Self::compute_variance(data);

        let (delta, _) = Self::delta_encode_xor(data);
        let delta_var = if delta.len() > 1 {
            Self::compute_variance(&delta[1..])
        } else {
            0.0
        };

        raw_var > 500.0 && delta_var < raw_var * 0.6
    }
}

impl Transformation for DeltaTransformation {
    fn kind(&self) -> TransformationKind {
        match self.variant {
            DeltaVariant::FirstOrder => TransformationKind::DeltaFirstOrder,
            DeltaVariant::SecondOrder => TransformationKind::DeltaSecondOrder,
            DeltaVariant::Xor => TransformationKind::DeltaXor,
        }
    }

    fn transform(&self, data: &[u8]) -> (Option<Vec<u8>>, Vec<u8>) {
        if data.is_empty() {
            return (None, Vec::new());
        }

        let (encoded, meta) = match self.variant {
            DeltaVariant::FirstOrder => {
                let (output, first) = Self::delta_encode_first_order(data);
                (output, vec![first])
            }
            DeltaVariant::SecondOrder => {
                let (output, initial) = Self::delta_encode_second_order(data);
                (output, vec![initial[0], initial[1]])
            }
            DeltaVariant::Xor => {
                let (output, first) = Self::delta_encode_xor(data);
                (output, vec![first])
            }
        };

        (Some(encoded), meta)
    }

    fn inverse(&self, data: Vec<u8>, extra: &[u8]) -> Vec<u8> {
        if data.is_empty() {
            return data;
        }

        match self.variant {
            DeltaVariant::FirstOrder => {
                let first = extra
                    .get(0)
                    .copied()
                    .unwrap_or(data.get(0).copied().unwrap_or(0));
                Self::delta_decode_first_order(&data, first)
            }
            DeltaVariant::SecondOrder => {
                let initial = [
                    extra
                        .get(0)
                        .copied()
                        .unwrap_or(data.get(0).copied().unwrap_or(0)),
                    extra
                        .get(1)
                        .copied()
                        .unwrap_or(data.get(1).copied().unwrap_or(0)),
                ];
                Self::delta_decode_second_order(&data, initial)
            }
            DeltaVariant::Xor => {
                let first = extra
                    .get(0)
                    .copied()
                    .unwrap_or(data.get(0).copied().unwrap_or(0));
                Self::delta_decode_xor(&data, first)
            }
        }
    }

    fn extra_data_size(&self) -> usize {
        match self.variant {
            DeltaVariant::FirstOrder => 1,
            DeltaVariant::SecondOrder => 2,
            DeltaVariant::Xor => 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_delta_first_order_roundtrip() {
        let test_cases: &[&[u8]] = &[
            b"",
            b"a",
            b"ab",
            b"abcdef",
            &[0, 1, 2, 3, 4, 5],
            &[10, 20, 30, 40, 50],
            &[255, 0, 1, 2],
        ];

        for case in test_cases {
            let (encoded, first) = DeltaTransformation::delta_encode_first_order(case);
            let decoded = DeltaTransformation::delta_decode_first_order(&encoded, first);
            assert_eq!(decoded, *case, "Failed for input: {:?}", case);
        }
    }

    #[test]
    fn test_delta_second_order_roundtrip() {
        let test_cases: &[&[u8]] = &[b"", b"a", b"ab", b"abcdef", &[0, 2, 6, 12, 20, 30]];

        for case in test_cases {
            let (encoded, initial) = DeltaTransformation::delta_encode_second_order(case);
            let decoded = DeltaTransformation::delta_decode_second_order(&encoded, initial);
            assert_eq!(decoded, *case, "Failed for input: {:?}", case);
        }
    }

    #[test]
    fn test_delta_xor_roundtrip() {
        let test_cases: &[&[u8]] = &[
            b"",
            b"a",
            b"ab",
            b"abcdef",
            &[0x00, 0xFF, 0x00, 0xFF],
            &[0b10101010, 0b01010101, 0b10101010, 0b01010101],
        ];

        for case in test_cases {
            let (encoded, first) = DeltaTransformation::delta_encode_xor(case);
            let decoded = DeltaTransformation::delta_decode_xor(&encoded, first);
            assert_eq!(decoded, *case, "Failed for input: {:?}", case);
        }
    }

    #[test]
    fn test_transformation_trait() {
        let t = DeltaTransformation::first_order();
        let data: Vec<u8> = (0..100).collect();

        let (encoded, meta) = t.transform(&data);
        let encoded = encoded.unwrap();
        let decoded = t.inverse(encoded, &meta);
        assert_eq!(decoded, data);
    }

    #[test]
    fn test_should_apply() {
        let monotonic: Vec<u8> = (0..=255).collect();
        let repeated: Vec<u8> = [1, 2, 3].iter().copied().cycle().take(256).collect();

        assert!(DeltaTransformation::should_apply_first_order(&monotonic));
        assert!(!DeltaTransformation::should_apply_first_order(&repeated));
    }
}
