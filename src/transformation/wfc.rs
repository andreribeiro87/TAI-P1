//! Weighted-frequency-count style post-BWT transform.

use crate::transformation::{Transformation, TransformationKind};

const RESCALE_THRESHOLD: u32 = 1 << 20;

pub struct WfcTransformation;

struct WfcState {
    symbols: [u8; 256],
    positions: [u8; 256],
    weights: [u32; 256],
    total_weight: u32,
}

impl WfcState {
    fn new() -> Self {
        let mut symbols = [0u8; 256];
        let mut positions = [0u8; 256];
        for idx in 0..256 {
            symbols[idx] = idx as u8;
            positions[idx] = idx as u8;
        }
        Self {
            symbols,
            positions,
            weights: [1u32; 256],
            total_weight: 256,
        }
    }

    fn encode_symbol(&mut self, byte: u8) -> u8 {
        let position = self.positions[byte as usize];
        self.touch(byte, position as usize);
        position
    }

    fn decode_rank(&mut self, rank: u8) -> u8 {
        let byte = self.symbols[rank as usize];
        self.touch(byte, rank as usize);
        byte
    }

    fn touch(&mut self, byte: u8, mut position: usize) {
        let index = byte as usize;
        self.weights[index] = self.weights[index].saturating_add(1);
        self.total_weight = self.total_weight.saturating_add(1);

        while position > 0 {
            let prev = self.symbols[position - 1];
            let prev_index = prev as usize;
            if self.weights[index] < self.weights[prev_index] {
                break;
            }

            self.symbols[position] = prev;
            self.positions[prev_index] = position as u8;
            self.symbols[position - 1] = byte;
            self.positions[index] = (position - 1) as u8;
            position -= 1;
        }

        if self.total_weight >= RESCALE_THRESHOLD {
            self.rescale();
        }
    }

    fn rescale(&mut self) {
        self.total_weight = 0;
        for weight in &mut self.weights {
            *weight = (*weight / 2).max(1);
            self.total_weight += *weight;
        }
    }
}

impl WfcTransformation {
    pub fn encode(data: &[u8]) -> Vec<u8> {
        let mut state = WfcState::new();
        let mut output = Vec::with_capacity(data.len());
        for &byte in data {
            output.push(state.encode_symbol(byte));
        }
        output
    }

    pub fn decode(data: &[u8]) -> Vec<u8> {
        let mut state = WfcState::new();
        let mut output = Vec::with_capacity(data.len());
        for &rank in data {
            output.push(state.decode_rank(rank));
        }
        output
    }
}

impl Transformation for WfcTransformation {
    fn kind(&self) -> TransformationKind {
        TransformationKind::Wfc
    }

    fn transform(&self, data: &[u8]) -> (Option<Vec<u8>>, Vec<u8>) {
        if data.is_empty() {
            return (None, Vec::new());
        }
        (Some(Self::encode(data)), Vec::new())
    }

    fn inverse(&self, data: Vec<u8>, _extra: &[u8]) -> Vec<u8> {
        if data.is_empty() {
            return data;
        }
        Self::decode(&data)
    }

    fn extra_data_size(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_wfc() {
        let cases: &[&[u8]] = &[
            b"",
            b"a",
            b"banana banana banana",
            b"mississippi",
            &[0, 1, 2, 3, 4, 5, 255, 0, 255],
        ];

        for case in cases {
            let encoded = WfcTransformation::encode(case);
            let decoded = WfcTransformation::decode(&encoded);
            assert_eq!(decoded, *case, "failed for input: {:?}", case);
        }
    }

    #[test]
    fn repeated_symbols_collapse_towards_front() {
        let encoded = WfcTransformation::encode(b"aaaaabaaaaa");
        assert_eq!(encoded[1], 0);
        assert!(encoded.iter().filter(|&&rank| rank == 0).count() >= 6);
    }
}