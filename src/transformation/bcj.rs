//! x86 E8/E9 branch filter.

use crate::transformation::{Transformation, TransformationKind};

const CALL_REL32: u8 = 0xE8;
const JMP_REL32: u8 = 0xE9;
const MIN_OPCODE_HITS: usize = 8;
const SAMPLE_LIMIT: usize = 1 << 20;

pub struct BcjX86Transformation;

impl BcjX86Transformation {
    pub fn should_apply(data: &[u8]) -> bool {
        if data.len() < 5 {
            return false;
        }
        if Self::looks_like_x86_elf(data) {
            return true;
        }

        let sample_len = data.len().min(SAMPLE_LIMIT);
        let hits = Self::count_candidate_opcodes(&data[..sample_len]);
        hits >= MIN_OPCODE_HITS && hits.saturating_mul(256) >= sample_len
    }

    fn looks_like_x86_elf(data: &[u8]) -> bool {
        if data.len() < 20 || &data[..4] != b"\x7FELF" {
            return false;
        }
        let e_machine = u16::from_le_bytes([data[18], data[19]]);
        matches!(e_machine, 3 | 62)
    }

    fn count_candidate_opcodes(data: &[u8]) -> usize {
        let mut hits = 0usize;
        let mut index = 0usize;
        while index + 4 < data.len() {
            if matches!(data[index], CALL_REL32 | JMP_REL32) {
                hits += 1;
                index += 5;
            } else {
                index += 1;
            }
        }
        hits
    }

    fn apply(data: &[u8], encode: bool) -> Vec<u8> {
        let mut output = data.to_vec();
        let mut index = 0usize;

        while index + 4 < output.len() {
            let opcode = output[index];
            if matches!(opcode, CALL_REL32 | JMP_REL32) {
                let value = i32::from_le_bytes([
                    output[index + 1],
                    output[index + 2],
                    output[index + 3],
                    output[index + 4],
                ]);
                let offset = (index as u32).wrapping_add(5) as i32;
                let adjusted = if encode {
                    value.wrapping_add(offset)
                } else {
                    value.wrapping_sub(offset)
                };
                output[index + 1..index + 5].copy_from_slice(&adjusted.to_le_bytes());
                index += 5;
            } else {
                index += 1;
            }
        }

        output
    }

    pub fn encode(data: &[u8]) -> Vec<u8> {
        Self::apply(data, true)
    }

    pub fn decode(data: &[u8]) -> Vec<u8> {
        Self::apply(data, false)
    }
}

impl Transformation for BcjX86Transformation {
    fn kind(&self) -> TransformationKind {
        TransformationKind::BcjX86
    }

    fn transform(&self, data: &[u8]) -> (Option<Vec<u8>>, Vec<u8>) {
        if !Self::should_apply(data) {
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
    fn roundtrip_bcj() {
        let data = vec![
            0x90, 0xE8, 0x05, 0x00, 0x00, 0x00, 0x90, 0x90, 0xE9, 0xF8, 0xFF, 0xFF, 0xFF, 0x90,
        ];
        let encoded = BcjX86Transformation::encode(&data);
        let decoded = BcjX86Transformation::decode(&encoded);
        assert_eq!(decoded, data);
    }

    #[test]
    fn detects_x86_elf() {
        let mut elf = vec![0u8; 64];
        elf[0..4].copy_from_slice(b"\x7FELF");
        elf[18..20].copy_from_slice(&62u16.to_le_bytes());
        assert!(BcjX86Transformation::should_apply(&elf));
    }
}
