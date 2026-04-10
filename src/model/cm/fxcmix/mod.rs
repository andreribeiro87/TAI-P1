mod impl_methods;
mod model;

pub use model::FxCmixModel;

use std::ops::Range;
use arithmetic_coding::Model;
use super::super::MAX_DENOM;

impl Model for FxCmixModel {
    type B = u32;
    type Symbol = u8;
    type ValueError = std::convert::Infallible;

    fn probability(&mut self, symbol: Option<&u8>, _index: u32) -> Result<Range<u32>, Self::ValueError> {
        let slot = symbol
            .map(|&b| {
                let s = self.byte_to_slot[b as usize];
                if s == u16::MAX {
                    panic!("inactive byte in FxCmixModel::probability");
                }
                s as usize
            })
            .expect("EOF not supported");
        Ok(self.cumul[slot]..self.cumul[slot + 1])
    }

    fn symbol(&mut self, value: u32, _index: u32) -> Option<u8> {
        let ns = self.num_slots;
        let slot = self.cumul[..=ns]
            .partition_point(|&c| c <= value)
            .saturating_sub(1);
        Some(self.slot_to_byte[slot])
    }

    fn max_denominator(&mut self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&mut self) -> u32 {
        self.cumul[self.num_slots]
    }

    fn update(&mut self, symbol: Option<&u8>, _index: u32) {
        let slot = symbol
            .map(|&b| {
                let s = self.byte_to_slot[b as usize];
                if s == u16::MAX {
                    panic!("inactive byte in FxCmixModel::update");
                }
                s as usize
            })
            .expect("EOF not supported");

        self.update_mixer(slot);
        if let Some(&b) = symbol {
            self.update_match_table(b);
        }
        self.update_sub_models(slot);
        if let Some(&b) = symbol {
            self.advance_contexts(b);
            let _ = self.mondrian.predict_and_update(b);
            self.apply_drift_update();
        }
        self.rebuild_cumul();
    }

    fn alphabet(&mut self) -> Vec<u8> {
        self.slot_to_byte.clone()
    }

    fn add_symbol_to_alphabet(&mut self, _symbol: u8, _index: u32) {}

    fn alphabet_additions(&mut self) -> std::collections::HashMap<u32, u8> {
        std::collections::HashMap::new()
    }
}
