use std::{cell::RefCell, collections::HashMap, ops::Range};

/// Local predictors can cache intermediate calculations during a lookup.
pub trait Model {
    type Symbol;
    type B;
    type ValueError: std::error::Error;
    const FIXED_DENOMINATOR: Option<Self::B> = None;
    fn probability(
        &mut self,
        value: Option<&Self::Symbol>,
        index: u32,
    ) -> Result<Range<Self::B>, Self::ValueError>;
    fn symbol(&mut self, value: Self::B, index: u32) -> Option<Self::Symbol>;
    fn denominator(&mut self) -> Self::B {
        Self::FIXED_DENOMINATOR.unwrap_or_else(|| self.max_denominator())
    }
    fn max_denominator(&mut self) -> Self::B;
    fn update(&mut self, _value: Option<&Self::Symbol>, _index: u32) {}
    fn alphabet(&mut self) -> Vec<Self::Symbol>;
    fn add_symbol_to_alphabet(&mut self, symbol: Self::Symbol, index: u32);
    fn alphabet_additions(&mut self) -> HashMap<u32, Self::Symbol>;
}

/// Adapt a position-aware predictor to the upstream coder. Both probability
/// and symbol lookups can populate caches. Only update advances the offset.
pub(crate) struct Indexed<M> {
    model: RefCell<M>,
    index: u32,
}

impl<M> Indexed<M> {
    pub(crate) fn new(model: M) -> Self {
        Self {
            model: RefCell::new(model),
            index: 0,
        }
    }
}

impl<M: Model<B = u32, Symbol = u8>> arithmetic_coding::Model for Indexed<M> {
    type Symbol = u8;
    type B = u32;
    type ValueError = M::ValueError;
    fn probability(&self, s: Option<&u8>) -> Result<Range<u32>, M::ValueError> {
        self.model.borrow_mut().probability(s, self.index)
    }
    fn symbol(&self, v: u32) -> Option<u8> {
        self.model.borrow_mut().symbol(v, self.index)
    }
    fn denominator(&self) -> u32 {
        self.model.borrow_mut().denominator()
    }
    fn max_denominator(&self) -> u32 {
        self.model.borrow_mut().max_denominator()
    }
    fn update(&mut self, s: Option<&u8>) {
        self.model.get_mut().update(s, self.index);
        self.index = self.index.wrapping_add(1);
    }
}
