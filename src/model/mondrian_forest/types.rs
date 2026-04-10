#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegimeType {
    Text = 0,
    Binary = 1,
    StructuredBinary = 2,
    Compressed = 3,
}

impl RegimeType {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => RegimeType::Text,
            1 => RegimeType::Binary,
            2 => RegimeType::StructuredBinary,
            3 => RegimeType::Compressed,
            _ => RegimeType::Binary,
        }
    }

    pub fn as_usize(&self) -> usize {
        *self as usize
    }
}

#[derive(Debug, Clone)]
pub(crate) struct MondrianNode {
    pub(crate) min_bounds: Vec<f32>,
    pub(crate) max_bounds: Vec<f32>,
    pub(crate) split_dim: i32,
    pub(crate) split_value: f32,
    pub(crate) left: Option<Box<MondrianNode>>,
    pub(crate) right: Option<Box<MondrianNode>>,
    pub(crate) counts: Vec<i64>,
    pub(crate) n_samples: i64,
    pub(crate) depth: i32,
}

impl MondrianNode {
    pub(crate) fn new(feature_dim: usize, n_classes: usize) -> Self {
        Self {
            min_bounds: vec![f32::INFINITY; feature_dim],
            max_bounds: vec![f32::NEG_INFINITY; feature_dim],
            split_dim: -1,
            split_value: 0.0,
            left: None,
            right: None,
            counts: vec![0i64; n_classes],
            n_samples: 0,
            depth: 0,
        }
    }

    pub(crate) fn is_leaf(&self) -> bool {
        self.left.is_none() && self.right.is_none()
    }

    pub(crate) fn update_bounds(&mut self, x: &[f32]) {
        for i in 0..self.min_bounds.len() {
            self.min_bounds[i] = self.min_bounds[i].min(x[i]);
            self.max_bounds[i] = self.max_bounds[i].max(x[i]);
        }
    }

    pub(crate) fn total_gap(&self) -> f32 {
        if self.n_samples == 0 {
            return 0.0;
        }
        self.max_bounds
            .iter()
            .zip(self.min_bounds.iter())
            .map(|(max, min)| max - min)
            .sum()
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub(crate) struct TreeStats {
    pub(crate) n_samples: i64,
    pub(crate) n_nodes: i32,
}

#[derive(Debug, Clone)]
pub(crate) struct FlatMondrianNode {
    pub(crate) split_dim: i32,
    pub(crate) split_value: f32,
    pub(crate) left: i32,
    pub(crate) right: i32,
    pub(crate) n_samples: i64,
    pub(crate) depth: i32,
    pub(crate) min_bounds: Vec<f32>,
    pub(crate) max_bounds: Vec<f32>,
    pub(crate) counts: Vec<i64>,
}
