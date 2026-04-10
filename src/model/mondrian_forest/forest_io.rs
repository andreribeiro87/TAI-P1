use std::{
    fs,
    io::{self, Cursor, Read},
    path::Path,
};

use rand::prelude::*;

use crate::model::feature_vec::FeatureVecBuilder;

use super::forest::MondrianForest;
use super::io::{
    mondrian_weights_dir, read_f32, read_i32, read_i64, read_u8, read_u32, read_u64,
    rebuild_mondrian_node,
};
use super::tree::MondrianTree;
use super::types::{FlatMondrianNode, MondrianNode, TreeStats};
use super::{FEATURE_DIM, MONDRIAN_BOOTSTRAP_MAGIC, MONDRIAN_BOOTSTRAP_VERSION, REGIME_COUNT};

impl MondrianForest {
    pub fn load_bootstrap(path: &Path) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let mut cursor = Cursor::new(bytes.as_slice());

        let mut magic = [0u8; 4];
        cursor.read_exact(&mut magic)?;
        if &magic != MONDRIAN_BOOTSTRAP_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid Mondrian bootstrap magic in {}", path.display()),
            ));
        }

        let version = read_u32(&mut cursor)?;
        if version != MONDRIAN_BOOTSTRAP_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported Mondrian bootstrap version {} in {}",
                    version,
                    path.display()
                ),
            ));
        }

        let n_trees = read_u32(&mut cursor)? as usize;
        let n_classes = read_u32(&mut cursor)? as usize;
        let feature_dim = read_u32(&mut cursor)? as usize;
        if n_classes != REGIME_COUNT {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported Mondrian class count {}", n_classes),
            ));
        }
        if feature_dim != FEATURE_DIM {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Mondrian bootstrap feature dimension {} does not match runtime {}",
                    feature_dim, FEATURE_DIM
                ),
            ));
        }

        let discount_param = read_f32(&mut cursor)?;
        let max_depth = read_i32(&mut cursor)?;
        let drift_threshold = read_f32(&mut cursor)?;
        let ema_alpha = read_f32(&mut cursor)?;
        let min_samples_before_drift = read_u32(&mut cursor)? as usize;
        let error_ema = read_f32(&mut cursor)?;
        let total_samples = read_u64(&mut cursor)? as usize;
        let drift_detected = read_u8(&mut cursor)? != 0;
        let rng_seed = read_u64(&mut cursor)?;

        let trees = (0..n_trees)
            .map(|index| {
                parse_tree(
                    &mut cursor,
                    index,
                    n_classes,
                    feature_dim,
                    discount_param,
                    max_depth,
                    rng_seed,
                )
            })
            .collect::<io::Result<Vec<_>>>()?;

        Ok(Self {
            n_classes,
            feature_dim,
            discount_param,
            max_depth,
            drift_threshold,
            ema_alpha,
            min_samples_before_drift,
            rng_seed,
            trees,
            error_ema,
            total_samples,
            drift_detected,
            feature_builder: FeatureVecBuilder::new(),
            history: Vec::with_capacity(256),
        })
    }

    pub fn load_default() -> io::Result<Self> {
        Self::load_bootstrap(&mondrian_weights_dir().join("mondrian_bootstrap.bin"))
    }
}

fn parse_tree(
    cursor: &mut Cursor<&[u8]>,
    index: usize,
    n_classes: usize,
    feature_dim: usize,
    discount_param: f32,
    max_depth: i32,
    rng_seed: u64,
) -> io::Result<MondrianTree> {
    let stats_n_samples = read_i64(cursor)?;
    let stats_n_nodes = read_i32(cursor)?;
    let node_count = read_u32(cursor)? as usize;

    let flat_nodes = (0..node_count)
        .map(|_| parse_flat_node(cursor, feature_dim, n_classes))
        .collect::<io::Result<Vec<_>>>()?;

    let seed = rng_seed.wrapping_add(index as u64);
    let root = if flat_nodes.is_empty() {
        MondrianNode::new(feature_dim, n_classes)
    } else {
        rebuild_mondrian_node(&flat_nodes, 0)?
    };

    Ok(MondrianTree {
        n_classes,
        feature_dim,
        discount_param,
        max_depth,
        seed,
        root,
        stats: TreeStats {
            n_samples: stats_n_samples,
            n_nodes: stats_n_nodes.max(node_count as i32),
        },
        rng: StdRng::seed_from_u64(seed),
    })
}

fn parse_flat_node(
    cursor: &mut Cursor<&[u8]>,
    feature_dim: usize,
    n_classes: usize,
) -> io::Result<FlatMondrianNode> {
    let split_dim = read_i32(cursor)?;
    let split_value = read_f32(cursor)?;
    let left = read_i32(cursor)?;
    let right = read_i32(cursor)?;
    let n_samples = read_i64(cursor)?;
    let depth = read_i32(cursor)?;

    let mut min_bounds = vec![0.0f32; feature_dim];
    for value in &mut min_bounds {
        *value = read_f32(cursor)?;
    }

    let mut max_bounds = vec![0.0f32; feature_dim];
    for value in &mut max_bounds {
        *value = read_f32(cursor)?;
    }

    let mut counts = vec![0i64; n_classes];
    for value in &mut counts {
        *value = read_i64(cursor)?;
    }

    Ok(FlatMondrianNode {
        split_dim,
        split_value,
        left,
        right,
        n_samples,
        depth,
        min_bounds,
        max_bounds,
        counts,
    })
}
