use rand::{Rng, prelude::*};

use super::types::MondrianNode;

pub(crate) fn sample_exponential(rng: &mut StdRng, rate: f32) -> f32 {
    let u: f32 = rng.gen_range(0.0..1.0);
    -u.ln() / rate
}

pub(crate) fn sample_split(node: &MondrianNode, rng: &mut StdRng) -> (i32, f32, f32) {
    let gaps: Vec<f32> = node
        .max_bounds
        .iter()
        .zip(node.min_bounds.iter())
        .map(|(max, min)| max - min)
        .collect();

    let total_gap: f32 = gaps.iter().sum();

    if total_gap <= 0.0 {
        return (-1, 0.0, f32::INFINITY);
    }

    let split_time = sample_exponential(rng, 1.0 / total_gap);

    let valid_indices: Vec<usize> = gaps
        .iter()
        .enumerate()
        .filter(|(_, g)| **g > 0.0)
        .map(|(i, _)| i)
        .collect();

    if valid_indices.is_empty() {
        return (-1, 0.0, f32::INFINITY);
    }

    let mut running_sum = 0.0f32;
    let cum_probs: Vec<f32> = valid_indices
        .iter()
        .map(|&i| {
            running_sum += gaps[i];
            running_sum / total_gap
        })
        .collect();

    let r: f32 = rng.gen_range(0.0..1.0);
    let split_dim = cum_probs
        .iter()
        .enumerate()
        .find(|(_, cp)| r <= **cp)
        .map(|(i, _)| valid_indices[i])
        .unwrap_or(valid_indices[0]);

    let min_val = node.min_bounds[split_dim];
    let max_val = node.max_bounds[split_dim];
    let split_value: f32 = rng.gen_range(min_val..max_val);

    (split_dim as i32, split_value, split_time)
}

pub(crate) fn should_split(
    node: &MondrianNode,
    x: &[f32],
    max_depth: i32,
    parent_time: f32,
    rng: &mut StdRng,
) -> bool {
    if node.n_samples == 0 || node.depth >= max_depth {
        return false;
    }

    let extended_gap: f32 = node
        .min_bounds
        .iter()
        .zip(node.max_bounds.iter())
        .zip(x.iter())
        .map(|((&min, &max), &xi)| {
            let new_min = min.min(xi);
            let new_max = max.max(xi);
            new_max - new_min
        })
        .sum();

    let gap_increase = extended_gap - node.total_gap();

    if gap_increase <= 0.0 {
        return false;
    }

    sample_exponential(rng, 1.0 / gap_increase) < parent_time
}
