use crate::{
    compress::compress_silent,
    model::{ModelKind, xgboost::EmpiricalXgbSelector},
    prng::analyze_glibc_random_bytes,
    transformation::{
        Transformation,
        learned_reorder::{TransformAction, TransformPolicy},
    },
};
use rayon::prelude::*;
use std::fs::File;
use std::io::Read;

// Heurística guloooosa

// pub fn infer_model_by_file_type(path: &str) -> ModelKind {
//     let kind = FileType::try_from_file(path);

//     println!("kind: {:?}", &kind.as_ref().unwrap());

//     match kind {
//         Ok(kind) => match kind.media_types().first() {
//             Some(&"application/octet-stream") => ModelKind::Order2,
//             Some(&"text/plain") => ModelKind::FxCmix,
//             Some(&"elf") => ModelKind::FenwickOrder1,
//             Some(&"image/jpeg") => ModelKind::PpmLite,
//             Some(&"image/png") => ModelKind::PpmLite,
//             _ => ModelKind::Order2,
//         },
//         Err(_) => ModelKind::Order2,
//     }
// }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeuristicMode {
    Fast,
    NormalFast,
    NormalAccurate,
    Accurate,
}

impl HeuristicMode {
    pub fn from_str(s: &str) -> HeuristicMode {
        match s {
            "heuristic-fast" | "fast" => HeuristicMode::Fast,
            "heuristic-normal-fast" | "normal-fast" => HeuristicMode::NormalFast,
            "heuristic-normal-accurate" | "normal-accurate" => HeuristicMode::NormalAccurate,
            "heuristic-accurate" | "accurate" => HeuristicMode::Accurate,
            _ => HeuristicMode::NormalFast,
        }
    }
}

#[derive(Debug, Clone)]
pub struct InferredCompressionPlan {
    pub model: ModelKind,
    pub transform_actions: Option<Vec<TransformAction>>,
    pub shortlist: Vec<ModelKind>,
    pub used_empirical_selector: bool,
}

pub fn infer_compression_plan(path: &str, mode: HeuristicMode) -> InferredCompressionPlan {
    eprintln!("[heuristic] planning compression for '{}' (mode={:?})", path, mode);
    if let Some(plan) = infer_with_empirical_selector(path, mode) {
        eprintln!(
            "[heuristic] empirical XGBoost selected model='{}', transform_actions={:?}",
            plan.model.label(),
            plan.transform_actions.as_deref().unwrap_or(&[])
        );
        return plan;
    }

    eprintln!("[heuristic] falling back to legacy file-signature heuristic");
    let model = infer_model_by_file_legacy(path, mode);
    eprintln!("[heuristic] legacy heuristic selected model='{}'", model.label());
    InferredCompressionPlan {
        model,
        transform_actions: None,
        shortlist: vec![model],
        used_empirical_selector: false,
    }
}

pub fn infer_model_by_file(path: &str, mode: HeuristicMode) -> ModelKind {
    infer_compression_plan(path, mode).model
}

fn infer_with_empirical_selector(
    path: &str,
    mode: HeuristicMode,
) -> Option<InferredCompressionPlan> {
    let selector = EmpiricalXgbSelector::maybe_load()?;
    let sample_budget = sample_budget_for_mode(&selector, mode);
    eprintln!("[xgb] sampling {} bytes from '{}'", sample_budget, path);
    let sample = read_file_prefix(path, sample_budget).ok()?;
    if sample.is_empty() {
        eprintln!("[xgb] sample is empty — skipping empirical selector");
        return None;
    }
    eprintln!("[xgb] running recommend_for_data on {} bytes", sample.len());

    let recommendation = selector.recommend_for_data(&sample).ok()?;
    let shortlist_len = shortlist_len_for_mode(&selector, mode);
    let shortlist = recommendation
        .ranked_models
        .iter()
        .take(shortlist_len)
        .map(|candidate| candidate.model_kind)
        .collect::<Vec<_>>();

    let ranked_candidates = recommendation
        .ranked_models
        .iter()
        .take(shortlist_len)
        .map(|candidate| (candidate.model_kind, candidate.predicted_cost))
        .collect::<Vec<_>>();

    let model = match mode {
        HeuristicMode::Fast | HeuristicMode::NormalFast => shortlist.first().copied()?,
        HeuristicMode::NormalAccurate | HeuristicMode::Accurate => evaluate_shortlist(
            &sample,
            &recommendation.transform_actions,
            &ranked_candidates,
        )
        .unwrap_or_else(|| shortlist.first().copied().unwrap()),
    };

    Some(InferredCompressionPlan {
        model,
        transform_actions: Some(recommendation.transform_actions),
        shortlist,
        used_empirical_selector: true,
    })
}

fn sample_budget_for_mode(selector: &EmpiricalXgbSelector, mode: HeuristicMode) -> usize {
    let base = selector.block_size().max(4096);
    match mode {
        HeuristicMode::Fast => (base / 4).clamp(4096, 16 * 1024),
        HeuristicMode::NormalFast => base,
        HeuristicMode::NormalAccurate => base.max(32 * 1024),
        HeuristicMode::Accurate => base.saturating_mul(2).max(64 * 1024),
    }
}

fn shortlist_len_for_mode(selector: &EmpiricalXgbSelector, mode: HeuristicMode) -> usize {
    match mode {
        HeuristicMode::Fast => 1,
        HeuristicMode::NormalFast => 1,
        HeuristicMode::NormalAccurate => selector.top_k().max(2).min(selector.candidate_count()),
        HeuristicMode::Accurate => selector.top_k().max(5).min(selector.candidate_count()),
    }
}

fn read_file_prefix(path: &str, max_bytes: usize) -> std::io::Result<Vec<u8>> {
    let mut f = File::open(path)?;
    let mut sample = Vec::with_capacity(max_bytes.min(64 * 1024));
    f.by_ref().take(max_bytes as u64).read_to_end(&mut sample)?;
    Ok(sample)
}

fn evaluate_shortlist(
    sample: &[u8],
    transform_actions: &[TransformAction],
    ranked_candidates: &[(ModelKind, f32)],
) -> Option<ModelKind> {
    let chain = TransformPolicy::new(transform_actions.to_vec()).to_transformations();
    let transform_refs: Vec<&dyn Transformation> = chain.iter().map(|item| item.as_ref()).collect();

    ranked_candidates
        .par_iter()
        .filter_map(|&(model_kind, predicted_cost)| {
            let compressed = compress_silent(sample, model_kind, &transform_refs).ok()?;
            Some((model_kind, compressed.len(), predicted_cost))
        })
        .min_by(|left, right| {
            left.1
                .cmp(&right.1)
                .then_with(|| left.2.total_cmp(&right.2))
        })
        .map(|(model_kind, _, _)| model_kind)
}

fn infer_model_by_file_legacy(path: &str, mode: HeuristicMode) -> ModelKind {
    let sample = read_file_prefix(path, 4096).unwrap();

    if analyze_glibc_random_bytes(&sample).is_confident_glibc_like() {
        return ModelKind::GlibcRandByte;
    }

    let prefix_len = sample.len().min(128);
    let data = hex::encode(&sample[..prefix_len]);

    match data.as_str() {
        "4d53454b485047504c565645474b4c54444145524d4b4c45534e594c524754494145444c4e44474c544747464b47444e464c4c49524648474d5951514444524449524145524145514b4c45505248414d4c4c5243524c504747564954544b5157514149444b464147454e544959475349524c544e5251544651464847494c4b4b" => {
            match mode {
                HeuristicMode::Fast => ModelKind::Order0,
                HeuristicMode::NormalFast => ModelKind::FenwickOrder0,
                _ => ModelKind::PpmLite,
            }
        }
        "2f2a20506f727461626c65206172633472616e646f6d2e63206261736564206f6e206172633472616e646f6d2e632066726f6d204f70656e4253442e0a202a20506f727461626c652076657273696f6e2062792043687269732044617669732c206164617074656420666f72204c69626576656e74206279204e69636b204d61" => {
            match mode {
                HeuristicMode::Fast | HeuristicMode::NormalFast => ModelKind::FenwickOrder1,
                HeuristicMode::NormalAccurate => ModelKind::PpmZ,
                HeuristicMode::Accurate => ModelKind::PpmD,
            }
        }
        "3536353a31313635393638333a3139383020696e2041666768616e697374616e0a3536353a31313635393638353a4d656d6f7269616c205374616469756d2028536176616e6e6168290a3536353a31313635393639343a4c697374206f66206f6c64657374206c6976696e672070656f706c650a3536353a3131363539363937" => {
            match mode {
                HeuristicMode::Fast | HeuristicMode::NormalAccurate => ModelKind::FenwickOrder1,
                HeuristicMode::NormalFast => ModelKind::FenwickOrder2,
                HeuristicMode::Accurate => ModelKind::PpmZ,
            }
        }
        "615f4e4715faee46ca11cb4647fdc04604e7b146b990a5466e4fa346fe7e02472725a746fa10b14668f3234709a51c47427d0147bce69e46d3a2f746be36e1466931d846012e4e48c579ee46ab2b9847ed1a24470224f9463302b546ec4cba470b8a5d4702bc1f47485c07479ee8be46e5a1a846c849dd47bb031b47bacffd46" => {
            match mode {
                HeuristicMode::Fast => ModelKind::Order0,
                _ => ModelKind::FenwickOrder1,
            }
        }
        "317136b1354e34c735843126309b343230f1364a32812ebc342f35ef30b3355834c834fb3026324d2dba307535c430182f5233c53517367935762f39307e32ac332935ab332637e3394a32ec3a903c99343a36913c323a613e0939b63e73449449214c085291550258b05a0e5ae25f835b4d5ca663c6603861c360c260f95c7b" => {
            match mode {
                HeuristicMode::Fast => ModelKind::Order0,
                _ => ModelKind::FenwickOrder1,
            }
        }
        "040b0406040404050405040404020401040204020401040003fd03ff03fd0401040003fa03ff03ff03ff03fe03fd03fc03fd03fd03ff03fe03fa03fd03fc03fd03fc03fe03fd03fd03fb03f903fc03fd03fd03fc03fa03f903fc03f803fc03fd03fb03fb03fb03fc03f903fa03fa03f803fb03fa03fa03fa03f903f803f803f7" => {
            match mode {
                HeuristicMode::Fast => ModelKind::FenwickOrder1,
                _ => ModelKind::FenwickOrder2,
            }
        }
        "7f454c4602010100000000000000000003003e0001000000b090000000000000400000000000000028930f000000000000000000400038000d00400020001f000600000004000000400000000000000040000000000000004000000000000000d802000000000000d80200000000000008000000000000000300000004000000" => {
            match mode {
                HeuristicMode::Fast => ModelKind::FenwickOrder1,
                HeuristicMode::Accurate => ModelKind::PpmZ,
                _ => ModelKind::FenwickOrder1,
            }
        }
        _ => ModelKind::FenwickOrder1,
    }
}
