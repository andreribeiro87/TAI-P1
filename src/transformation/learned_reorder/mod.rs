//! Learned Reorder transformation policy.
//!
//! This module selects transform chains for each block using a combination
//! of heuristic analysis and an optional trained MLP classifier.

mod chains;
mod compute;
mod detectors;
mod features;
mod inference;
mod policy;
mod weights;
pub use chains::{TransformAction, format_transform_actions, media_transform_chain_recipes};
pub use compute::{XGB_REORDER_INPUT_DIM, compute_xgb_reorder_features, extract_mlp_features};
pub use detectors::detect_reorder_domain;
pub use features::{BlockFeatures, BlockType};
pub use policy::TransformPolicy;

/// Number of features in the MLP input vector.
pub const REORDER_INPUT_DIM: usize = 38;

/// Select the transform chain for a block of data.
pub fn select_transformations(data: &[u8]) -> Vec<TransformAction> {
    select_transform_candidates(data, None)
        .into_iter()
        .next()
        .unwrap_or_default()
}

/// Select one or more transform-chain candidates for a block of data.
pub fn select_transform_candidates(
    data: &[u8],
    num_top: Option<usize>,
) -> Vec<Vec<TransformAction>> {
    let features = BlockFeatures::extract(data);
    TransformPolicy::select_candidates_from_data(data, &features, num_top)
        .into_iter()
        .map(|policy| policy.actions)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        compress::compress_silent, decompress::decompress_silent, model::ModelKind,
        transformation::Transformation,
    };
    use log::debug;
    use std::{fs, path::PathBuf};

    fn fixture_path(relative: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(relative)
    }

    #[test]
    fn test_feature_extraction_text() {
        let text = b"Hello, world! This is a test of the text classification.";
        let features = BlockFeatures::extract(text);

        assert!(features.text_ratio > 0.9);
        assert_eq!(features.block_type, BlockType::Text);
    }

    #[test]
    fn test_feature_extraction_binary() {
        let binary: Vec<u8> = (0..=255).filter(|&b| b < 32 || b >= 127).collect();
        let features = BlockFeatures::extract(&binary);

        assert!(features.text_ratio < 0.1);
    }

    #[test]
    fn test_feature_extraction_repetitive() {
        let repetitive: Vec<u8> = b"ab".iter().copied().cycle().take(1024).collect();
        let features = BlockFeatures::extract(&repetitive);

        assert!(features.repetition_ratio > 0.5);
        assert_eq!(features.block_type, BlockType::Repetitive);
    }

    #[test]
    fn test_entropy_calculation() {
        let uniform: Vec<u8> = vec![0; 100];
        let uniform_entropy = BlockFeatures::compute_entropy(&uniform);
        assert!(uniform_entropy < 0.01);

        let random: Vec<u8> = (0..=255).cycle().take(256).collect();
        let random_entropy = BlockFeatures::compute_entropy(&random);
        assert!(random_entropy > 7.0);
    }

    #[test]
    fn test_policy_selection_text() {
        let text = b"the quick brown fox jumps over the lazy dog. ".repeat(10);
        let features = BlockFeatures::extract(&text);
        let policy = TransformPolicy::select(&features);

        assert!(policy.actions.contains(&TransformAction::Bwt));
        assert!(policy.actions.contains(&TransformAction::Mtf));
    }

    #[test]
    fn test_policy_selection_repetitive() {
        let repetitive: Vec<u8> = b"ab".iter().copied().cycle().take(1024).collect();
        let features = BlockFeatures::extract(&repetitive);
        let policy = TransformPolicy::select(&features);

        assert!(policy.actions.contains(&TransformAction::Bwt));
        assert!(policy.actions.contains(&TransformAction::Mtf));
        assert!(policy.actions.contains(&TransformAction::Rle));
        assert!(!policy.actions.contains(&TransformAction::Repair));
    }

    #[test]
    fn test_to_transformations() {
        let policy = TransformPolicy::new(vec![
            TransformAction::Bwt,
            TransformAction::Mtf,
            TransformAction::Rle,
        ]);

        let transforms = policy.to_transformations();
        assert_eq!(transforms.len(), 3);
    }

    #[test]
    fn test_policy_selection_image_like() {
        let image_like: Vec<u8> = (0u8..128)
            .flat_map(|value| [value, value.wrapping_mul(2), 255u8.wrapping_sub(value)])
            .collect();
        let actions = select_transformations(&image_like);
        assert!(
            actions.contains(&TransformAction::ColorYCoCg)
                || actions.contains(&TransformAction::RowPredictor)
        );
    }

    #[test]
    fn test_detect_reorder_domain_text_binary() {
        use super::weights::ReorderDomain;
        let text = b"the quick brown fox jumps over the lazy dog";
        assert_eq!(detect_reorder_domain(text), ReorderDomain::TextBinary);
    }

    #[test]
    fn test_detect_reorder_domain_media_signature() {
        use super::weights::ReorderDomain;
        let mut wav_like = b"RIFF".to_vec();
        wav_like.extend_from_slice(&[0, 0, 0, 0]);
        wav_like.extend_from_slice(b"WAVE");
        wav_like.extend(std::iter::repeat_n(0u8, 64));
        assert_eq!(detect_reorder_domain(&wav_like), ReorderDomain::Media);
    }

    #[test]
    fn test_precompressed_media_bypass_does_not_match_bmp() {
        use super::detectors::looks_like_precompressed_media_container;
        let mut bmp_like = b"BM".to_vec();
        bmp_like.extend(std::iter::repeat_n(0u8, 64));
        assert!(!looks_like_precompressed_media_container(&bmp_like));
    }

    #[test]
    fn test_select_transformations_png_signature_uses_identity() {
        let mut png_like = b"\x89PNG\r\n\x1a\n".to_vec();
        png_like.extend_from_slice(&[0, 0, 0, 13]);
        png_like.extend_from_slice(b"IHDR");
        png_like.extend(std::iter::repeat_n(0u8, 64));

        assert!(select_transformations(&png_like).is_empty());
    }

    #[test]
    fn test_select_transformations_webp_signature_uses_identity() {
        let mut webp_like = b"RIFF".to_vec();
        webp_like.extend_from_slice(&[0, 0, 0, 0]);
        webp_like.extend_from_slice(b"WEBP");
        webp_like.extend(std::iter::repeat_n(0u8, 64));

        assert!(select_transformations(&webp_like).is_empty());
    }

    #[test]
    fn test_detect_reorder_domain_stereo_audio_like() {
        use super::weights::ReorderDomain;
        let audio_like: Vec<u8> = (0i16..128)
            .flat_map(|sample| {
                let left = sample.wrapping_mul(4).to_le_bytes();
                let right = sample.wrapping_mul(4).wrapping_add(1).to_le_bytes();
                [left[0], left[1], right[0], right[1]]
            })
            .collect();
        assert_eq!(detect_reorder_domain(&audio_like), ReorderDomain::Media);
    }

    #[test]
    #[ignore = "smoke test against real text and media corpus inputs"]
    fn smoke_two_head_routing_roundtrip_real_inputs() {
        use super::weights::ReorderDomain;
        let text_path = fixture_path("train-data/dickens");
        let media_path = fixture_path("train-data-images/images/kodak/24.png");

        let text = fs::read(&text_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", text_path.display()));
        let media = fs::read(&media_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", media_path.display()));

        let text_features = BlockFeatures::extract(&text);
        let media_features = BlockFeatures::extract(&media);

        assert_eq!(detect_reorder_domain(&text), ReorderDomain::TextBinary);
        assert_eq!(detect_reorder_domain(&media), ReorderDomain::Media);

        let text_policy = TransformPolicy::select_from_data(&text, &text_features);
        let media_policy = TransformPolicy::select_from_data(&media, &media_features);

        debug!("text sample: {}", text_path.display());
        debug!("text actions: {:?}", text_policy.actions);
        debug!("media sample: {}", media_path.display());
        debug!("media actions: {:?}", media_policy.actions);

        for (label, data, actions) in [
            ("text", text.as_slice(), text_policy.actions.as_slice()),
            ("media", media.as_slice(), media_policy.actions.as_slice()),
        ] {
            let policy = TransformPolicy::new(actions.to_vec());
            let boxed = policy.to_transformations();
            let refs: Vec<&dyn Transformation> = boxed.iter().map(|t| t.as_ref()).collect();
            let compressed = compress_silent(data, ModelKind::Order0Adaptive, &refs)
                .unwrap_or_else(|e| panic!("{label} compression failed: {e}"));
            let decompressed = decompress_silent(&compressed)
                .unwrap_or_else(|e| panic!("{label} decompression failed: {e}"));
            assert_eq!(decompressed, data, "{label} roundtrip mismatch");
        }
    }
}
