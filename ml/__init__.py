"""NEXUS-COMPRESS ML Training Infrastructure.

This package provides the machine learning components for the
NEXUS-COMPRESS lossless compression system:

- Neural Models: Mamba3 (arXiv:2603.15569v1), RWKV, Gated MLP Mixer, Neural APM
- Classical ML: KNN with VP-tree, Mondrian Forest
- Training: MAML meta-learning, XGBoost meta-selector
- Feature Extraction: Block and position-level features
- Weight Export: Rust-compatible weight serialization

Mamba-3 Architecture (arXiv:2603.15569v1):
- New recurrence: h_t = α_t * h_{t-1} + γ_t * B_t * x_t
- Data-dependent state-transition α_t (controls memory horizon)
- Rotary encoding integrated into SSM
- Llama-style alternating Mamba-3 / SwiGLU blocks

Usage:
    from ml import (
        Mamba3Tiny,
        RWKVTiny,
        GatedMLPMixer,
        NeuralAPM,
        KNNBytePredictor,
        MondrianForest,
        MAMLTrainer,
        RotaryEncoding,
        SwiGLU,
    )
"""

from ml.features import (
    BlockType,
    FeatureVectorBuilder,
    PositionalEncoding,
    build_feature_vector,
    classify_block_type,
    compute_entropy,
    compute_histogram,
    compute_histogram_variance,
    compute_repetition_ratio,
    compute_run_density,
    compute_text_ratio,
    estimate_bwt_benefit,
    extract_features,
    extract_features_batch,
    features_to_vector,
    optimal_transforms_for_block,
)

from ml.knn import (
    BatchKNNBytePredictor,
    KNNBytePredictor,
    VPTree,
    compute_cross_entropy_loss,
)

from ml.maml import (
    MAMLCheckpoint,
    MAMLConfig,
    MAMLTrainer,
    MetaDatasetConfig,
    CompressionLoss,
    create_meta_episode,
    load_meta_episodes,
    train_maml_for_compression,
)

from ml.models import (
    CompressionModelEnsemble,
    GatedMLPMixer,
    LearnedReorderMLP,
    Mamba3Block,
    Mamba3Tiny,
    NeuralAPM,
    RotaryEncoding,
    RWKVChannelMixing,
    RWKVLayer,
    RWKVTimeMixing,
    RWKVTiny,
    SwiGLU,
)

from ml.mondrian_forest import (
    MondrianForest,
    MondrianForestClassifier,
    MondrianTree,
    RegimeType,
    classify_regime,
    label_to_regime,
    regime_to_label,
)

__all__ = [
    # Features
    "BlockType",
    "FeatureVectorBuilder",
    "PositionalEncoding",
    "build_feature_vector",
    "classify_block_type",
    "compute_entropy",
    "compute_histogram",
    "compute_histogram_variance",
    "compute_repetition_ratio",
    "compute_run_density",
    "compute_text_ratio",
    "estimate_bwt_benefit",
    "extract_features",
    "extract_features_batch",
    "features_to_vector",
    "optimal_transforms_for_block",
    # KNN
    "BatchKNNBytePredictor",
    "KNNBytePredictor",
    "VPTree",
    "compute_cross_entropy_loss",
    # MAML
    "MAMLCheckpoint",
    "MAMLConfig",
    "MAMLTrainer",
    "MetaDatasetConfig",
    "CompressionLoss",
    "create_meta_episode",
    "load_meta_episodes",
    "train_maml_for_compression",
    # Models
    "CompressionModelEnsemble",
    "GatedMLPMixer",
    "LearnedReorderMLP",
    "Mamba3Block",
    "Mamba3Tiny",
    "NeuralAPM",
    "RotaryEncoding",
    "RWKVChannelMixing",
    "RWKVLayer",
    "RWKVTimeMixing",
    "RWKVTiny",
    "SwiGLU",
    # Mondrian Forest
    "MondrianForest",
    "MondrianForestClassifier",
    "MondrianTree",
    "RegimeType",
    "classify_regime",
    "label_to_regime",
    "regime_to_label",
]

__version__ = "0.1.0"
