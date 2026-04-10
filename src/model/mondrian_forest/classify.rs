use super::types::RegimeType;

pub fn classify_regime(
    entropy: f32,
    text_ratio: f32,
    _run_density: f32,
    unique_ratio: f32,
) -> RegimeType {
    let entropy_ratio = entropy / 8.0f32;

    if entropy_ratio > 0.95 && unique_ratio > 0.9 {
        return RegimeType::Compressed;
    }

    if text_ratio > 0.8 {
        return RegimeType::Text;
    }

    if text_ratio < 0.2 && entropy_ratio < 0.7 {
        return RegimeType::StructuredBinary;
    }

    RegimeType::Binary
}
