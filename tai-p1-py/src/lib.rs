//! Python bindings for TAI-P1 transforms, features, and empirical model evaluation.

use std::time::Instant;

use pyo3::prelude::*;
use pyo3::types::PyBytes;

use tai_p1::{
    compress::compress_silent,
    decompress::decompress_silent,
    model::ModelKind,
    transformation::{
        Transformation, TransformationKind, apply_forward_chain,
        bcj::BcjX86Transformation,
        bwt::BwtM03Transformation,
        byte_plane::BytePlaneTransform,
        color::ColorTransform,
        delta::DeltaTransformation,
        image_native::ImageNativeStillTransform,
        inverse_by_kind,
        learned_reorder::{
            BlockFeatures, BlockType, TransformAction, extract_mlp_features,
            compute_xgb_reorder_features, select_transformations,
        },
        mtf::MtfTransformation,
        predictor::RowPredictorTransformation,
        repair::RepairTransformation,
        rle::RleTransformation,
        stereo::StereoMidSideTransform,
        wavelet::Wavelet53Transformation,
        wfc::WfcTransformation,
    },
};

#[pyclass(from_py_object)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyTransformKind {
    BwtM03 = 0,
    Mtf = 1,
    Rle = 2,
    DeltaFirstOrder = 3,
    DeltaSecondOrder = 4,
    DeltaXor = 5,
    Repair = 6,
    Wfc = 7,
    ColorYCoCg = 8,
    RowPredictor = 9,
    BytePlane = 10,
    StereoMidSide = 11,
    Wavelet53 = 12,
    ImageNativeStill = 13,
    BcjX86 = 14,
}

impl From<PyTransformKind> for TransformationKind {
    fn from(kind: PyTransformKind) -> Self {
        match kind {
            PyTransformKind::BwtM03 => TransformationKind::BwtM03,
            PyTransformKind::Mtf => TransformationKind::Mtf,
            PyTransformKind::Rle => TransformationKind::Rle,
            PyTransformKind::DeltaFirstOrder => TransformationKind::DeltaFirstOrder,
            PyTransformKind::DeltaSecondOrder => TransformationKind::DeltaSecondOrder,
            PyTransformKind::DeltaXor => TransformationKind::DeltaXor,
            PyTransformKind::Repair => TransformationKind::Repair,
            PyTransformKind::Wfc => TransformationKind::Wfc,
            PyTransformKind::ColorYCoCg => TransformationKind::ColorYCoCg,
            PyTransformKind::RowPredictor => TransformationKind::RowPredictor,
            PyTransformKind::BytePlane => TransformationKind::BytePlane,
            PyTransformKind::StereoMidSide => TransformationKind::StereoMidSide,
            PyTransformKind::Wavelet53 => TransformationKind::Wavelet53,
            PyTransformKind::ImageNativeStill => TransformationKind::ImageNativeStill,
            PyTransformKind::BcjX86 => TransformationKind::BcjX86,
        }
    }
}

impl From<TransformationKind> for PyTransformKind {
    fn from(kind: TransformationKind) -> Self {
        match kind {
            TransformationKind::BwtM03 => PyTransformKind::BwtM03,
            TransformationKind::Mtf => PyTransformKind::Mtf,
            TransformationKind::Rle => PyTransformKind::Rle,
            TransformationKind::DeltaFirstOrder => PyTransformKind::DeltaFirstOrder,
            TransformationKind::DeltaSecondOrder => PyTransformKind::DeltaSecondOrder,
            TransformationKind::DeltaXor => PyTransformKind::DeltaXor,
            TransformationKind::Repair => PyTransformKind::Repair,
            TransformationKind::Wfc => PyTransformKind::Wfc,
            TransformationKind::ColorYCoCg => PyTransformKind::ColorYCoCg,
            TransformationKind::RowPredictor => PyTransformKind::RowPredictor,
            TransformationKind::BytePlane => PyTransformKind::BytePlane,
            TransformationKind::StereoMidSide => PyTransformKind::StereoMidSide,
            TransformationKind::Wavelet53 => PyTransformKind::Wavelet53,
            TransformationKind::ImageNativeStill => PyTransformKind::ImageNativeStill,
            TransformationKind::BcjX86 => PyTransformKind::BcjX86,
        }
    }
}

#[pyclass(from_py_object)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyBlockType {
    Text = 0,
    Binary = 1,
    Mixed = 2,
    Numerical = 3,
    Repetitive = 4,
}

impl From<BlockType> for PyBlockType {
    fn from(value: BlockType) -> Self {
        match value {
            BlockType::Text => PyBlockType::Text,
            BlockType::Binary => PyBlockType::Binary,
            BlockType::Mixed => PyBlockType::Mixed,
            BlockType::Numerical => PyBlockType::Numerical,
            BlockType::Repetitive => PyBlockType::Repetitive,
        }
    }
}

#[pyclass(from_py_object)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyModelKind {
    Order0 = 0,
    Order1 = 1,
    Order2 = 2,
    Order3 = 3,
    Order0Adaptive = 4,
    PpmLite = 5,
    PpmZ = 6,
    FenwickOrder0 = 7,
    FenwickOrder1 = 8,
    FenwickOrder2 = 9,
    PpmD = 10,
    PpmStar = 11,
    Lz77 = 12,
    Lz78 = 13,
    CMix = 15,
    FxCmix = 16,
    GlibcRandByte = 18,
}

impl From<PyModelKind> for ModelKind {
    fn from(kind: PyModelKind) -> Self {
        match kind {
            PyModelKind::Order0 => ModelKind::Order0,
            PyModelKind::Order1 => ModelKind::Order1,
            PyModelKind::Order2 => ModelKind::Order2,
            PyModelKind::Order3 => ModelKind::Order3,
            PyModelKind::Order0Adaptive => ModelKind::Order0Adaptive,
            PyModelKind::PpmLite => ModelKind::PpmLite,
            PyModelKind::PpmZ => ModelKind::PpmZ,
            PyModelKind::FenwickOrder0 => ModelKind::FenwickOrder0,
            PyModelKind::FenwickOrder1 => ModelKind::FenwickOrder1,
            PyModelKind::FenwickOrder2 => ModelKind::FenwickOrder2,
            PyModelKind::PpmD => ModelKind::PpmD,
            PyModelKind::PpmStar => ModelKind::PpmStar,
            PyModelKind::Lz77 => ModelKind::Lz77,
            PyModelKind::Lz78 => ModelKind::Lz78,
            PyModelKind::CMix => ModelKind::CMix,
            PyModelKind::FxCmix => ModelKind::FxCmix,
            PyModelKind::GlibcRandByte => ModelKind::GlibcRandByte,
        }
    }
}

fn build_transform(kind: PyTransformKind) -> Box<dyn Transformation> {
    match kind {
        PyTransformKind::BcjX86 => Box::new(BcjX86Transformation {}),
        PyTransformKind::BwtM03 => Box::new(BwtM03Transformation {}),
        PyTransformKind::Mtf => Box::new(MtfTransformation {}),
        PyTransformKind::Rle => Box::new(RleTransformation {}),
        PyTransformKind::DeltaFirstOrder => Box::new(DeltaTransformation::first_order()),
        PyTransformKind::DeltaSecondOrder => Box::new(DeltaTransformation::second_order()),
        PyTransformKind::DeltaXor => Box::new(DeltaTransformation::xor()),
        PyTransformKind::Repair => Box::new(RepairTransformation {}),
        PyTransformKind::Wfc => Box::new(WfcTransformation {}),
        PyTransformKind::ColorYCoCg => Box::new(ColorTransform {}),
        PyTransformKind::RowPredictor => Box::new(RowPredictorTransformation {}),
        PyTransformKind::BytePlane => Box::new(BytePlaneTransform {}),
        PyTransformKind::StereoMidSide => Box::new(StereoMidSideTransform {}),
        PyTransformKind::Wavelet53 => Box::new(Wavelet53Transformation {}),
        PyTransformKind::ImageNativeStill => Box::new(ImageNativeStillTransform {}),
    }
}

fn build_transforms(kinds: &[PyTransformKind]) -> Vec<Box<dyn Transformation>> {
    kinds.iter().copied().map(build_transform).collect()
}

fn transform_action_to_py_kind(action: TransformAction) -> PyTransformKind {
    match action {
        TransformAction::BcjX86 => PyTransformKind::BcjX86,
        TransformAction::Bwt => PyTransformKind::BwtM03,
        TransformAction::Mtf => PyTransformKind::Mtf,
        TransformAction::Wfc => PyTransformKind::Wfc,
        TransformAction::Rle => PyTransformKind::Rle,
        TransformAction::DeltaFirstOrder => PyTransformKind::DeltaFirstOrder,
        TransformAction::DeltaSecondOrder => PyTransformKind::DeltaSecondOrder,
        TransformAction::DeltaXor => PyTransformKind::DeltaXor,
        TransformAction::Repair => PyTransformKind::Repair,
        TransformAction::ColorYCoCg => PyTransformKind::ColorYCoCg,
        TransformAction::RowPredictor => PyTransformKind::RowPredictor,
        TransformAction::BytePlane => PyTransformKind::BytePlane,
        TransformAction::StereoMidSide => PyTransformKind::StereoMidSide,
        TransformAction::Wavelet53 => PyTransformKind::Wavelet53,
    }
}

fn compute_entropy_impl(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }

    let mut hist = [0usize; 256];
    for &b in data {
        hist[b as usize] += 1;
    }

    let len = data.len() as f64;
    let mut entropy = 0.0;

    for &count in &hist {
        if count > 0 {
            let p = count as f64 / len;
            entropy -= p * p.log2();
        }
    }

    entropy
}

fn compute_run_density_impl(data: &[u8]) -> f64 {
    if data.len() < 2 {
        return 0.0;
    }

    let mut runs = 1usize;
    for i in 1..data.len() {
        if data[i] != data[i - 1] {
            runs += 1;
        }
    }

    1.0 - (runs as f64 / data.len() as f64)
}

fn compute_zero_density_impl(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }

    let zeros = data.iter().filter(|&&b| b == 0).count();
    zeros as f64 / data.len() as f64
}

fn compute_text_ratio_impl(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }

    let text_chars = data
        .iter()
        .filter(|&&b| (32..127).contains(&b) || b == 10 || b == 9 || b == 13)
        .count();

    text_chars as f64 / data.len() as f64
}

fn compute_histogram_variance_impl(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }

    let mut hist = [0i64; 256];
    for &b in data {
        hist[b as usize] += 1;
    }

    let mean = data.len() as f64 / 256.0;
    hist.iter().map(|&c| (c as f64 - mean).powi(2)).sum::<f64>() / 256.0
}

#[pyclass]
pub struct TransformResult {
    #[pyo3(get)]
    pub data: Py<PyBytes>,
    #[pyo3(get)]
    pub metadata: Py<PyBytes>,
    #[pyo3(get)]
    pub kind: PyTransformKind,
}

#[pyclass]
pub struct BlockFeatureSummary {
    #[pyo3(get)]
    pub entropy: f64,
    #[pyo3(get)]
    pub histogram_variance: f64,
    #[pyo3(get)]
    pub run_density: f64,
    #[pyo3(get)]
    pub zero_density: f64,
    #[pyo3(get)]
    pub bwt_benefit_estimate: f64,
    #[pyo3(get)]
    pub text_ratio: f64,
    #[pyo3(get)]
    pub repetition_ratio: f64,
    #[pyo3(get)]
    pub block_type: PyBlockType,
}

impl From<BlockFeatures> for BlockFeatureSummary {
    fn from(value: BlockFeatures) -> Self {
        Self {
            entropy: value.entropy,
            histogram_variance: value.histogram_variance,
            run_density: value.run_density,
            zero_density: value.zero_density,
            bwt_benefit_estimate: value.bwt_benefit_estimate,
            text_ratio: value.text_ratio,
            repetition_ratio: value.repetition_ratio,
            block_type: value.block_type.into(),
        }
    }
}

#[pyclass]
pub struct TransformChainProfile {
    #[pyo3(get)]
    pub transform_kinds: Vec<PyTransformKind>,
    #[pyo3(get)]
    pub original_size: usize,
    #[pyo3(get)]
    pub transformed_size: usize,
    #[pyo3(get)]
    pub metadata_size: usize,
    #[pyo3(get)]
    pub original_entropy: f64,
    #[pyo3(get)]
    pub transformed_entropy: f64,
    #[pyo3(get)]
    pub original_run_density: f64,
    #[pyo3(get)]
    pub transformed_run_density: f64,
    #[pyo3(get)]
    pub original_zero_density: f64,
    #[pyo3(get)]
    pub transformed_zero_density: f64,
    #[pyo3(get)]
    pub original_histogram_variance: f64,
    #[pyo3(get)]
    pub transformed_histogram_variance: f64,
    #[pyo3(get)]
    pub roundtrip_ok: bool,
    #[pyo3(get)]
    pub error: Option<String>,
}

#[pymethods]
impl TransformChainProfile {
    pub fn size_ratio(&self) -> f64 {
        if self.original_size == 0 {
            return 0.0;
        }
        self.transformed_size as f64 / self.original_size as f64
    }

    pub fn total_size(&self) -> usize {
        self.transformed_size + self.metadata_size
    }

    pub fn entropy_delta(&self) -> f64 {
        self.transformed_entropy - self.original_entropy
    }
}

#[pyclass]
pub struct ModelEvaluationResult {
    #[pyo3(get)]
    pub model_kind: PyModelKind,
    #[pyo3(get)]
    pub transform_kinds: Vec<PyTransformKind>,
    #[pyo3(get)]
    pub original_size: usize,
    #[pyo3(get)]
    pub compressed_size: usize,
    #[pyo3(get)]
    pub ratio: f64,
    #[pyo3(get)]
    pub bits_per_byte: f64,
    #[pyo3(get)]
    pub compression_time_ms: f64,
    #[pyo3(get)]
    pub decompression_time_ms: f64,
    #[pyo3(get)]
    pub lossless: bool,
    #[pyo3(get)]
    pub error: Option<String>,
}

#[pymethods]
impl ModelEvaluationResult {
    pub fn total_time_ms(&self) -> f64 {
        self.compression_time_ms + self.decompression_time_ms
    }
}

#[pymethods]
impl TransformResult {
    pub fn data_size(&self, py: Python<'_>) -> usize {
        self.data.as_bytes(py).len()
    }

    pub fn metadata_size(&self, py: Python<'_>) -> usize {
        self.metadata.as_bytes(py).len()
    }
}

#[pyclass]
pub struct TransformChainResult {
    #[pyo3(get)]
    pub data: Py<PyBytes>,
    #[pyo3(get)]
    pub transform_kinds: Vec<PyTransformKind>,
    #[pyo3(get)]
    pub metadata_sizes: Vec<usize>,
}

#[pymethods]
impl TransformChainResult {
    pub fn data_size(&self, py: Python<'_>) -> usize {
        self.data.as_bytes(py).len()
    }

    pub fn num_transforms(&self) -> usize {
        self.transform_kinds.len()
    }
}

#[pyclass]
pub struct TransformPipeline {
    transforms: Vec<Box<dyn Transformation>>,
}

#[pymethods]
impl TransformPipeline {
    #[new]
    #[pyo3(signature = (kinds=None))]
    pub fn new(kinds: Option<Vec<PyTransformKind>>) -> Self {
        let kinds = kinds.unwrap_or_default();
        let transforms = build_transforms(&kinds);

        TransformPipeline { transforms }
    }

    pub fn transform<'py>(&self, py: Python<'py>, data: &[u8]) -> TransformChainResult {
        let refs: Vec<&dyn Transformation> = self.transforms.iter().map(|t| t.as_ref()).collect();
        let (result, steps) = apply_forward_chain(data, &refs);

        let py_bytes = PyBytes::new(py, result.as_ref());
        let kinds: Vec<PyTransformKind> = steps.iter().map(|(k, _)| (*k).into()).collect();
        let metadata_sizes: Vec<usize> = steps.iter().map(|(_, m)| m.len()).collect();

        TransformChainResult {
            data: py_bytes.into(),
            transform_kinds: kinds,
            metadata_sizes,
        }
    }
}

#[pyfunction]
pub fn apply_transforms<'py>(
    py: Python<'py>,
    data: &[u8],
    kinds: Vec<PyTransformKind>,
) -> TransformChainResult {
    let pipeline = TransformPipeline::new(Some(kinds));
    pipeline.transform(py, data)
}

#[pyfunction]
pub fn select_transform_chain<'py>(py: Python<'py>, data: &[u8]) -> TransformChainResult {
    let selected_kinds: Vec<PyTransformKind> = select_transformations(data)
        .into_iter()
        .map(transform_action_to_py_kind)
        .collect();
    let transforms = build_transforms(&selected_kinds);
    let refs: Vec<&dyn Transformation> = transforms.iter().map(|t| t.as_ref()).collect();
    let (result, steps) = apply_forward_chain(data, &refs);

    let py_bytes = PyBytes::new(py, result.as_ref());
    let kinds: Vec<PyTransformKind> = steps.iter().map(|(kind, _)| (*kind).into()).collect();
    let metadata_sizes: Vec<usize> = steps.iter().map(|(_, metadata)| metadata.len()).collect();

    TransformChainResult {
        data: py_bytes.into(),
        transform_kinds: kinds,
        metadata_sizes,
    }
}

#[pyfunction]
pub fn apply_single_transform<'py>(
    py: Python<'py>,
    data: &[u8],
    kind: PyTransformKind,
) -> TransformResult {
    let transform = build_transform(kind);

    let (opt_data, metadata) = transform.transform(data);
    let result_data = opt_data.unwrap_or_else(|| data.to_vec());

    TransformResult {
        data: PyBytes::new(py, &result_data).into(),
        metadata: PyBytes::new(py, &metadata).into(),
        kind: kind.into(),
    }
}

#[pyfunction]
pub fn inverse_transform<'py>(
    py: Python<'py>,
    data: &[u8],
    kind: PyTransformKind,
    metadata: &[u8],
) -> PyResult<Py<PyBytes>> {
    let rust_kind: TransformationKind = kind.into();
    match inverse_by_kind(rust_kind, data.to_vec(), metadata) {
        Ok(result) => Ok(PyBytes::new(py, &result).into()),
        Err(e) => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            e.to_string(),
        )),
    }
}

#[pyfunction]
pub fn bwt_transform<'py>(py: Python<'py>, data: &[u8]) -> TransformResult {
    apply_single_transform(py, data, PyTransformKind::BwtM03)
}

#[pyfunction]
pub fn bcj_x86_transform<'py>(py: Python<'py>, data: &[u8]) -> TransformResult {
    apply_single_transform(py, data, PyTransformKind::BcjX86)
}

#[pyfunction]
pub fn mtf_transform<'py>(py: Python<'py>, data: &[u8]) -> TransformResult {
    apply_single_transform(py, data, PyTransformKind::Mtf)
}

#[pyfunction]
pub fn wfc_transform<'py>(py: Python<'py>, data: &[u8]) -> TransformResult {
    apply_single_transform(py, data, PyTransformKind::Wfc)
}

#[pyfunction]
pub fn rle_transform<'py>(py: Python<'py>, data: &[u8]) -> TransformResult {
    apply_single_transform(py, data, PyTransformKind::Rle)
}

#[pyfunction]
pub fn delta_first_order_transform<'py>(py: Python<'py>, data: &[u8]) -> TransformResult {
    apply_single_transform(py, data, PyTransformKind::DeltaFirstOrder)
}

#[pyfunction]
pub fn delta_second_order_transform<'py>(py: Python<'py>, data: &[u8]) -> TransformResult {
    apply_single_transform(py, data, PyTransformKind::DeltaSecondOrder)
}

#[pyfunction]
pub fn delta_xor_transform<'py>(py: Python<'py>, data: &[u8]) -> TransformResult {
    apply_single_transform(py, data, PyTransformKind::DeltaXor)
}

#[pyfunction]
pub fn repair_transform<'py>(py: Python<'py>, data: &[u8]) -> TransformResult {
    apply_single_transform(py, data, PyTransformKind::Repair)
}

#[pyfunction]
pub fn color_ycocg_transform<'py>(py: Python<'py>, data: &[u8]) -> TransformResult {
    apply_single_transform(py, data, PyTransformKind::ColorYCoCg)
}

#[pyfunction]
pub fn row_predictor_transform<'py>(py: Python<'py>, data: &[u8]) -> TransformResult {
    apply_single_transform(py, data, PyTransformKind::RowPredictor)
}

#[pyfunction]
pub fn byte_plane_transform<'py>(py: Python<'py>, data: &[u8]) -> TransformResult {
    apply_single_transform(py, data, PyTransformKind::BytePlane)
}

#[pyfunction]
pub fn stereo_mid_side_transform<'py>(py: Python<'py>, data: &[u8]) -> TransformResult {
    apply_single_transform(py, data, PyTransformKind::StereoMidSide)
}

#[pyfunction]
pub fn wavelet53_transform<'py>(py: Python<'py>, data: &[u8]) -> TransformResult {
    apply_single_transform(py, data, PyTransformKind::Wavelet53)
}

#[pyfunction]
pub fn compute_block_features(data: &[u8]) -> BlockFeatureSummary {
    BlockFeatures::extract(data).into()
}

#[pyfunction]
pub fn compute_mlp_features(data: &[u8]) -> Vec<f32> {
    extract_mlp_features(data).to_vec()
}

#[pyfunction]
pub fn compute_xgb_reorder_features_py(data: &[u8]) -> Vec<f32> {
    compute_xgb_reorder_features(data).to_vec()
}

#[pyfunction]
#[pyo3(signature = (data, kinds, verify_roundtrip=true))]
pub fn profile_transform_chain(
    data: &[u8],
    kinds: Vec<PyTransformKind>,
    verify_roundtrip: bool,
) -> TransformChainProfile {
    let original_size = data.len();
    let original_entropy = compute_entropy_impl(data);
    let original_run_density = compute_run_density_impl(data);
    let original_zero_density = compute_zero_density_impl(data);
    let original_histogram_variance = compute_histogram_variance_impl(data);

    let transforms = build_transforms(&kinds);
    let refs: Vec<&dyn Transformation> = transforms.iter().map(|t| t.as_ref()).collect();
    let (transformed_cow, steps) = apply_forward_chain(data, &refs);
    let transformed = transformed_cow.into_owned();

    let metadata_size = steps.iter().map(|(_, metadata)| metadata.len()).sum();
    let transformed_entropy = compute_entropy_impl(&transformed);
    let transformed_run_density = compute_run_density_impl(&transformed);
    let transformed_zero_density = compute_zero_density_impl(&transformed);
    let transformed_histogram_variance = compute_histogram_variance_impl(&transformed);

    let mut roundtrip_ok = true;
    let mut error = None;

    if verify_roundtrip {
        let mut recovered = transformed.clone();
        for (kind, metadata) in steps.iter().rev() {
            let current = std::mem::take(&mut recovered);
            match inverse_by_kind(*kind, current, metadata) {
                Ok(next) => recovered = next,
                Err(err) => {
                    roundtrip_ok = false;
                    error = Some(err.to_string());
                    break;
                }
            }
        }

        if roundtrip_ok && recovered != data {
            roundtrip_ok = false;
            error = Some("roundtrip mismatch".to_string());
        }
    }

    TransformChainProfile {
        transform_kinds: kinds,
        original_size,
        transformed_size: transformed.len(),
        metadata_size,
        original_entropy,
        transformed_entropy,
        original_run_density,
        transformed_run_density,
        original_zero_density,
        transformed_zero_density,
        original_histogram_variance,
        transformed_histogram_variance,
        roundtrip_ok,
        error,
    }
}

fn evaluate_model_candidate(
    data: &[u8],
    model_kind: PyModelKind,
    transform_kinds: &[PyTransformKind],
    transform_refs: &[&dyn Transformation],
    verify_roundtrip: bool,
) -> ModelEvaluationResult {
    let original_size = data.len();
    let start = Instant::now();
    let compression = compress_silent(data, model_kind.into(), transform_refs);
    let compression_time_ms = start.elapsed().as_secs_f64() * 1000.0;

    match compression {
        Ok(compressed) => {
            let compressed_size = compressed.len();
            let ratio = if compressed_size == 0 {
                0.0
            } else {
                original_size as f64 / compressed_size as f64
            };
            let bits_per_byte = if original_size == 0 {
                0.0
            } else {
                8.0 * compressed_size as f64 / original_size as f64
            };

            let mut decompression_time_ms = 0.0;
            let mut lossless = true;
            let mut error = None;

            if verify_roundtrip {
                let start = Instant::now();
                match decompress_silent(&compressed) {
                    Ok(recovered) => {
                        decompression_time_ms = start.elapsed().as_secs_f64() * 1000.0;
                        if recovered != data {
                            lossless = false;
                            error = Some("roundtrip mismatch".to_string());
                        }
                    }
                    Err(err) => {
                        decompression_time_ms = start.elapsed().as_secs_f64() * 1000.0;
                        lossless = false;
                        error = Some(err.to_string());
                    }
                }
            }

            ModelEvaluationResult {
                model_kind,
                transform_kinds: transform_kinds.to_vec(),
                original_size,
                compressed_size,
                ratio,
                bits_per_byte,
                compression_time_ms,
                decompression_time_ms,
                lossless,
                error,
            }
        }
        Err(err) => ModelEvaluationResult {
            model_kind,
            transform_kinds: transform_kinds.to_vec(),
            original_size,
            compressed_size: 0,
            ratio: 0.0,
            bits_per_byte: f64::INFINITY,
            compression_time_ms,
            decompression_time_ms: 0.0,
            lossless: false,
            error: Some(err.to_string()),
        },
    }
}

#[pyfunction]
#[pyo3(signature = (data, model_kind, transform_kinds=None, verify_roundtrip=true))]
pub fn evaluate_model(
    data: &[u8],
    model_kind: PyModelKind,
    transform_kinds: Option<Vec<PyTransformKind>>,
    verify_roundtrip: bool,
) -> ModelEvaluationResult {
    let transform_kinds = transform_kinds.unwrap_or_default();
    let transforms = build_transforms(&transform_kinds);
    let refs: Vec<&dyn Transformation> = transforms.iter().map(|t| t.as_ref()).collect();
    evaluate_model_candidate(data, model_kind, &transform_kinds, &refs, verify_roundtrip)
}

#[pyfunction]
#[pyo3(signature = (data, model_kinds, transform_kinds=None, verify_roundtrip=true))]
pub fn evaluate_models(
    data: &[u8],
    model_kinds: Vec<PyModelKind>,
    transform_kinds: Option<Vec<PyTransformKind>>,
    verify_roundtrip: bool,
) -> Vec<ModelEvaluationResult> {
    let transform_kinds = transform_kinds.unwrap_or_default();
    let transforms = build_transforms(&transform_kinds);
    let refs: Vec<&dyn Transformation> = transforms.iter().map(|t| t.as_ref()).collect();

    model_kinds
        .into_iter()
        .map(|model_kind| {
            evaluate_model_candidate(data, model_kind, &transform_kinds, &refs, verify_roundtrip)
        })
        .collect()
}

#[pyfunction]
pub fn compute_entropy(data: &[u8]) -> f64 {
    compute_entropy_impl(data)
}

#[pyfunction]
pub fn compute_run_density(data: &[u8]) -> f64 {
    compute_run_density_impl(data)
}

#[pyfunction]
pub fn compute_zero_density(data: &[u8]) -> f64 {
    compute_zero_density_impl(data)
}

#[pyfunction]
pub fn compute_text_ratio(data: &[u8]) -> f64 {
    compute_text_ratio_impl(data)
}

#[pyfunction]
pub fn compute_histogram_variance(data: &[u8]) -> f64 {
    compute_histogram_variance_impl(data)
}

#[pymodule]
fn tai_p1_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTransformKind>()?;
    m.add_class::<PyBlockType>()?;
    m.add_class::<PyModelKind>()?;
    m.add_class::<TransformResult>()?;
    m.add_class::<TransformChainResult>()?;
    m.add_class::<BlockFeatureSummary>()?;
    m.add_class::<TransformChainProfile>()?;
    m.add_class::<ModelEvaluationResult>()?;
    m.add_class::<TransformPipeline>()?;

    m.add_function(wrap_pyfunction!(select_transform_chain, m)?)?;
    m.add_function(wrap_pyfunction!(apply_transforms, m)?)?;
    m.add_function(wrap_pyfunction!(apply_single_transform, m)?)?;
    m.add_function(wrap_pyfunction!(inverse_transform, m)?)?;

    m.add_function(wrap_pyfunction!(bwt_transform, m)?)?;
    m.add_function(wrap_pyfunction!(bcj_x86_transform, m)?)?;
    m.add_function(wrap_pyfunction!(mtf_transform, m)?)?;
    m.add_function(wrap_pyfunction!(wfc_transform, m)?)?;
    m.add_function(wrap_pyfunction!(rle_transform, m)?)?;
    m.add_function(wrap_pyfunction!(delta_first_order_transform, m)?)?;
    m.add_function(wrap_pyfunction!(delta_second_order_transform, m)?)?;
    m.add_function(wrap_pyfunction!(delta_xor_transform, m)?)?;
    m.add_function(wrap_pyfunction!(repair_transform, m)?)?;
    m.add_function(wrap_pyfunction!(color_ycocg_transform, m)?)?;
    m.add_function(wrap_pyfunction!(row_predictor_transform, m)?)?;
    m.add_function(wrap_pyfunction!(byte_plane_transform, m)?)?;
    m.add_function(wrap_pyfunction!(stereo_mid_side_transform, m)?)?;
    m.add_function(wrap_pyfunction!(wavelet53_transform, m)?)?;

    m.add_function(wrap_pyfunction!(compute_block_features, m)?)?;
    m.add_function(wrap_pyfunction!(compute_mlp_features, m)?)?;
    m.add_function(wrap_pyfunction!(compute_xgb_reorder_features_py, m)?)?;
    m.add_function(wrap_pyfunction!(profile_transform_chain, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_model, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_models, m)?)?;
    m.add_function(wrap_pyfunction!(compute_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(compute_run_density, m)?)?;
    m.add_function(wrap_pyfunction!(compute_zero_density, m)?)?;
    m.add_function(wrap_pyfunction!(compute_text_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(compute_histogram_variance, m)?)?;

    Ok(())
}
