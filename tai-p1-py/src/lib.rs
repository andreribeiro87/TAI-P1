//! Python bindings for TAI-P1 transforms.
//!
//! This module provides Python access to the Rust transform implementations
//! for empirical training of the learned reorder MLP.

use pyo3::prelude::*;
use pyo3::types::PyBytes;

use tai_p1::transformation::{
    apply_forward_chain, inverse_by_kind, Transformation, TransformationKind,
    bpe::BpeTransformation,
    bwt::BwtM03Transformation,
    delta::DeltaTransformation,
    mtf::MtfTransformation,
    repair::RepairTransformation,
    rle::RleTransformation,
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
    Bpe = 7,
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
            PyTransformKind::Bpe => TransformationKind::Bpe,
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
            TransformationKind::Bpe => PyTransformKind::Bpe,
        }
    }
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
        let transforms: Vec<Box<dyn Transformation>> = kinds
            .into_iter()
            .map(|k| match k {
                PyTransformKind::BwtM03 => Box::new(BwtM03Transformation {}) as Box<dyn Transformation>,
                PyTransformKind::Mtf => Box::new(MtfTransformation {}) as Box<dyn Transformation>,
                PyTransformKind::Rle => Box::new(RleTransformation {}) as Box<dyn Transformation>,
                PyTransformKind::DeltaFirstOrder => Box::new(DeltaTransformation::first_order()) as Box<dyn Transformation>,
                PyTransformKind::DeltaSecondOrder => Box::new(DeltaTransformation::second_order()) as Box<dyn Transformation>,
                PyTransformKind::DeltaXor => Box::new(DeltaTransformation::xor()) as Box<dyn Transformation>,
                PyTransformKind::Repair => Box::new(RepairTransformation {}) as Box<dyn Transformation>,
                PyTransformKind::Bpe => Box::new(BpeTransformation::new()) as Box<dyn Transformation>,
            })
            .collect();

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
pub fn apply_single_transform<'py>(
    py: Python<'py>,
    data: &[u8],
    kind: PyTransformKind,
) -> TransformResult {
    let transform: Box<dyn Transformation> = match kind {
        PyTransformKind::BwtM03 => Box::new(BwtM03Transformation {}),
        PyTransformKind::Mtf => Box::new(MtfTransformation {}),
        PyTransformKind::Rle => Box::new(RleTransformation {}),
        PyTransformKind::DeltaFirstOrder => Box::new(DeltaTransformation::first_order()),
        PyTransformKind::DeltaSecondOrder => Box::new(DeltaTransformation::second_order()),
        PyTransformKind::DeltaXor => Box::new(DeltaTransformation::xor()),
        PyTransformKind::Repair => Box::new(RepairTransformation {}),
        PyTransformKind::Bpe => Box::new(BpeTransformation::new()),
    };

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
        Err(e) => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string())),
    }
}


#[pyfunction]
pub fn bwt_transform<'py>(py: Python<'py>, data: &[u8]) -> TransformResult {
    apply_single_transform(py, data, PyTransformKind::BwtM03)
}


#[pyfunction]
pub fn mtf_transform<'py>(py: Python<'py>, data: &[u8]) -> TransformResult {
    apply_single_transform(py, data, PyTransformKind::Mtf)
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
pub fn bpe_transform<'py>(py: Python<'py>, data: &[u8]) -> TransformResult {
    apply_single_transform(py, data, PyTransformKind::Bpe)
}


#[pyfunction]
pub fn compute_entropy(data: &[u8]) -> f64 {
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


#[pyfunction]
pub fn compute_run_density(data: &[u8]) -> f64 {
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


#[pyfunction]
pub fn compute_zero_density(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }

    let zeros = data.iter().filter(|&&b| b == 0).count();
    zeros as f64 / data.len() as f64
}


#[pyfunction]
pub fn compute_text_ratio(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }

    let text_chars = data
        .iter()
        .filter(|&&b| (32..127).contains(&b) || b == 10 || b == 9 || b == 13)
        .count();

    text_chars as f64 / data.len() as f64
}


#[pyfunction]
pub fn compute_histogram_variance(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }

    let mut hist = [0i64; 256];
    for &b in data {
        hist[b as usize] += 1;
    }

    let mean = data.len() as f64 / 256.0;
    let variance: f64 = hist.iter().map(|&c| (c as f64 - mean).powi(2)).sum::<f64>() / 256.0;

    variance
}

#[pymodule]
fn tai_p1_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTransformKind>()?;
    m.add_class::<TransformResult>()?;
    m.add_class::<TransformChainResult>()?;
    m.add_class::<TransformPipeline>()?;

    m.add_function(wrap_pyfunction!(apply_transforms, m)?)?;
    m.add_function(wrap_pyfunction!(apply_single_transform, m)?)?;
    m.add_function(wrap_pyfunction!(inverse_transform, m)?)?;

    m.add_function(wrap_pyfunction!(bwt_transform, m)?)?;
    m.add_function(wrap_pyfunction!(mtf_transform, m)?)?;
    m.add_function(wrap_pyfunction!(rle_transform, m)?)?;
    m.add_function(wrap_pyfunction!(delta_first_order_transform, m)?)?;
    m.add_function(wrap_pyfunction!(delta_second_order_transform, m)?)?;
    m.add_function(wrap_pyfunction!(delta_xor_transform, m)?)?;
    m.add_function(wrap_pyfunction!(repair_transform, m)?)?;
    m.add_function(wrap_pyfunction!(bpe_transform, m)?)?;

    m.add_function(wrap_pyfunction!(compute_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(compute_run_density, m)?)?;
    m.add_function(wrap_pyfunction!(compute_zero_density, m)?)?;
    m.add_function(wrap_pyfunction!(compute_text_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(compute_histogram_variance, m)?)?;

    Ok(())
}
