use crate::model::ModelKind;
use plotters::prelude::RGBColor;

/// All models that the benchmark exercises.
pub const ALL_MODELS: &[(ModelKind, &str)] = &[
    (ModelKind::HeuristicFast, "heuristic-fast"),
    (ModelKind::HeuristicNormalFast, "heuristic-normal-fast"),
    (
        ModelKind::HeuristicNormalAccurate,
        "heuristic-normal-accurate",
    ),
    (ModelKind::HeuristicAccurate, "heuristic-accurate"),
    (ModelKind::GlibcRandByte, "glibc-rand-byte"),
    (ModelKind::Order0, "order-0"),
    (ModelKind::Order0Adaptive, "order-0-adaptive"),
    (ModelKind::Order1, "order-1"),
    (ModelKind::Order2, "order-2"),
    (ModelKind::Order3, "order-3"),
    (ModelKind::PpmLite, "ppm-lite"),
    (ModelKind::PpmZ, "ppm-z"),
    (ModelKind::FenwickOrder0, "fenwick-order-0"),
    (ModelKind::FenwickOrder1, "fenwick-order-1"),
    (ModelKind::FenwickOrder2, "fenwick-order-2"),
    (ModelKind::PpmD, "ppm-d"),
    (ModelKind::PpmStar, "ppm-star"),
    (ModelKind::Lz77, "lz77"),
    (ModelKind::Lz78, "lz78"),
    (ModelKind::CMix, "cmix"),
    (ModelKind::FxCmix, "fxcmix"),
    (ModelKind::HyperMega, "hyper-mega"),
    (ModelKind::Depleting, "depleting"),
    (ModelKind::Lookahead, "lookahead"),
];

/// File names (relative to `data_dir`) that the benchmark targets by default.
pub const DEFAULT_FILES: &[&str] = &["A", "B", "C", "D", "E", "F", "G", "H"];

/// Colour palette — one entry per model, in the same order as [`ALL_MODELS`].
pub const PALETTE: &[RGBColor] = &[
    RGBColor(70, 130, 180),
    RGBColor(255, 165, 0),
    RGBColor(60, 179, 113),
    RGBColor(220, 20, 60),
    RGBColor(148, 103, 189),
    RGBColor(23, 190, 207),
    RGBColor(214, 39, 40),
    RGBColor(128, 0, 128),
    RGBColor(255, 0, 255),
    RGBColor(255, 105, 180),
    RGBColor(128, 128, 0),
    RGBColor(0, 128, 128),
    RGBColor(34, 139, 34),
    RGBColor(255, 69, 0),
    RGBColor(0, 200, 100),
    RGBColor(255, 215, 0),
];
