use std::{collections::HashSet, fs, path::PathBuf, time::Instant};

use clap::{Parser, Subcommand, ValueEnum};

use tai_p1::{
    compress::{compress, compress_parallel, compress_silent},
    decompress::decompress,
    heuristic::{HeuristicMode, InferredCompressionPlan, infer_compression_plan},
    image_frontend::{DecodedStillImage, decode_still_image_bytes, evaluate_image_native_grid},
    lcg::{create_lcg_with_seed, pack_u2},
    mmap::mmap_read,
    model::ModelKind,
    prng::analyze_glibc_random_bytes,
    transformation::{
        Transformation,
        bpe::BpeTransformation,
        bwt::BwtM03Transformation,
        byte_plane::BytePlaneTransform,
        color::ColorTransform,
        delta::DeltaTransformation,
        image_native::ImageNativeStillTransform,
        learned_reorder::{TransformAction, select_transformations},
        mtf::MtfTransformation,
        predictor::RowPredictorTransformation,
        repair::RepairTransformation,
        rle::RleTransformation,
        stereo::StereoMidSideTransform,
        wavelet::Wavelet53Transformation,
    },
};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CliModelKind {
    Order0,
    Order1,
    Order2,
    Order3,
    Order0Adaptive,
    PpmLite,
    PpmZ,
    FenwickOrder0,
    FenwickOrder1,
    FenwickOrder2,
    PpmD,
    PpmStar,
    Lz77,
    Lz78,
    CMix,
    FxCmix,
    GlibcRandByte,
    Knn,
    HeuristicFast,
    HeuristicNormalFast,
    HeuristicNormalAccurate,
    HeuristicAccurate,
}

impl From<CliModelKind> for ModelKind {
    fn from(value: CliModelKind) -> Self {
        match value {
            CliModelKind::Order0 => ModelKind::Order0,
            CliModelKind::Order1 => ModelKind::Order1,
            CliModelKind::Order2 => ModelKind::Order2,
            CliModelKind::Order3 => ModelKind::Order3,
            CliModelKind::Order0Adaptive => ModelKind::Order0Adaptive,
            CliModelKind::PpmLite => ModelKind::PpmLite,
            CliModelKind::PpmZ => ModelKind::PpmZ,
            CliModelKind::FenwickOrder0 => ModelKind::FenwickOrder0,
            CliModelKind::FenwickOrder1 => ModelKind::FenwickOrder1,
            CliModelKind::FenwickOrder2 => ModelKind::FenwickOrder2,
            CliModelKind::PpmD => ModelKind::PpmD,
            CliModelKind::PpmStar => ModelKind::PpmStar,
            CliModelKind::Lz77 => ModelKind::Lz77,
            CliModelKind::Lz78 => ModelKind::Lz78,
            CliModelKind::CMix => ModelKind::CMix,
            CliModelKind::FxCmix => ModelKind::FxCmix,
            CliModelKind::GlibcRandByte => ModelKind::GlibcRandByte,
            CliModelKind::Knn => ModelKind::Knn,
            CliModelKind::HeuristicFast => ModelKind::HeuristicFast,
            CliModelKind::HeuristicNormalFast => ModelKind::HeuristicNormalFast,
            CliModelKind::HeuristicNormalAccurate => ModelKind::HeuristicNormalAccurate,
            CliModelKind::HeuristicAccurate => ModelKind::HeuristicAccurate,
        }
    }
}

#[derive(Parser)]
#[command(
    name = "tai-p1",
    version,
    about = "Lossless arithmetic compressor/decompressor with selectable model"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CliTransform {
    /// Let the trained reorder model select transforms automatically.
    Auto,
    BwtM03,
    Mtf,
    Rle,
    Delta1,
    Delta2,
    DeltaXor,
    Repair,
    Bpe,
    ColorYcocg,
    ImageNativeStill,
    RowPredictor,
    BytePlane,
    StereoMidSide,
    Wavelet53,
}

fn action_to_boxed(a: &TransformAction) -> Box<dyn Transformation> {
    match a {
        TransformAction::Bwt => Box::new(BwtM03Transformation {}),
        TransformAction::Mtf => Box::new(MtfTransformation {}),
        TransformAction::Rle => Box::new(RleTransformation {}),
        TransformAction::DeltaFirstOrder => Box::new(DeltaTransformation::first_order()),
        TransformAction::DeltaSecondOrder => Box::new(DeltaTransformation::second_order()),
        TransformAction::DeltaXor => Box::new(DeltaTransformation::xor()),
        TransformAction::Repair => Box::new(RepairTransformation {}),
        TransformAction::Bpe => Box::new(BpeTransformation::new()),
        TransformAction::ColorYCoCg => Box::new(ColorTransform {}),
        TransformAction::RowPredictor => Box::new(RowPredictorTransformation {}),
        TransformAction::BytePlane => Box::new(BytePlaneTransform {}),
        TransformAction::StereoMidSide => Box::new(StereoMidSideTransform {}),
        TransformAction::Wavelet53 => Box::new(Wavelet53Transformation {}),
    }
}

fn cli_transform_to_action(transform: CliTransform) -> Option<TransformAction> {
    match transform {
        CliTransform::Auto | CliTransform::ImageNativeStill => None,
        CliTransform::BwtM03 => Some(TransformAction::Bwt),
        CliTransform::Mtf => Some(TransformAction::Mtf),
        CliTransform::Rle => Some(TransformAction::Rle),
        CliTransform::Delta1 => Some(TransformAction::DeltaFirstOrder),
        CliTransform::Delta2 => Some(TransformAction::DeltaSecondOrder),
        CliTransform::DeltaXor => Some(TransformAction::DeltaXor),
        CliTransform::Repair => Some(TransformAction::Repair),
        CliTransform::Bpe => Some(TransformAction::Bpe),
        CliTransform::ColorYcocg => Some(TransformAction::ColorYCoCg),
        CliTransform::RowPredictor => Some(TransformAction::RowPredictor),
        CliTransform::BytePlane => Some(TransformAction::BytePlane),
        CliTransform::StereoMidSide => Some(TransformAction::StereoMidSide),
        CliTransform::Wavelet53 => Some(TransformAction::Wavelet53),
    }
}

fn auto_transform_pipeline(data: &[u8]) -> (Vec<Box<dyn Transformation>>, Vec<String>) {
    let actions = select_transformations(data);
    let names: Vec<String> = if actions.is_empty() {
        vec!["Identity".to_string()]
    } else {
        actions.iter().map(|a| format!("{a:?}")).collect()
    };
    let chain = actions.iter().map(|a| action_to_boxed(a)).collect();
    (chain, names)
}

fn boxed_transform_pipeline(spec: &[CliTransform]) -> Vec<Box<dyn Transformation>> {
    spec.iter()
        .filter_map(|t| match t {
            CliTransform::Auto => None, // handled separately
            CliTransform::BwtM03 => {
                Some(Box::new(BwtM03Transformation {}) as Box<dyn Transformation>)
            }
            CliTransform::Mtf => Some(Box::new(MtfTransformation {}) as Box<dyn Transformation>),
            CliTransform::Rle => Some(Box::new(RleTransformation {}) as Box<dyn Transformation>),
            CliTransform::Delta1 => {
                Some(Box::new(DeltaTransformation::first_order()) as Box<dyn Transformation>)
            }
            CliTransform::Delta2 => {
                Some(Box::new(DeltaTransformation::second_order()) as Box<dyn Transformation>)
            }
            CliTransform::DeltaXor => {
                Some(Box::new(DeltaTransformation::xor()) as Box<dyn Transformation>)
            }
            CliTransform::Repair => {
                Some(Box::new(RepairTransformation {}) as Box<dyn Transformation>)
            }
            CliTransform::Bpe => {
                Some(Box::new(BpeTransformation::new()) as Box<dyn Transformation>)
            }
            CliTransform::ColorYcocg => {
                Some(Box::new(ColorTransform {}) as Box<dyn Transformation>)
            }
            CliTransform::ImageNativeStill => {
                Some(Box::new(ImageNativeStillTransform {}) as Box<dyn Transformation>)
            }
            CliTransform::RowPredictor => {
                Some(Box::new(RowPredictorTransformation {}) as Box<dyn Transformation>)
            }
            CliTransform::BytePlane => {
                Some(Box::new(BytePlaneTransform {}) as Box<dyn Transformation>)
            }
            CliTransform::StereoMidSide => {
                Some(Box::new(StereoMidSideTransform {}) as Box<dyn Transformation>)
            }
            CliTransform::Wavelet53 => {
                Some(Box::new(Wavelet53Transformation {}) as Box<dyn Transformation>)
            }
        })
        .collect()
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ImageNativeGuard {
    /// Warn and fall back to the normal byte-exact compressor when image-native loses.
    Warn,
    /// Abort instead of producing an archive when image-native loses to byte-exact compression.
    Refuse,
}

struct PlannedCompression {
    model: ModelKind,
    shortlist_label: Option<(&'static str, Vec<ModelKind>)>,
    chain: Vec<Box<dyn Transformation>>,
    transform_names: Vec<String>,
    estimated_archive_len: Option<usize>,
}

// Os comentarios fazem a CLI por isso nao remover
#[derive(Subcommand)]
enum Command {
    /// Compress a file using the arithmetic coder with the selected model.
    Compress {
        /// Path to the input file.
        #[arg(short, long)]
        input: PathBuf,
        /// Path to write the compressed output.
        #[arg(short, long)]
        output: PathBuf,
        /// Probability model to use for compression.
        ///
        /// The model is recorded in the compressed-file header; no `--model`
        /// flag is needed when decompressing.
        #[arg(short, long)]
        model: Option<CliModelKind>,
        /// Block size in bytes for parallel block-based compression.
        ///
        /// When specified, the input is split into blocks of this size and
        /// each block is compressed independently using rayon.  Improves
        /// wall-clock time on multi-core systems at a small cost to
        /// compression ratio (each block starts with a fresh model).
        #[arg(long, value_name = "BYTES")]
        block_size: Option<usize>,
        /// Preprocessing pipeline applied before arithmetic coding, in order.
        /// Repeat the flag to chain stages (e.g. `--transform bwt-m03 --transform bwt-m03`).
        /// When omitted, defaults to a single `bwt-m03` step.
        #[arg(long = "transform", value_enum, action = clap::ArgAction::Append)]
        transforms: Vec<CliTransform>,
        /// Decode supported still-image files to raw pixels before transform selection.
        /// The archive decompresses to a canonical PNG with the same decoded pixels,
        /// not necessarily the original container bytes.
        #[arg(long, default_value_t = false)]
        image_native: bool,
        /// What to do if the best image-native candidate is still worse than byte-exact compression.
        /// `warn` falls back to normal byte-exact compression, while `refuse` exits with an error.
        #[arg(long, value_enum, default_value_t = ImageNativeGuard::Warn)]
        image_native_guard: ImageNativeGuard,
    },
    /// Decompress a file produced by the `compress` subcommand.
    ///
    /// The model is read from the compressed-file header automatically.
    Decompress {
        /// Path to the compressed input file.
        #[arg(short, long)]
        input: PathBuf,
        /// Path to write the decompressed output.
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Run every available model against a set of data files, save the metrics
    /// to a CSV file, and generate grouped-bar+line PNG charts.
    ///
    /// By default all models are benchmarked against the files `A`–`H` found
    /// in `data/`.  All defaults can be overridden with the flags below.
    Benchmark {
        /// Directory that contains the data files to benchmark against.
        #[arg(long, default_value = "data")]
        data_dir: String,

        /// Path for the output CSV file with all metrics.
        #[arg(long, default_value = "results.csv")]
        output: String,

        /// Directory where the PNG plots are written.
        #[arg(long, default_value = "plots")]
        plots_dir: String,

        /// Models to include.  Repeat the flag to select multiple models.
        /// Omit entirely to run all built-in models.
        ///
        /// Example: `--model order1 --model order2`
        #[arg(long = "model", value_name = "MODEL")]
        models: Vec<CliModelKind>,

        /// Skip running built-in benchmarks and instead read results directly
        /// from the given CSV file.  The CSV must have been produced by a
        /// previous benchmark run.  Plots and aggregate stats are generated
        /// from the loaded data.
        ///
        /// Example: `--from-csv results.csv`
        #[arg(long, value_name = "CSV")]
        from_csv: Option<String>,

        /// After built-in benchmarks (or CSV load), also run external
        /// compressors (gzip -1/-9, bzip2 -1/-9, xz -1/-6/-9,
        /// zstd -1/-9/-19, lzma -1/-9) against the same data files.
        /// Results are appended to the output CSV and included in plots.
        #[arg(long, default_value_t = false)]
        external: bool,

        /// Smart incremental mode: read the existing output CSV, detect which
        /// models have already been benchmarked, run only the missing ones,
        /// append the new rows, and regenerate the plots.
        ///
        /// Useful for resuming an interrupted benchmark or adding a newly
        /// implemented model without re-running everything.
        #[arg(long, default_value_t = false)]
        smart: bool,
    },
    /// Two-bit LCG `x <- ((a*x+b) % m) % 4` and brute-force parameter recovery.
    Lcg {
        #[command(subcommand)]
        lcg: LcgCommand,
    },
}

#[derive(Subcommand)]
enum LcgCommand {
    /// Write `count` outputs (each in `0..=3`) packed two bits per byte (four values per byte, little-endian within each byte).
    Gen {
        #[arg(long)]
        seed: u32,
        #[arg(long)]
        idx: u8,
        #[arg(short = 'n', long, default_value_t = 16)]
        count: usize,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Analyze a raw byte stream for the glibc-style lagged-byte recurrence.
    Break {
        /// Raw byte stream to analyze.
        #[arg(short, long)]
        input: PathBuf,
    },
}

fn default_transform_pipeline_for_model(
    model: ModelKind,
    data: &[u8],
) -> (Vec<Box<dyn Transformation>>, Vec<String>) {
    if model.prefers_identity_transform() {
        (Vec::new(), vec!["Identity".to_string()])
    } else {
        auto_transform_pipeline(data)
    }
}

fn resolved_parallel_block_size(model: ModelKind, requested: Option<usize>) -> Option<usize> {
    let requested = requested?;
    let minimum = model.min_parallel_block_size()?;
    Some(requested.max(minimum))
}

fn actions_to_pipeline(actions: &[TransformAction]) -> (Vec<Box<dyn Transformation>>, Vec<String>) {
    let names: Vec<String> = if actions.is_empty() {
        vec!["Identity".to_string()]
    } else {
        actions.iter().map(|action| format!("{action:?}")).collect()
    };
    let chain = actions.iter().map(action_to_boxed).collect();
    (chain, names)
}

fn prepend_image_native_transform(
    mut chain: Vec<Box<dyn Transformation>>,
    mut names: Vec<String>,
) -> (Vec<Box<dyn Transformation>>, Vec<String>) {
    let mut prefixed = Vec::with_capacity(chain.len() + 1);
    prefixed.push(Box::new(ImageNativeStillTransform {}) as Box<dyn Transformation>);
    prefixed.append(&mut chain);

    if names.len() == 1 && names[0] == "Identity" {
        names.clear();
    }
    let mut prefixed_names = Vec::with_capacity(names.len() + 1);
    prefixed_names.push("ImageNativeStill".to_string());
    prefixed_names.append(&mut names);
    (prefixed, prefixed_names)
}

fn contains_image_native_transform(spec: &[CliTransform]) -> bool {
    spec.iter()
        .any(|transform| matches!(transform, CliTransform::ImageNativeStill))
}

fn shortlist_text(shortlist: &[ModelKind]) -> String {
    shortlist
        .iter()
        .map(|kind| kind.label())
        .collect::<Vec<_>>()
        .join(" | ")
}

fn uses_auto_model(requested: Option<ModelKind>) -> bool {
    match requested {
        None => true,
        Some(
            ModelKind::HeuristicFast
            | ModelKind::HeuristicNormalFast
            | ModelKind::HeuristicNormalAccurate
            | ModelKind::HeuristicAccurate,
        ) => true,
        Some(_) => false,
    }
}

fn default_image_native_model_shortlist() -> Vec<ModelKind> {
    vec![
        ModelKind::Order0Adaptive,
        ModelKind::FenwickOrder0,
        ModelKind::Order1,
        ModelKind::FenwickOrder1,
        ModelKind::Order2,
        ModelKind::FenwickOrder2,
        ModelKind::Order3,
        ModelKind::PpmLite,
        ModelKind::PpmZ,
    ]
}

fn choose_best_image_native_result(
    decoded: &DecodedStillImage,
    candidate_models: &[ModelKind],
    chains: &[&[TransformAction]],
) -> Result<tai_p1::image_frontend::ImageNativeGridResult, String> {
    evaluate_image_native_grid(decoded, candidate_models, chains, false)
        .into_iter()
        .find(|result| result.compressed_len.is_some())
        .ok_or_else(|| {
            "image-native auto mode found no valid model/transform combination".to_string()
        })
}

const IMAGE_NATIVE_TRANSFORM_METADATA_SIZE: usize = 9;

fn build_image_native_cli_plan(
    requested_model: Option<ModelKind>,
    data: &[u8],
    manual_transforms: &[CliTransform],
    auto_transforms: bool,
) -> Result<PlannedCompression, String> {
    let decoded = decode_still_image_bytes(data)
        .map_err(|err| format!("image-native front end cannot decode input: {err}"))?;

    let candidate_models = if uses_auto_model(requested_model) {
        default_image_native_model_shortlist()
    } else {
        vec![requested_model.expect("non-auto model should be present")]
    };

    let selected_actions = if auto_transforms {
        select_transformations(&decoded.pixels)
    } else {
        manual_transforms
            .iter()
            .filter_map(|transform| cli_transform_to_action(*transform))
            .collect()
    };

    let best = choose_best_image_native_result(
        &decoded,
        &candidate_models,
        &[selected_actions.as_slice()],
    )?;

    let (chain, names) = actions_to_pipeline(&best.transform_actions);
    let (chain, names) = prepend_image_native_transform(chain, names);
    Ok(PlannedCompression {
        model: best.model,
        shortlist_label: Some(("image-native shortlist", candidate_models)),
        chain,
        transform_names: names,
        estimated_archive_len: best
            .compressed_len_with_extra_metadata(IMAGE_NATIVE_TRANSFORM_METADATA_SIZE),
    })
}

fn build_byte_exact_cli_plan(
    requested_model: Option<ModelKind>,
    input: &PathBuf,
    data: &[u8],
    transforms: &[CliTransform],
    auto_transforms: bool,
) -> PlannedCompression {
    let plan = resolve_requested_plan(requested_model, input);
    let model = plan.model;
    let shortlist_label = if plan.used_empirical_selector {
        Some(("empirical shortlist", plan.shortlist.clone()))
    } else {
        None
    };

    let (chain, transform_names) = if auto_transforms {
        if model.prefers_identity_transform() {
            default_transform_pipeline_for_model(model, data)
        } else if let Some(actions) = &plan.transform_actions {
            actions_to_pipeline(actions)
        } else {
            default_transform_pipeline_for_model(model, data)
        }
    } else {
        let chain = boxed_transform_pipeline(transforms);
        let names: Vec<String> = transforms.iter().map(|t| format!("{t:?}")).collect();
        (chain, names)
    };

    PlannedCompression {
        model,
        shortlist_label,
        chain,
        transform_names,
        estimated_archive_len: None,
    }
}

fn measure_archive_len(
    data: &[u8],
    model: ModelKind,
    chain: &[Box<dyn Transformation>],
) -> Result<usize, String> {
    let refs: Vec<&dyn Transformation> = chain.iter().map(|item| item.as_ref()).collect();
    compress_silent(data, model, &refs)
        .map(|compressed| compressed.len())
        .map_err(|err| format!("compression planning failed: {err}"))
}

fn resolve_requested_plan(
    requested: Option<ModelKind>,
    input: &PathBuf,
) -> InferredCompressionPlan {
    let selected = requested.unwrap_or(ModelKind::HeuristicAccurate);

    match selected {
        ModelKind::HeuristicFast => {
            infer_compression_plan(input.to_str().unwrap_or(""), HeuristicMode::Fast)
        }
        ModelKind::HeuristicNormalFast => {
            infer_compression_plan(input.to_str().unwrap_or(""), HeuristicMode::NormalFast)
        }
        ModelKind::HeuristicNormalAccurate => {
            infer_compression_plan(input.to_str().unwrap_or(""), HeuristicMode::NormalAccurate)
        }
        ModelKind::HeuristicAccurate => {
            infer_compression_plan(input.to_str().unwrap_or(""), HeuristicMode::Accurate)
        }
        _ => InferredCompressionPlan {
            model: selected,
            transform_actions: None,
            shortlist: vec![selected],
            used_empirical_selector: false,
        },
    }
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Command::Compress {
            input,
            output,
            model,
            block_size,
            transforms,
            image_native,
            image_native_guard,
        } => {
            let data = mmap_read(&input).unwrap_or_else(|e| {
                eprintln!("error: cannot read {}: {e}", input.display());
                std::process::exit(1);
            });
            let manual_transforms: Vec<CliTransform> = transforms
                .iter()
                .copied()
                .filter(|transform| !matches!(transform, CliTransform::ImageNativeStill))
                .collect();

            let explicit_image_native = contains_image_native_transform(&transforms);
            if block_size.is_some() && (image_native || explicit_image_native) {
                eprintln!(
                    "error: image-native front end requires whole-file compression; do not combine it with --block-size"
                );
                std::process::exit(1);
            }

            let auto_transforms =
                transforms.is_empty() || transforms.iter().any(|t| matches!(t, CliTransform::Auto));

            let selected_plan = if image_native {
                let image_native_plan = build_image_native_cli_plan(
                    model.map(|a| a.into()),
                    &data,
                    &manual_transforms,
                    auto_transforms,
                )
                .unwrap_or_else(|err| {
                    eprintln!("error: {err}");
                    std::process::exit(1);
                });

                let byte_exact_plan = build_byte_exact_cli_plan(
                    model.map(|a| a.into()),
                    &input,
                    &data,
                    &manual_transforms,
                    auto_transforms,
                );

                let image_native_len =
                    image_native_plan.estimated_archive_len.unwrap_or_else(|| {
                        measure_archive_len(
                            &data,
                            image_native_plan.model,
                            &image_native_plan.chain,
                        )
                        .unwrap_or_else(|err| {
                            eprintln!("error: {err}");
                            std::process::exit(1);
                        })
                    });
                let byte_exact_len =
                    measure_archive_len(&data, byte_exact_plan.model, &byte_exact_plan.chain)
                        .unwrap_or_else(|err| {
                            eprintln!("error: {err}");
                            std::process::exit(1);
                        });

                if image_native_len > byte_exact_len {
                    let warning = format!(
                        "best image-native candidate ({}; {}) would produce {:.3} MB, but byte-exact compression ({}; {}) produces {:.3} MB",
                        image_native_plan.model.label(),
                        image_native_plan.transform_names.join(" → "),
                        image_native_len as f64 / 1_048_576.0,
                        byte_exact_plan.model.label(),
                        byte_exact_plan.transform_names.join(" → "),
                        byte_exact_len as f64 / 1_048_576.0,
                    );
                    match image_native_guard {
                        ImageNativeGuard::Warn => {
                            eprintln!(
                                "warning: {warning}; falling back to byte-exact compression and original container reconstruction"
                            );
                            byte_exact_plan
                        }
                        ImageNativeGuard::Refuse => {
                            eprintln!("error: image-native mode refused: {warning}");
                            std::process::exit(1);
                        }
                    }
                } else {
                    image_native_plan
                }
            } else {
                build_byte_exact_cli_plan(
                    model.map(|a| a.into()),
                    &input,
                    &data,
                    &transforms,
                    auto_transforms,
                )
            };

            let transform_refs: Vec<&dyn Transformation> =
                selected_plan.chain.iter().map(|b| b.as_ref()).collect();

            println!("model: {}", selected_plan.model.label());
            if let Some((label, shortlist)) = &selected_plan.shortlist_label {
                println!("{label}: {}", shortlist_text(shortlist));
            }
            println!(
                "transform pipeline: {}",
                selected_plan.transform_names.join(" → ")
            );
            let effective_block_size = resolved_parallel_block_size(selected_plan.model, block_size);
            if let (Some(requested), Some(effective)) = (block_size, effective_block_size) {
                if requested != effective {
                    eprintln!(
                        "warning: {} relies on long continuous history; clamping --block-size from {} to {} bytes",
                        selected_plan.model.label(),
                        requested,
                        effective,
                    );
                }
            }
            if let Some(bs) = effective_block_size {
                println!("parallel block size: {} bytes", bs);
            }

            let t0 = Instant::now();
            let compressed = match effective_block_size {
                Some(bs) => compress_parallel(&data, selected_plan.model, bs, &transform_refs),
                None => compress(&data, selected_plan.model, &transform_refs),
            }
            .unwrap_or_else(|e| {
                eprintln!("error: compression failed: {e}");
                std::process::exit(1);
            });
            let elapsed = t0.elapsed();

            fs::write(&output, &compressed).unwrap_or_else(|e| {
                eprintln!("error: cannot write {}: {e}", output.display());
                std::process::exit(1);
            });

            let ratio = data.len() as f64 / compressed.len() as f64;
            println!(
                "compressed  {} → {}  ({:.3} MB → {:.3} MB, ratio {ratio:.3}, {elapsed:.3?})",
                input.display(),
                output.display(),
                data.len() as f64 / 1_048_576.0,
                compressed.len() as f64 / 1_048_576.0,
            );
        }

        Command::Decompress { input, output } => {
            let data = mmap_read(&input).unwrap_or_else(|e| {
                eprintln!("error: cannot read {}: {e}", input.display());
                std::process::exit(1);
            });

            let t0 = Instant::now();
            let decompressed = decompress(&data).unwrap_or_else(|e| {
                eprintln!("error: decompression failed: {e}");
                std::process::exit(1);
            });
            let elapsed = t0.elapsed();

            fs::write(&output, &decompressed).unwrap_or_else(|e| {
                eprintln!("error: cannot write {}: {e}", output.display());
                std::process::exit(1);
            });

            println!(
                "decompressed {} → {}  ({:.3} MB, {elapsed:.3?})",
                input.display(),
                output.display(),
                decompressed.len() as f64 / 1_048_576.0,
            );
        }

        Command::Benchmark {
            data_dir,
            output,
            plots_dir,
            models,
            from_csv,
            external,
            smart,
        } => {
            use tai_p1::benchmark::benchmark::{
                append_csv, generate_plots, read_csv, run_benchmarks, run_external_benchmarks,
                write_csv,
            };

            println!("=== Arithmetic-Coding Benchmark ===\n");

            let mut results = if smart {
                // ── Smart incremental mode ───────────────────────────────────
                // Determine which models already have results in the output CSV.
                let already_done: HashSet<String> = if std::path::Path::new(&output).exists() {
                    read_csv(&output).into_iter().map(|r| r.model).collect()
                } else {
                    HashSet::new()
                };

                // Map short CLI names back to ModelKind so we can filter ALL_MODELS.
                use tai_p1::benchmark::benchmark::ALL_MODELS;
                let missing_kinds: Vec<tai_p1::model::ModelKind> = ALL_MODELS
                    .iter()
                    .filter(|(_, label)| !already_done.contains(*label))
                    .map(|(kind, _)| *kind)
                    .collect();

                if missing_kinds.is_empty() {
                    println!(
                        "Smart mode: all models already present in '{output}', nothing to run."
                    );
                    read_csv(&output)
                } else {
                    let missing_labels: Vec<&str> = ALL_MODELS
                        .iter()
                        .filter(|(_, label)| !already_done.contains(*label))
                        .map(|(_, label)| *label)
                        .collect();
                    println!(
                        "Smart mode: {} model(s) missing — running: {}",
                        missing_kinds.len(),
                        missing_labels.join(", ")
                    );
                    let new_results = run_benchmarks(&data_dir, &missing_kinds, &[]);
                    append_csv(&new_results, &output);
                    // Reload full CSV so plots include all historical results.
                    read_csv(&output)
                }
            } else if let Some(ref csv_path) = from_csv {
                println!("Loading results from {csv_path} …");
                read_csv(csv_path)
            } else {
                let model_kinds: Vec<ModelKind> = models.into_iter().map(Into::into).collect();
                let r = run_benchmarks(&data_dir, &model_kinds, &[]);
                write_csv(&r, &output);
                r
            };

            if external {
                println!("\n=== External Compressors ===\n");
                let ext = run_external_benchmarks(&data_dir, &[]);
                append_csv(&ext, &output);
                results.extend(ext);
            }

            generate_plots(&results, &plots_dir);
            println!("\nDone.");
        }

        Command::Lcg { lcg: lcg_sub } => match lcg_sub {
            LcgCommand::Gen {
                idx,
                seed,
                count,
                output,
            } => {
                let lcg = create_lcg_with_seed(seed)[idx as usize];
                let packed = pack_u2(lcg.take(count));
                fs::write(&output, packed).unwrap_or_else(|e| {
                    eprintln!("error: cannot write {}: {e}", output.display());
                    std::process::exit(1);
                });
            }
            LcgCommand::Break { input } => {
                let data = mmap_read(&input).unwrap_or_else(|e| {
                    eprintln!("error: cannot read {}: {e}", input.display());
                    std::process::exit(1);
                });
                let analysis = analyze_glibc_random_bytes(&data);
                println!("bytes: {}", analysis.sample_len);
                println!("warmup: {}", analysis.warmup_len);
                println!("post-warmup: {}", analysis.post_warmup_len);
                println!(
                    "lagged hits: {} / {} ({:.6}%)",
                    analysis.total_hits(),
                    analysis.post_warmup_len,
                    analysis.hit_rate() * 100.0,
                );
                println!(
                    "candidate branch rates: base={:.6}% plus_one={:.6}%",
                    analysis.branch_zero_rate() * 100.0,
                    analysis.branch_one_rate() * 100.0,
                );
                println!("misses: {}", analysis.misses);
                println!(
                    "glibc-like lagged-byte generator: {}",
                    if analysis.is_confident_glibc_like() {
                        "yes"
                    } else {
                        "no"
                    }
                );
                if analysis.is_confident_glibc_like() {
                    println!("recommended model: {}", ModelKind::GlibcRandByte.label());
                }
            }
        },
    }
}
