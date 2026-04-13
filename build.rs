//! Build script — generates per-model binary stubs in `src/bin/`.
//!
//! Each heuristic mode gets a compressor and decompressor binary.
//! Compressor stubs import only the model types the mode can select.
//! Decompressor stubs import only the model types the mode can encounter
//! in archives, and crucially do NOT import the heuristic / XGBoost code
//! path so the linker (with LTO) strips the embedded weight data.

use std::{fs, path::Path};

#[derive(Clone, Copy)]
struct ModelDef {
    kind: &'static str,
    model_type: &'static str,
}

#[derive(Clone, Copy)]
struct HeuristicBin {
    suffix: &'static str,
    variant: &'static str,
    mode: &'static str,
    models: &'static [ModelDef],
    default_model: &'static str,
}

const GLIBC_RAND: ModelDef = ModelDef {
    kind: "GlibcRandByte",
    model_type: "tai_p1::model::glibc_rand::GlibcRandByteModel",
};
const ORDER0: ModelDef = ModelDef {
    kind: "Order0",
    model_type: "tai_p1::model::order0::r#static::Order0Model",
};
const FENWICK0: ModelDef = ModelDef {
    kind: "FenwickOrder0",
    model_type: "tai_p1::model::fenwick::FenwickOrder0Model",
};
const FENWICK1: ModelDef = ModelDef {
    kind: "FenwickOrder1",
    model_type: "tai_p1::model::fenwick::FenwickOrder1Model",
};
const FENWICK2: ModelDef = ModelDef {
    kind: "FenwickOrder2",
    model_type: "tai_p1::model::fenwick::FenwickOrder2Model",
};
const PPM_LITE: ModelDef = ModelDef {
    kind: "PpmLite",
    model_type: "tai_p1::model::ppm::PpmModel",
};
const PPM_Z: ModelDef = ModelDef {
    kind: "PpmZ",
    model_type: "tai_p1::model::ppm::PpmzModel",
};
const PPM_D: ModelDef = ModelDef {
    kind: "PpmD",
    model_type: "tai_p1::model::ppm::PpmdModel",
};
const PPM_STAR: ModelDef = ModelDef {
    kind: "PpmStar",
    model_type: "tai_p1::model::ppm::PpmStarModel",
};
const FXCMIX: ModelDef = ModelDef {
    kind: "FxCmix",
    model_type: "tai_p1::model::cm::FxCmixModel",
};
const CMIX: ModelDef = ModelDef {
    kind: "CMix",
    model_type: "tai_p1::model::cm::CMixModel",
};
const ORDER0_ADAPTIVE: ModelDef = ModelDef {
    kind: "Order0Adaptive",
    model_type: "tai_p1::model::order0::adaptive::AdaptiveOrder0Model",
};
const ORDER1: ModelDef = ModelDef {
    kind: "Order1",
    model_type: "tai_p1::model::markov::Order1Model",
};
const ORDER2: ModelDef = ModelDef {
    kind: "Order2",
    model_type: "tai_p1::model::markov::Order2Model",
};
const ORDER3: ModelDef = ModelDef {
    kind: "Order3",
    model_type: "tai_p1::model::markov::Order3Model",
};
const LZ77: ModelDef = ModelDef {
    kind: "Lz77",
    model_type: "tai_p1::model::lz::Lz77Model",
};
const LZ78: ModelDef = ModelDef {
    kind: "Lz78",
    model_type: "tai_p1::model::lz::Lz78Model",
};

const ALL_MODELS: &[ModelDef] = &[
    GLIBC_RAND,
    ORDER0,
    ORDER0_ADAPTIVE,
    ORDER1,
    ORDER2,
    ORDER3,
    FENWICK0,
    FENWICK1,
    FENWICK2,
    PPM_LITE,
    PPM_Z,
    PPM_D,
    PPM_STAR,
    LZ77,
    LZ78,
    CMIX,
    FXCMIX,
];

const BINS: &[HeuristicBin] = &[
    HeuristicBin {
        suffix: "G1-V18",
        variant: "HeuristicFast",
        mode: "Fast",
        models: ALL_MODELS,
        default_model: "FenwickOrder1",
    },
    HeuristicBin {
        suffix: "G1-V19",
        variant: "HeuristicNormalFast",
        mode: "NormalFast",
        models: ALL_MODELS,
        default_model: "FenwickOrder1",
    },
    HeuristicBin {
        suffix: "G1-V20",
        variant: "HeuristicNormalAccurate",
        mode: "NormalAccurate",
        models: ALL_MODELS,
        default_model: "FxCmix",
    },
    HeuristicBin {
        suffix: "G1-V21",
        variant: "HeuristicAccurate",
        mode: "Accurate",
        models: ALL_MODELS,
        default_model: "FxCmix",
    },
];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let manifest_dir =
        std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is always set by Cargo");
    let bin_dir = Path::new(&manifest_dir).join("src").join("bin");

    for bin in BINS {
        write_if_changed(
            &bin_dir.join(format!("{}-C.rs", bin.suffix)),
            &compress_stub(bin),
        );
        write_if_changed(
            &bin_dir.join(format!("{}-D.rs", bin.suffix)),
            &decompress_stub(bin),
        );
    }
}

fn compress_stub(bin: &HeuristicBin) -> String {
    let match_arms = bin
        .models
        .iter()
        .map(|m| {
            format!(
                "        tai_p1::model::ModelKind::{kind} => \
                 tai_p1::bins::generated::heuristic_compress::<{ty}>(\
                 &data, tai_p1::model::ModelKind::{kind}, transform_actions.clone(), plan.parallel_block_size),",
                kind = m.kind,
                ty = m.model_type,
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let supported = bin
        .models
        .iter()
        .map(|m| format!("tai_p1::model::ModelKind::{}", m.kind))
        .collect::<Vec<_>>()
        .join(" | ");

    format!(
        r#"// @generated by build.rs — edit BINS there, not this file.
// Binary: {suffix}-C  →  heuristic mode: {mode}, model selector: {variant}
fn main() {{
    let (input, output) = tai_p1::bins::generated::parse_paths();

    let data = tai_p1::bins::generated::read_input(&input)
        .unwrap_or_else(|e| tai_p1::bins::generated::exit_with_error(e));

    let input_string = input.to_string_lossy();
    let plan = tai_p1::heuristic::infer_compression_plan(
        &input_string,
        tai_p1::heuristic::HeuristicMode::{mode},
    );

    let resolved = if matches!(plan.model, {supported}) {{
        plan.model
    }} else {{
        plan.shortlist
            .iter()
            .find(|m| matches!(m, {supported}))
            .copied()
            .unwrap_or(tai_p1::model::ModelKind::{default_model})
    }};

    let transform_actions = if let Some(actions) = plan.transform_actions {{
        actions
    }} else if resolved.prefers_identity_transform() {{
        Vec::new()
    }} else {{
        tai_p1::transformation::learned_reorder::select_transformations(&data)
    }};

    let result = match resolved {{
{match_arms}
        other => Err(tai_p1::bins::generated::unsupported_model_error(other)),
    }};

    let compressed = result
        .unwrap_or_else(|e| tai_p1::bins::generated::exit_with_error(e));
    tai_p1::bins::generated::write_output(&output, &compressed)
        .unwrap_or_else(|e| tai_p1::bins::generated::exit_with_error(e));

    let ratio = if compressed.is_empty() {{
        0.0
    }} else {{
        data.len() as f64 / compressed.len() as f64
    }};
    println!("model: {{}}", resolved.label());
    if let Some(block_size) = plan.parallel_block_size {{
        println!("parallel block size: {{block_size}}");
    }}
    println!(
        "compressed {{}} -> {{}} ({{:.3}} MB -> {{:.3}} MB, ratio {{ratio:.3}})",
        input.display(),
        output.display(),
        data.len() as f64 / 1_048_576.0,
        compressed.len() as f64 / 1_048_576.0,
    );
}}
"#,
        suffix = bin.suffix,
        mode = bin.mode,
        variant = bin.variant,
        supported = supported,
        default_model = bin.default_model,
        match_arms = match_arms,
    )
}

fn decompress_stub(bin: &HeuristicBin) -> String {
    let match_arms = bin
        .models
        .iter()
        .map(|m| {
            format!(
                "            tai_p1::model::ModelKind::{kind} => \
                 tai_p1::bins::generated::decompress_from_header::<{ty}>(header, cursor),",
                kind = m.kind,
                ty = m.model_type,
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    format!(
        r#"// @generated by build.rs — edit BINS there, not this file.
// Binary: {suffix}-D  →  allowed models for: heuristic mode {mode}, selector: {variant}
fn main() {{
    let (input, output) = tai_p1::bins::generated::parse_paths();

    let data = tai_p1::bins::generated::read_input(&input)
        .unwrap_or_else(|e| tai_p1::bins::generated::exit_with_error(e));

    let decompressed =
        tai_p1::bins::generated::decompress_with_dispatch(&data, |header, cursor| {{
            match header.model_kind {{
{match_arms}
                other => Err(tai_p1::bins::generated::unsupported_model_error(other)),
            }}
        }})
        .unwrap_or_else(|e| tai_p1::bins::generated::exit_with_error(e));

    tai_p1::bins::generated::write_output(&output, &decompressed)
        .unwrap_or_else(|e| tai_p1::bins::generated::exit_with_error(e));

    println!(
        "decompressed {{}} -> {{}} ({{:.3}} MB)",
        input.display(),
        output.display(),
        decompressed.len() as f64 / 1_048_576.0,
    );
}}
"#,
        suffix = bin.suffix,
        mode = bin.mode,
        variant = bin.variant,
        match_arms = match_arms,
    )
}

fn write_if_changed(path: &Path, content: &str) {
    if fs::read_to_string(path).ok().as_deref() == Some(content) {
        return;
    }
    fs::write(path, content)
        .unwrap_or_else(|e| panic!("build.rs: cannot write {}: {e}", path.display()));
}
