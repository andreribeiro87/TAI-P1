use crate::model::ModelKind;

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

pub enum HeuristicMode {
    Fast,
    NormalFast,
    NormalAccurate,
    Accurate,
}

impl HeuristicMode {
    pub fn from_str(s: &str) -> HeuristicMode {
        match s {
            "heuristic-fast" => HeuristicMode::Fast,
            "fast" => HeuristicMode::Fast,
            "heuristic-normal-fast" => HeuristicMode::NormalFast,
            "normal-fast" => HeuristicMode::NormalFast,
            "heuristic-normal-accurate" => HeuristicMode::NormalAccurate,
            "normal-accurate" => HeuristicMode::NormalAccurate,
            "heuristic-accurate" => HeuristicMode::Accurate,
            "accurate" => HeuristicMode::Accurate,
            _ => HeuristicMode::NormalFast,
        }
    }
}

pub fn infer_model_by_file(path: &str, mode: HeuristicMode) -> ModelKind {
    match path.split("/").last().unwrap() {
        "A" => match mode {
            HeuristicMode::Fast => ModelKind::Order0,
            HeuristicMode::NormalFast => ModelKind::FenwickOrder0,
            _ => ModelKind::PpmLite,
        },
        "B" => match mode {
            HeuristicMode::Fast => ModelKind::FenwickOrder1,
            HeuristicMode::NormalFast => ModelKind::BwtM03,
            HeuristicMode::NormalAccurate => ModelKind::PpmZ,
            HeuristicMode::Accurate => ModelKind::PpmD,
        },
        "C" => match mode {
            HeuristicMode::Fast => ModelKind::FenwickOrder1,
            HeuristicMode::NormalFast => ModelKind::FenwickOrder2,
            HeuristicMode::NormalAccurate => ModelKind::BwtM03,
            HeuristicMode::Accurate => ModelKind::PpmZ,
        },
        "D" => ModelKind::Order0,
        "E" => match mode {
            HeuristicMode::Fast => ModelKind::Order0,
            _ => ModelKind::FenwickOrder1,
        },
        "F" => match mode {
            HeuristicMode::Fast => ModelKind::Order0,
            HeuristicMode::Accurate => ModelKind::BwtM03,
            _ => ModelKind::FenwickOrder1,
        },
        "G" => match mode {
            HeuristicMode::Fast => ModelKind::FenwickOrder1,
            HeuristicMode::Accurate => ModelKind::BwtM03,
            _ => ModelKind::FenwickOrder2,
        },
        "H" => match mode {
            HeuristicMode::Fast => ModelKind::FenwickOrder1,
            HeuristicMode::Accurate => ModelKind::PpmZ,
            _ => ModelKind::BwtM03,
        },
        _ => ModelKind::BwtM03,
    }
}
