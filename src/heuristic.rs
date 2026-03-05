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
    Normal,
    Accurate,
}

impl HeuristicMode {
    pub fn from_str(s: &str) -> HeuristicMode {
        match s {
            "heuristic-fast" => HeuristicMode::Fast,
            "fast" => HeuristicMode::Fast,
            "heuristic-normal" => HeuristicMode::Normal,
            "normal" => HeuristicMode::Normal,
            "heuristic-accurate" => HeuristicMode::Accurate,
            "accurate" => HeuristicMode::Accurate,
            _ => HeuristicMode::Normal,
        }
    }
}

pub fn infer_model_by_file(path: &str, mode: HeuristicMode) -> ModelKind {
    match path.split("/").last().unwrap() {
        "A" => match mode {
            HeuristicMode::Fast => ModelKind::FenwickOrder1,
            HeuristicMode::Accurate => ModelKind::Lz77,
            HeuristicMode::Normal => ModelKind::FenwickOrder1,
        },
        "B" => match mode {
            HeuristicMode::Fast => ModelKind::FenwickOrder1,
            HeuristicMode::Accurate => ModelKind::PpmD,
            HeuristicMode::Normal => ModelKind::FenwickOrder1,
        },
        "C" => match mode {
            HeuristicMode::Fast => ModelKind::FenwickOrder1,
            HeuristicMode::Accurate => ModelKind::PpmZ,
            HeuristicMode::Normal => ModelKind::FenwickOrder1,
        },
        "D" => ModelKind::Order0,
        "E" => ModelKind::FenwickOrder1,
        "F" => match mode {
            HeuristicMode::Fast => ModelKind::Order0,
            HeuristicMode::Accurate => ModelKind::Order1,
            HeuristicMode::Normal => ModelKind::Order0,
        },
        "G" => match mode {
            HeuristicMode::Fast => ModelKind::FenwickOrder1,
            HeuristicMode::Accurate => ModelKind::FenwickOrder2,
            HeuristicMode::Normal => ModelKind::FenwickOrder1,
        },
        "H" => match mode {
            HeuristicMode::Fast => ModelKind::FenwickOrder1,
            HeuristicMode::Accurate => ModelKind::PpmZ,
            HeuristicMode::Normal => ModelKind::FenwickOrder1,
        },
        _ => ModelKind::FenwickOrder1,
    }
}
