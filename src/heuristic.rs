use crate::model::ModelKind;
use infer;

// Heurística guloooosa

pub fn infer_model_by_file_type(path: &str) -> ModelKind {
    let kind = infer::get_from_path(path).expect("file read successfully");

    match kind {
        Some(kind) => match kind.mime_type() {
            "application/octet-stream" => ModelKind::Order2,
            "text/plain" => ModelKind::FenwickOrder0,
            "image/jpeg" => ModelKind::PpmLite,
            "image/png" => ModelKind::PpmLite,
            _ => ModelKind::Order2,
        },
        None => ModelKind::Order2,
    }
}
