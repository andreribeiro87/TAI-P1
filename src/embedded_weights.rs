use std::io;

use rust_embed::{Embed, RustEmbed};

#[derive(Embed)]
#[folder = "ml/weights/reorder/bin/"]
pub struct ReorderWeightAssets;

#[derive(Embed)]
#[folder = "ml/weights/reorder/"]
#[include = "*.json"]
pub struct ReorderXgbAssets;

#[derive(Embed)]
#[folder = "ml/weights/xgb/"]
pub struct XgbWeightAssets;

pub fn list_embedded_paths<A: RustEmbed>() -> Vec<String> {
    A::iter().map(|path| path.into_owned()).collect()
}

pub fn read_embedded_bytes<A: RustEmbed>(path: &str) -> io::Result<Vec<u8>> {
    A::get(path)
        .map(|file| file.data.into_owned())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("missing embedded asset '{path}'"),
            )
        })
}

pub fn read_embedded_string<A: RustEmbed>(path: &str) -> io::Result<String> {
    let bytes = read_embedded_bytes::<A>(path)?;
    String::from_utf8(bytes).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("embedded asset '{path}' is not valid UTF-8: {err}"),
        )
    })
}
