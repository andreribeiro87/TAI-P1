use std::{
    io::{self, Cursor, Read},
    path::PathBuf,
    sync::OnceLock,
};

use super::types::{FlatMondrianNode, MondrianNode};

static MONDRIAN_WEIGHTS_DIR: OnceLock<PathBuf> = OnceLock::new();

pub fn mondrian_weights_dir() -> PathBuf {
    MONDRIAN_WEIGHTS_DIR
        .get_or_init(|| {
            std::env::var("MONDRIAN_WEIGHTS_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("ml/weights/mondrian"))
        })
        .clone()
}

pub(crate) fn read_u8(cursor: &mut Cursor<&[u8]>) -> io::Result<u8> {
    let mut buf = [0u8; 1];
    cursor.read_exact(&mut buf)?;
    Ok(buf[0])
}

pub(crate) fn read_u32(cursor: &mut Cursor<&[u8]>) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    cursor.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

pub(crate) fn read_u64(cursor: &mut Cursor<&[u8]>) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    cursor.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

pub(crate) fn read_i32(cursor: &mut Cursor<&[u8]>) -> io::Result<i32> {
    let mut buf = [0u8; 4];
    cursor.read_exact(&mut buf)?;
    Ok(i32::from_le_bytes(buf))
}

pub(crate) fn read_i64(cursor: &mut Cursor<&[u8]>) -> io::Result<i64> {
    let mut buf = [0u8; 8];
    cursor.read_exact(&mut buf)?;
    Ok(i64::from_le_bytes(buf))
}

pub(crate) fn read_f32(cursor: &mut Cursor<&[u8]>) -> io::Result<f32> {
    let mut buf = [0u8; 4];
    cursor.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}

pub(crate) fn rebuild_mondrian_node(
    nodes: &[FlatMondrianNode],
    index: usize,
) -> io::Result<MondrianNode> {
    let Some(flat) = nodes.get(index) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid Mondrian node index {index}"),
        ));
    };

    let left = if flat.left >= 0 {
        Some(Box::new(rebuild_mondrian_node(nodes, flat.left as usize)?))
    } else {
        None
    };
    let right = if flat.right >= 0 {
        Some(Box::new(rebuild_mondrian_node(nodes, flat.right as usize)?))
    } else {
        None
    };

    Ok(MondrianNode {
        min_bounds: flat.min_bounds.clone(),
        max_bounds: flat.max_bounds.clone(),
        split_dim: flat.split_dim,
        split_value: flat.split_value,
        left,
        right,
        counts: flat.counts.clone(),
        n_samples: flat.n_samples,
        depth: flat.depth,
    })
}
