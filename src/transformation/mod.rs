pub mod bwt;

use std::{borrow::Cow, io};

/// One step in the compressed-file header: kind plus opaque metadata for the inverse.
pub type TransformationStep = (TransformationKind, Vec<u8>);

/// Applies `transformations` in order. Each stage reads the output of the previous one
/// (or `data` when the previous stage returned `None` and left the buffer unchanged).
///
/// Returns the byte buffer fed to the probability model and the per-step metadata
/// to store in the header (same order as `transformations`).
pub fn apply_forward_chain<'a>(
    data: &'a [u8],
    transformations: &[&dyn Transformation],
) -> (Cow<'a, [u8]>, Vec<TransformationStep>) {
    if transformations.is_empty() {
        return (Cow::Borrowed(data), Vec::new());
    }
    let mut cur: Cow<'a, [u8]> = Cow::Borrowed(data);
    let mut records = Vec::with_capacity(transformations.len());
    for &t in transformations {
        let (opt, meta) = t.transform(cur.as_ref());
        records.push((t.kind(), meta));
        if let Some(v) = opt {
            cur = Cow::Owned(v);
        }
    }
    (cur, records)
}

pub trait Transformation: Send + Sync {
    fn kind(&self) -> TransformationKind;

    fn transform(&self, data: &[u8]) -> (Option<Vec<u8>>, Vec<u8>);
    fn inverse(&self, data: Vec<u8>, extra: &[u8]) -> Vec<u8>;
    fn extra_data_size(&self) -> usize;
}

pub fn inverse_by_kind(
    kind: TransformationKind,
    data: Vec<u8>,
    metadata: &[u8],
) -> io::Result<Vec<u8>> {
    match kind {
        TransformationKind::BwtM03 => {
            if metadata.len() < 4 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "BwtM03 transformation metadata must be at least 4 bytes",
                ));
            }
            Ok(bwt::BwtM03Transformation {}.inverse(data, metadata))
        }
    }
}

macro_rules! define_transformation_kind {
    (
        $(
            $variant:ident = $disc:expr
        ),* $(,)?
    ) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        #[repr(u8)]
        pub enum TransformationKind {
            $(
                $variant = $disc,
            )*
        }

        impl TransformationKind {
            pub fn from_u8(value: u8) -> Option<Self> {
                match value {
                    $(
                        $disc => Some(Self::$variant),
                    )*
                    _ => None,
                }
            }
        }
    };
}

define_transformation_kind! {
    BwtM03 = 0,
}
