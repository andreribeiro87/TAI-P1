pub mod bwt;

use std::io;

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
