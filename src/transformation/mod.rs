//! Transform pipeline for preprocessing input data before arithmetic coding.
//!
//! Transforms are applied in a policy-driven order to preprocess raw input
//! before modeling and coding. Each transform implements the [`Transformation`]
//! trait and provides both forward and inverse operations.
//!
//! # Available Transforms
//!
//! | Transform | Purpose |
//! |-----------|---------|
//! | [`bwt::BwtM03Transformation`] | Burrows-Wheeler Transform - sorts input into runs |
//! | [`mtf::MtfTransformation`] | Move-To-Front - converts clustered bytes to small integers |
//! | [`rle::RleTransformation`] | Run-Length Encoding - collapses zero runs |
//! | [`delta::DeltaTransformation`] | Delta Encoding - differencing for numerical data |
//! | [`repair::RepairTransformation`] | Re-Pair - grammar-based compression |
//! | [`wfc::WfcTransformation`] | Weighted-frequency-count style rank coding after BWT |
//! | [`color::ColorTransform`] | Reversible YCoCg-R decorrelation for RGB/RGBA-like data |
//! | [`image_native::ImageNativeStillTransform`] | Decode supported still images to raw pixels and emit canonical PNG on inverse |
//! | [`predictor::RowPredictorTransformation`] | PNG-style row prediction for image-like blocks |
//! | [`byte_plane::BytePlaneTransform`] | Byte-plane reordering for multi-byte sample streams |
//! | [`stereo::StereoMidSideTransform`] | Mid/side decorrelation for stereo 16-bit data |
//! | [`wavelet::Wavelet53Transformation`] | Reversible 5/3 lifting for 16-bit sample streams |
//! | [`bcj::BcjX86Transformation`] | x86 E8/E9 branch-address normalization |
//!
//! # Transform Chain
//!
//! Use [`apply_forward_chain`] to apply multiple transforms in sequence:
//!
//! ```ignore
//! use crate::transformation::{bwt::BwtM03Transformation, mtf::MtfTransformation, apply_forward_chain};
//!
//! let transforms: Vec<&dyn Transformation> = vec![
//!     &BwtM03Transformation {},
//!     &MtfTransformation {},
//! ];
//! let (transformed, records) = apply_forward_chain(data, &transforms);
//! ```

pub mod bcj;
pub mod bwt;
pub mod byte_plane;
pub mod color;
pub mod delta;
pub mod image_native;
pub mod learned_reorder;
pub mod mtf;
pub mod predictor;
pub mod repair;
pub mod rle;
pub mod stereo;
pub mod wavelet;
pub mod wfc;

use std::{borrow::Cow, io};

pub type TransformationStep = (TransformationKind, Vec<u8>);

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
        if let Some(v) = opt {
            records.push((t.kind(), meta));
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
        TransformationKind::Mtf => Ok(mtf::MtfTransformation {}.inverse(data, metadata)),
        TransformationKind::Rle => Ok(rle::RleTransformation {}.inverse(data, metadata)),
        TransformationKind::DeltaFirstOrder => {
            if metadata.len() < 1 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "DeltaFirstOrder transformation metadata must be at least 1 byte",
                ));
            }
            Ok(delta::DeltaTransformation::first_order().inverse(data, metadata))
        }
        TransformationKind::DeltaSecondOrder => {
            if metadata.len() < 2 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "DeltaSecondOrder transformation metadata must be at least 2 bytes",
                ));
            }
            Ok(delta::DeltaTransformation::second_order().inverse(data, metadata))
        }
        TransformationKind::DeltaXor => {
            if metadata.len() < 1 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "DeltaXor transformation metadata must be at least 1 byte",
                ));
            }
            Ok(delta::DeltaTransformation::xor().inverse(data, metadata))
        }
        TransformationKind::Repair => Ok(repair::RepairTransformation {}.inverse(data, metadata)),
        TransformationKind::Wfc => Ok(wfc::WfcTransformation {}.inverse(data, metadata)),
        TransformationKind::ColorYCoCg => {
            if metadata.is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "ColorYCoCg transformation metadata must be at least 1 byte",
                ));
            }
            Ok(color::ColorTransform {}.inverse(data, metadata))
        }
        TransformationKind::ImageNativeStill => {
            if metadata.len() < 9 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "ImageNativeStill transformation metadata must be at least 9 bytes",
                ));
            }
            Ok(image_native::ImageNativeStillTransform {}.inverse(data, metadata))
        }
        TransformationKind::RowPredictor => {
            if metadata.len() < 4 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "RowPredictor transformation metadata must be at least 4 bytes",
                ));
            }
            Ok(predictor::RowPredictorTransformation {}.inverse(data, metadata))
        }
        TransformationKind::BytePlane => {
            if metadata.is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "BytePlane transformation metadata must be at least 1 byte",
                ));
            }
            Ok(byte_plane::BytePlaneTransform {}.inverse(data, metadata))
        }
        TransformationKind::StereoMidSide => {
            Ok(stereo::StereoMidSideTransform {}.inverse(data, metadata))
        }
        TransformationKind::Wavelet53 => {
            Ok(wavelet::Wavelet53Transformation {}.inverse(data, metadata))
        }
        TransformationKind::BcjX86 => Ok(bcj::BcjX86Transformation {}.inverse(data, metadata)),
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
    Mtf = 1,
    Rle = 2,
    DeltaFirstOrder = 3,
    DeltaSecondOrder = 4,
    DeltaXor = 5,
    Repair = 6,
    Wfc = 7,
    ColorYCoCg = 8,
    RowPredictor = 9,
    BytePlane = 10,
    StereoMidSide = 11,
    Wavelet53 = 12,
    ImageNativeStill = 13,
    BcjX86 = 14,
}
