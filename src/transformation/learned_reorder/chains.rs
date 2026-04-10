//! Transform action enum and predefined transform chains.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TransformAction {
    Bwt,
    Mtf,
    Wfc,
    Rle,
    DeltaFirstOrder,
    DeltaSecondOrder,
    DeltaXor,
    Repair,
    BcjX86,
    ColorYCoCg,
    RowPredictor,
    BytePlane,
    StereoMidSide,
    Wavelet53,
}

const CHAIN_IDENTITY: &[TransformAction] = &[];
const CHAIN_ROW_PREDICTOR: &[TransformAction] = &[TransformAction::RowPredictor];
const CHAIN_ROW_PREDICTOR_BYTE_PLANE: &[TransformAction] =
    &[TransformAction::RowPredictor, TransformAction::BytePlane];
const CHAIN_ROW_PREDICTOR_BWT_MTF: &[TransformAction] = &[
    TransformAction::RowPredictor,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_ROW_PREDICTOR_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::RowPredictor,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_ROW_PREDICTOR_BP_BWT_MTF: &[TransformAction] = &[
    TransformAction::RowPredictor,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_ROW_PREDICTOR_BP_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::RowPredictor,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
#[allow(dead_code)]
const CHAIN_COLOR: &[TransformAction] = &[TransformAction::ColorYCoCg];
const CHAIN_COLOR_ROW: &[TransformAction] =
    &[TransformAction::ColorYCoCg, TransformAction::RowPredictor];
const CHAIN_COLOR_ROW_BYTE_PLANE: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::RowPredictor,
    TransformAction::BytePlane,
];
const CHAIN_COLOR_ROW_BWT_MTF: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::RowPredictor,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_COLOR_ROW_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::RowPredictor,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_COLOR_ROW_BP_BWT_MTF: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::RowPredictor,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_COLOR_ROW_BP_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::RowPredictor,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_BYTE_PLANE: &[TransformAction] = &[TransformAction::BytePlane];
const CHAIN_BP_BWT_MTF: &[TransformAction] = &[
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_BP_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_WAVELET: &[TransformAction] = &[TransformAction::Wavelet53];
const CHAIN_WAVELET_BYTE_PLANE: &[TransformAction] =
    &[TransformAction::Wavelet53, TransformAction::BytePlane];
const CHAIN_WAVELET_BWT_MTF: &[TransformAction] = &[
    TransformAction::Wavelet53,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_WAVELET_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::Wavelet53,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_WAVELET_BP_BWT_MTF: &[TransformAction] = &[
    TransformAction::Wavelet53,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_WAVELET_BP_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::Wavelet53,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_COLOR_WAVELET_BP: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::Wavelet53,
    TransformAction::BytePlane,
];
const CHAIN_COLOR_WAVELET_BWT_MTF: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::Wavelet53,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_COLOR_WAVELET_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::Wavelet53,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_COLOR_WAVELET_BP_BWT_MTF: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::Wavelet53,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_COLOR_WAVELET_BP_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::Wavelet53,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_DELTA_FIRST: &[TransformAction] = &[TransformAction::DeltaFirstOrder];
const CHAIN_DELTA_FIRST_BYTE_PLANE: &[TransformAction] =
    &[TransformAction::DeltaFirstOrder, TransformAction::BytePlane];
const CHAIN_DELTA_FIRST_BWT_MTF: &[TransformAction] = &[
    TransformAction::DeltaFirstOrder,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_DELTA_FIRST_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::DeltaFirstOrder,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_DELTA_FIRST_BP_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::DeltaFirstOrder,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
#[allow(dead_code)]
const CHAIN_DELTA_SECOND: &[TransformAction] = &[TransformAction::DeltaSecondOrder];
#[allow(dead_code)]
const CHAIN_DELTA_SECOND_BWT_MTF: &[TransformAction] = &[
    TransformAction::DeltaSecondOrder,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
#[allow(dead_code)]
const CHAIN_DELTA_SECOND_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::DeltaSecondOrder,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
#[allow(dead_code)]
const CHAIN_DELTA_XOR: &[TransformAction] = &[TransformAction::DeltaXor];
#[allow(dead_code)]
const CHAIN_DELTA_XOR_BWT_MTF: &[TransformAction] = &[
    TransformAction::DeltaXor,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
#[allow(dead_code)]
const CHAIN_DELTA_XOR_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::DeltaXor,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
#[allow(dead_code)]
const CHAIN_BWT: &[TransformAction] = &[TransformAction::Bwt];
const CHAIN_BWT_MTF: &[TransformAction] = &[TransformAction::Bwt, TransformAction::Mtf];
const CHAIN_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_BWT_WFC: &[TransformAction] = &[TransformAction::Bwt, TransformAction::Wfc];
#[allow(dead_code)]
const CHAIN_RLE_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::Rle,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_RLE: &[TransformAction] = &[TransformAction::Rle];
const CHAIN_WFC: &[TransformAction] = &[TransformAction::Wfc];
const CHAIN_BCJ_X86: &[TransformAction] = &[TransformAction::BcjX86];
const CHAIN_BCJ_X86_BWT_MTF: &[TransformAction] = &[
    TransformAction::BcjX86,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
#[allow(dead_code)]
const CHAIN_STEREO: &[TransformAction] = &[TransformAction::StereoMidSide];
#[allow(dead_code)]
const CHAIN_STEREO_DELTA_FIRST: &[TransformAction] = &[
    TransformAction::StereoMidSide,
    TransformAction::DeltaFirstOrder,
];
#[allow(dead_code)]
const CHAIN_STEREO_DELTA_FIRST_BYTE_PLANE: &[TransformAction] = &[
    TransformAction::StereoMidSide,
    TransformAction::DeltaFirstOrder,
    TransformAction::BytePlane,
];
#[allow(dead_code)]
const CHAIN_STEREO_WAVELET: &[TransformAction] =
    &[TransformAction::StereoMidSide, TransformAction::Wavelet53];
#[allow(dead_code)]
const CHAIN_STEREO_WAVELET_BYTE_PLANE: &[TransformAction] = &[
    TransformAction::StereoMidSide,
    TransformAction::Wavelet53,
    TransformAction::BytePlane,
];
const CHAIN_COLOR_ROW_DELTA_FIRST_BP_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::RowPredictor,
    TransformAction::DeltaFirstOrder,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];

pub fn text_chain_recipes() -> &'static [&'static [TransformAction]] {
    &[
        CHAIN_IDENTITY,
        CHAIN_BWT_MTF,
        CHAIN_BWT_MTF_RLE,
        CHAIN_DELTA_FIRST,
        CHAIN_DELTA_FIRST_BWT_MTF,
        CHAIN_DELTA_FIRST_BWT_MTF_RLE,
        CHAIN_BWT,
        CHAIN_RLE_BWT_MTF_RLE,
        CHAIN_RLE,
        CHAIN_WFC,
        CHAIN_BWT_WFC,
        CHAIN_BCJ_X86,
        CHAIN_BCJ_X86_BWT_MTF,
    ]
}

pub fn image_chain_recipes() -> &'static [&'static [TransformAction]] {
    &[
        CHAIN_IDENTITY,
        CHAIN_ROW_PREDICTOR,
        CHAIN_ROW_PREDICTOR_BYTE_PLANE,
        CHAIN_ROW_PREDICTOR_BWT_MTF,
        CHAIN_ROW_PREDICTOR_BWT_MTF_RLE,
        CHAIN_ROW_PREDICTOR_BP_BWT_MTF,
        CHAIN_ROW_PREDICTOR_BP_BWT_MTF_RLE,
        CHAIN_COLOR_ROW,
        CHAIN_COLOR_ROW_BYTE_PLANE,
        CHAIN_COLOR_ROW_BWT_MTF,
        CHAIN_COLOR_ROW_BWT_MTF_RLE,
        CHAIN_COLOR_ROW_BP_BWT_MTF,
        CHAIN_COLOR_ROW_BP_BWT_MTF_RLE,
        CHAIN_BYTE_PLANE,
        CHAIN_BP_BWT_MTF,
        CHAIN_BP_BWT_MTF_RLE,
        CHAIN_WAVELET,
        CHAIN_WAVELET_BYTE_PLANE,
        CHAIN_WAVELET_BWT_MTF,
        CHAIN_WAVELET_BWT_MTF_RLE,
        CHAIN_WAVELET_BP_BWT_MTF,
        CHAIN_WAVELET_BP_BWT_MTF_RLE,
        CHAIN_COLOR_WAVELET_BP,
        CHAIN_COLOR_WAVELET_BWT_MTF,
        CHAIN_COLOR_WAVELET_BWT_MTF_RLE,
        CHAIN_COLOR_WAVELET_BP_BWT_MTF,
        CHAIN_COLOR_WAVELET_BP_BWT_MTF_RLE,
        CHAIN_DELTA_FIRST,
        CHAIN_DELTA_FIRST_BYTE_PLANE,
        CHAIN_DELTA_FIRST_BWT_MTF,
        CHAIN_DELTA_FIRST_BWT_MTF_RLE,
        CHAIN_DELTA_FIRST_BP_BWT_MTF_RLE,
        CHAIN_COLOR_ROW_DELTA_FIRST_BP_BWT_MTF_RLE,
    ]
}

pub fn media_chain_recipes() -> &'static [&'static [TransformAction]] {
    image_chain_recipes()
}

pub fn media_transform_chain_recipes() -> &'static [&'static [TransformAction]] {
    media_chain_recipes()
}

pub fn reorder_chain_recipes() -> &'static [&'static [TransformAction]] {
    text_chain_recipes()
}

pub fn format_transform_actions(actions: &[TransformAction]) -> String {
    if actions.is_empty() {
        "Identity".to_string()
    } else {
        actions
            .iter()
            .map(|action| format!("{action:?}"))
            .collect::<Vec<_>>()
            .join(" → ")
    }
}
