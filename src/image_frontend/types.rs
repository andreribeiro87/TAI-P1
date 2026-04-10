use std::{error::Error, fmt, io};

use image::{ColorType, ImageFormat};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixelLayout {
    pub channels: u8,
    pub bits_per_channel: u8,
}

impl PixelLayout {
    pub fn bytes_per_channel(self) -> usize {
        self.bits_per_channel as usize / 8
    }

    pub fn bytes_per_pixel(self) -> usize {
        self.channels as usize * self.bytes_per_channel()
    }
}

#[derive(Debug, Clone)]
pub struct DecodedStillImage {
    pub source_format: ImageFormat,
    pub width: u32,
    pub height: u32,
    pub color_type: ColorType,
    pub pixel_layout: PixelLayout,
    pub original_container_len: usize,
    pub pixels: Vec<u8>,
}

impl DecodedStillImage {
    pub fn raw_len(&self) -> usize {
        self.pixels.len()
    }

    pub fn row_bytes(&self) -> usize {
        self.width as usize * self.pixel_layout.bytes_per_pixel()
    }

    pub fn format_name(&self) -> String {
        format!("{:?}", self.source_format)
    }
}

#[derive(Debug)]
pub enum ImageFrontEndError {
    Io(io::Error),
    Decode(image::ImageError),
    UnknownFormat,
    UnsupportedColorType(ColorType),
    InvalidPixelBuffer { expected: usize, actual: usize },
}

impl fmt::Display for ImageFrontEndError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "{err}"),
            Self::Decode(err) => write!(f, "{err}"),
            Self::UnknownFormat => write!(f, "could not determine image format"),
            Self::UnsupportedColorType(color) => {
                write!(f, "unsupported decoded pixel format: {color:?}")
            }
            Self::InvalidPixelBuffer { expected, actual } => write!(
                f,
                "invalid raw pixel buffer length: expected {expected} bytes, got {actual}"
            ),
        }
    }
}

impl Error for ImageFrontEndError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Decode(err) => Some(err),
            Self::UnknownFormat
            | Self::UnsupportedColorType(_)
            | Self::InvalidPixelBuffer { .. } => None,
        }
    }
}

impl From<io::Error> for ImageFrontEndError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<image::ImageError> for ImageFrontEndError {
    fn from(value: image::ImageError) -> Self {
        Self::Decode(value)
    }
}

pub(super) fn pixel_layout_from_color(
    color: ColorType,
) -> Result<PixelLayout, ImageFrontEndError> {
    match color {
        ColorType::L8 => Ok(PixelLayout {
            channels: 1,
            bits_per_channel: 8,
        }),
        ColorType::La8 => Ok(PixelLayout {
            channels: 2,
            bits_per_channel: 8,
        }),
        ColorType::Rgb8 => Ok(PixelLayout {
            channels: 3,
            bits_per_channel: 8,
        }),
        ColorType::Rgba8 => Ok(PixelLayout {
            channels: 4,
            bits_per_channel: 8,
        }),
        ColorType::L16 => Ok(PixelLayout {
            channels: 1,
            bits_per_channel: 16,
        }),
        ColorType::La16 => Ok(PixelLayout {
            channels: 2,
            bits_per_channel: 16,
        }),
        ColorType::Rgb16 => Ok(PixelLayout {
            channels: 3,
            bits_per_channel: 16,
        }),
        ColorType::Rgba16 => Ok(PixelLayout {
            channels: 4,
            bits_per_channel: 16,
        }),
        other => Err(ImageFrontEndError::UnsupportedColorType(other)),
    }
}

pub fn expected_raw_len(
    width: u32,
    height: u32,
    color_type: ColorType,
) -> Result<usize, ImageFrontEndError> {
    let layout = pixel_layout_from_color(color_type)?;
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(layout.bytes_per_pixel()))
        .ok_or(ImageFrontEndError::InvalidPixelBuffer {
            expected: usize::MAX,
            actual: 0,
        })
}

pub(super) fn validate_raw_len(
    width: u32,
    height: u32,
    color_type: ColorType,
    pixels: &[u8],
) -> Result<(), ImageFrontEndError> {
    let expected = expected_raw_len(width, height, color_type)?;
    if expected == pixels.len() {
        Ok(())
    } else {
        Err(ImageFrontEndError::InvalidPixelBuffer {
            expected,
            actual: pixels.len(),
        })
    }
}

pub(super) fn bytes_to_u16_samples(bytes: &[u8]) -> Result<Vec<u16>, ImageFrontEndError> {
    if bytes.len() % 2 != 0 {
        return Err(ImageFrontEndError::InvalidPixelBuffer {
            expected: bytes.len() + 1,
            actual: bytes.len(),
        });
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]))
        .collect())
}
