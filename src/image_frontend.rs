//! Image-native decoding and transform-grid evaluation helpers.
//!
//! This module decodes still-image containers into raw interleaved pixel bytes
//! so image transforms can be evaluated on the decoded sample stream.
//! It is intended for image-native experimentation and benchmarking, not for
//! byte-exact reconstruction of the original container file.

use std::{
    error::Error,
    fmt, fs,
    io::{self, BufReader, Cursor},
    path::{Path, PathBuf},
    time::Instant,
};

use image::{
    ColorType, DynamicImage, GenericImageView, ImageBuffer, ImageFormat, ImageReader, Luma, LumaA,
    Rgb, Rgba,
};
use rayon::prelude::*;

use crate::{
    compress::compress_silent,
    decompress::decompress_silent,
    model::ModelKind,
    transformation::{
        Transformation, apply_forward_chain,
        learned_reorder::{
            TransformAction, TransformPolicy, format_transform_actions,
            media_transform_chain_recipes,
        },
    },
};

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

fn pixel_layout_from_color(color: ColorType) -> Result<PixelLayout, ImageFrontEndError> {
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

fn validate_raw_len(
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

fn bytes_to_u16_samples(bytes: &[u8]) -> Result<Vec<u16>, ImageFrontEndError> {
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

pub fn dynamic_image_from_raw(
    width: u32,
    height: u32,
    color_type: ColorType,
    pixels: &[u8],
) -> Result<DynamicImage, ImageFrontEndError> {
    validate_raw_len(width, height, color_type, pixels)?;

    match color_type {
        ColorType::L8 => ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(width, height, pixels.to_vec())
            .map(DynamicImage::ImageLuma8)
            .ok_or(ImageFrontEndError::InvalidPixelBuffer {
                expected: pixels.len(),
                actual: pixels.len(),
            }),
        ColorType::La8 => {
            ImageBuffer::<LumaA<u8>, Vec<u8>>::from_raw(width, height, pixels.to_vec())
                .map(DynamicImage::ImageLumaA8)
                .ok_or(ImageFrontEndError::InvalidPixelBuffer {
                    expected: pixels.len(),
                    actual: pixels.len(),
                })
        }
        ColorType::Rgb8 => {
            ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(width, height, pixels.to_vec())
                .map(DynamicImage::ImageRgb8)
                .ok_or(ImageFrontEndError::InvalidPixelBuffer {
                    expected: pixels.len(),
                    actual: pixels.len(),
                })
        }
        ColorType::Rgba8 => {
            ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(width, height, pixels.to_vec())
                .map(DynamicImage::ImageRgba8)
                .ok_or(ImageFrontEndError::InvalidPixelBuffer {
                    expected: pixels.len(),
                    actual: pixels.len(),
                })
        }
        ColorType::L16 => {
            let samples = bytes_to_u16_samples(pixels)?;
            ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(width, height, samples)
                .map(DynamicImage::ImageLuma16)
                .ok_or(ImageFrontEndError::InvalidPixelBuffer {
                    expected: pixels.len(),
                    actual: pixels.len(),
                })
        }
        ColorType::La16 => {
            let samples = bytes_to_u16_samples(pixels)?;
            ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(width, height, samples)
                .map(DynamicImage::ImageLumaA16)
                .ok_or(ImageFrontEndError::InvalidPixelBuffer {
                    expected: pixels.len(),
                    actual: pixels.len(),
                })
        }
        ColorType::Rgb16 => {
            let samples = bytes_to_u16_samples(pixels)?;
            ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(width, height, samples)
                .map(DynamicImage::ImageRgb16)
                .ok_or(ImageFrontEndError::InvalidPixelBuffer {
                    expected: pixels.len(),
                    actual: pixels.len(),
                })
        }
        ColorType::Rgba16 => {
            let samples = bytes_to_u16_samples(pixels)?;
            ImageBuffer::<Rgba<u16>, Vec<u16>>::from_raw(width, height, samples)
                .map(DynamicImage::ImageRgba16)
                .ok_or(ImageFrontEndError::InvalidPixelBuffer {
                    expected: pixels.len(),
                    actual: pixels.len(),
                })
        }
        other => Err(ImageFrontEndError::UnsupportedColorType(other)),
    }
}

pub fn encode_canonical_png_from_raw(
    width: u32,
    height: u32,
    color_type: ColorType,
    pixels: &[u8],
) -> Result<Vec<u8>, ImageFrontEndError> {
    let image = dynamic_image_from_raw(width, height, color_type, pixels)?;
    let mut cursor = Cursor::new(Vec::new());
    image.write_to(&mut cursor, ImageFormat::Png)?;
    Ok(cursor.into_inner())
}

pub fn decode_still_image_bytes(data: &[u8]) -> Result<DecodedStillImage, ImageFrontEndError> {
    let reader = ImageReader::new(BufReader::new(Cursor::new(data))).with_guessed_format()?;
    let source_format = reader.format().ok_or(ImageFrontEndError::UnknownFormat)?;
    let decoded = reader.decode()?;
    let color_type = decoded.color();
    let pixel_layout = pixel_layout_from_color(color_type)?;
    let (width, height) = decoded.dimensions();
    let pixels = decoded.into_bytes();

    Ok(DecodedStillImage {
        source_format,
        width,
        height,
        color_type,
        pixel_layout,
        original_container_len: data.len(),
        pixels,
    })
}

pub fn decode_still_image_path(path: &Path) -> Result<DecodedStillImage, ImageFrontEndError> {
    let data = fs::read(path)?;
    decode_still_image_bytes(&data)
}

pub fn collect_input_files(inputs: &[PathBuf]) -> io::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for input in inputs {
        collect_input_path(input, &mut files)?;
    }
    files.sort();
    Ok(files)
}

fn collect_input_path(path: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    if path.is_file() {
        out.push(path.to_path_buf());
        return Ok(());
    }

    if !path.is_dir() {
        return Ok(());
    }

    let mut entries = fs::read_dir(path)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|entry| entry.path());
    for entry in entries {
        collect_input_path(&entry.path(), out)?;
    }
    Ok(())
}

pub fn default_image_native_chains() -> &'static [&'static [TransformAction]] {
    media_transform_chain_recipes()
}

#[derive(Debug, Clone)]
pub struct ImageNativeGridResult {
    pub model: ModelKind,
    pub transform_actions: Vec<TransformAction>,
    pub transformed_len: usize,
    pub transformation_record_bytes: usize,
    pub compressed_len: Option<usize>,
    pub compression_time_ms: Option<f64>,
    pub verified: bool,
    pub error: Option<String>,
}

impl ImageNativeGridResult {
    pub fn chain_name(&self) -> String {
        format_transform_actions(&self.transform_actions)
    }

    pub fn compressed_len_with_extra_metadata(&self, metadata_len: usize) -> Option<usize> {
        self.compressed_len.map(|len| len + 1 + 4 + metadata_len)
    }

    fn compressed_len_or_max(&self) -> usize {
        self.compressed_len.unwrap_or(usize::MAX)
    }
}

pub fn evaluate_image_native_grid(
    image: &DecodedStillImage,
    models: &[ModelKind],
    chains: &[&[TransformAction]],
    verify_roundtrip: bool,
) -> Vec<ImageNativeGridResult> {
    let nested_results: Vec<Vec<ImageNativeGridResult>> = chains
        .par_iter()
        .map(|actions| {
            let policy = TransformPolicy::new(actions.to_vec());
            let transforms = policy.to_transformations();
            let refs: Vec<&dyn Transformation> =
                transforms.iter().map(|item| item.as_ref()).collect();
            let (transformed, records) = apply_forward_chain(image.pixels.as_slice(), &refs);
            let transformed_len = transformed.len();
            let transformation_record_bytes = records
                .iter()
                .map(|(_, metadata)| 1 + 4 + metadata.len())
                .sum();

            let mut chain_results = Vec::with_capacity(models.len());
            for &model in models {
                let started = Instant::now();
                match compress_silent(&image.pixels, model, &refs) {
                    Ok(compressed) => {
                        let compression_time_ms = started.elapsed().as_secs_f64() * 1_000.0;
                        let verified = if verify_roundtrip {
                            decompress_silent(&compressed)
                                .map(|decoded| decoded == image.pixels)
                                .unwrap_or(false)
                        } else {
                            true
                        };
                        chain_results.push(ImageNativeGridResult {
                            model,
                            transform_actions: actions.to_vec(),
                            transformed_len,
                            transformation_record_bytes,
                            compressed_len: Some(compressed.len()),
                            compression_time_ms: Some(compression_time_ms),
                            verified,
                            error: None,
                        });
                    }
                    Err(err) => {
                        chain_results.push(ImageNativeGridResult {
                            model,
                            transform_actions: actions.to_vec(),
                            transformed_len,
                            transformation_record_bytes,
                            compressed_len: None,
                            compression_time_ms: None,
                            verified: false,
                            error: Some(err.to_string()),
                        });
                    }
                }
            }
            chain_results
        })
        .collect();

    let mut results = nested_results.into_iter().flatten().collect::<Vec<_>>();

    results.sort_by(|left, right| {
        left.compressed_len_or_max()
            .cmp(&right.compressed_len_or_max())
            .then_with(|| left.model.label().cmp(right.model.label()))
            .then_with(|| left.chain_name().cmp(&right.chain_name()))
    });
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, ImageBuffer, ImageFormat, Rgb, Rgba};
    use std::io::Cursor;

    fn encode_rgb_fixture(format: ImageFormat) -> Vec<u8> {
        let buffer = ImageBuffer::from_fn(4, 3, |x, y| {
            Rgb([
                (x as u8).wrapping_mul(17),
                (y as u8).wrapping_mul(31),
                (x as u8).wrapping_add(y as u8).wrapping_mul(11),
            ])
        });
        let image = DynamicImage::ImageRgb8(buffer);
        let mut cursor = Cursor::new(Vec::new());
        image.write_to(&mut cursor, format).unwrap();
        cursor.into_inner()
    }

    fn encode_rgba_fixture(format: ImageFormat) -> Vec<u8> {
        let buffer = ImageBuffer::from_fn(4, 3, |x, y| {
            Rgba([
                (x as u8).wrapping_mul(19),
                (y as u8).wrapping_mul(13),
                (x as u8).wrapping_add(y as u8).wrapping_mul(7),
                255,
            ])
        });
        let image = DynamicImage::ImageRgba8(buffer);
        let mut cursor = Cursor::new(Vec::new());
        image.write_to(&mut cursor, format).unwrap();
        cursor.into_inner()
    }

    #[test]
    fn decode_png_to_raw_pixels() {
        let encoded = encode_rgba_fixture(ImageFormat::Png);
        let decoded = decode_still_image_bytes(&encoded).unwrap();

        assert_eq!(decoded.source_format, ImageFormat::Png);
        assert_eq!(decoded.width, 4);
        assert_eq!(decoded.height, 3);
        assert_eq!(decoded.color_type, ColorType::Rgba8);
        assert_eq!(decoded.row_bytes(), 16);
        assert_eq!(decoded.raw_len(), 48);
    }

    #[test]
    fn decode_bmp_to_raw_pixels() {
        let encoded = encode_rgb_fixture(ImageFormat::Bmp);
        let decoded = decode_still_image_bytes(&encoded).unwrap();

        assert_eq!(decoded.source_format, ImageFormat::Bmp);
        assert_eq!(decoded.width, 4);
        assert_eq!(decoded.height, 3);
        assert_eq!(decoded.color_type, ColorType::Rgb8);
        assert_eq!(decoded.row_bytes(), 12);
        assert_eq!(decoded.raw_len(), 36);
    }

    #[test]
    fn evaluate_native_grid_smoke() {
        let encoded = encode_rgba_fixture(ImageFormat::Png);
        let decoded = decode_still_image_bytes(&encoded).unwrap();
        let chains = default_image_native_chains();
        let results =
            evaluate_image_native_grid(&decoded, &[ModelKind::Order0Adaptive], &chains[..2], true);

        assert_eq!(results.len(), 2);
        assert!(results.iter().any(|result| result.verified));
    }

    #[test]
    fn canonical_png_reencodes_same_pixels() {
        let encoded = encode_rgb_fixture(ImageFormat::Bmp);
        let decoded = decode_still_image_bytes(&encoded).unwrap();
        let canonical = encode_canonical_png_from_raw(
            decoded.width,
            decoded.height,
            decoded.color_type,
            &decoded.pixels,
        )
        .unwrap();
        let canonical_decoded = decode_still_image_bytes(&canonical).unwrap();

        assert_eq!(canonical_decoded.width, decoded.width);
        assert_eq!(canonical_decoded.height, decoded.height);
        assert_eq!(canonical_decoded.color_type, decoded.color_type);
        assert_eq!(canonical_decoded.pixels, decoded.pixels);
    }
}
