//! Decode supported still-image containers to raw pixels and re-emit them as canonical PNG.

use image::ColorType;

use crate::{
    image_frontend::{decode_still_image_bytes, encode_canonical_png_from_raw},
    transformation::{Transformation, TransformationKind},
};

pub struct ImageNativeStillTransform;

impl ImageNativeStillTransform {
    fn encode_color_tag(color_type: ColorType) -> Option<u8> {
        match color_type {
            ColorType::L8 => Some(0),
            ColorType::La8 => Some(1),
            ColorType::Rgb8 => Some(2),
            ColorType::Rgba8 => Some(3),
            ColorType::L16 => Some(4),
            ColorType::La16 => Some(5),
            ColorType::Rgb16 => Some(6),
            ColorType::Rgba16 => Some(7),
            _ => None,
        }
    }

    fn decode_color_tag(tag: u8) -> Option<ColorType> {
        match tag {
            0 => Some(ColorType::L8),
            1 => Some(ColorType::La8),
            2 => Some(ColorType::Rgb8),
            3 => Some(ColorType::Rgba8),
            4 => Some(ColorType::L16),
            5 => Some(ColorType::La16),
            6 => Some(ColorType::Rgb16),
            7 => Some(ColorType::Rgba16),
            _ => None,
        }
    }

    fn encode_metadata(width: u32, height: u32, color_type: ColorType) -> Option<Vec<u8>> {
        let color_tag = Self::encode_color_tag(color_type)?;
        let mut metadata = Vec::with_capacity(9);
        metadata.push(color_tag);
        metadata.extend_from_slice(&width.to_le_bytes());
        metadata.extend_from_slice(&height.to_le_bytes());
        Some(metadata)
    }

    fn decode_metadata(extra: &[u8]) -> Option<(u32, u32, ColorType)> {
        if extra.len() < 9 {
            return None;
        }
        let color_type = Self::decode_color_tag(extra[0])?;
        let width = u32::from_le_bytes([extra[1], extra[2], extra[3], extra[4]]);
        let height = u32::from_le_bytes([extra[5], extra[6], extra[7], extra[8]]);
        Some((width, height, color_type))
    }
}

impl Transformation for ImageNativeStillTransform {
    fn kind(&self) -> TransformationKind {
        TransformationKind::ImageNativeStill
    }

    fn transform(&self, data: &[u8]) -> (Option<Vec<u8>>, Vec<u8>) {
        match decode_still_image_bytes(data) {
            Ok(decoded) => {
                match Self::encode_metadata(decoded.width, decoded.height, decoded.color_type) {
                    Some(metadata) => (Some(decoded.pixels), metadata),
                    None => (None, Vec::new()),
                }
            }
            Err(_) => (None, Vec::new()),
        }
    }

    fn inverse(&self, data: Vec<u8>, extra: &[u8]) -> Vec<u8> {
        let Some((width, height, color_type)) = Self::decode_metadata(extra) else {
            return data;
        };

        encode_canonical_png_from_raw(width, height, color_type, &data).unwrap_or(data)
    }

    fn extra_data_size(&self) -> usize {
        9
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compress::compress_silent, decompress::decompress_silent};
    use image::{DynamicImage, ImageBuffer, ImageFormat, Rgb};
    use std::io::Cursor;

    fn png_fixture() -> Vec<u8> {
        let buffer = ImageBuffer::from_fn(8, 6, |x, y| {
            Rgb([
                (x as u8).wrapping_mul(11),
                (y as u8).wrapping_mul(17),
                (x as u8).wrapping_add(y as u8).wrapping_mul(7),
            ])
        });
        let image = DynamicImage::ImageRgb8(buffer);
        let mut cursor = Cursor::new(Vec::new());
        image.write_to(&mut cursor, ImageFormat::Png).unwrap();
        cursor.into_inner()
    }

    #[test]
    fn image_native_transform_preserves_decoded_pixels() {
        let original = png_fixture();
        let transform = ImageNativeStillTransform;
        let (forward, metadata) = transform.transform(&original);
        let forward = forward.expect("image-native transform should decode PNG");
        let reconstructed = transform.inverse(forward, &metadata);

        let original_decoded = decode_still_image_bytes(&original).unwrap();
        let reconstructed_decoded = decode_still_image_bytes(&reconstructed).unwrap();
        assert_eq!(reconstructed_decoded.width, original_decoded.width);
        assert_eq!(reconstructed_decoded.height, original_decoded.height);
        assert_eq!(
            reconstructed_decoded.color_type,
            original_decoded.color_type
        );
        assert_eq!(reconstructed_decoded.pixels, original_decoded.pixels);
    }

    #[test]
    fn image_native_transform_runs_through_archive_pipeline() {
        let original = png_fixture();
        let transform = ImageNativeStillTransform;
        let compressed = compress_silent(
            &original,
            crate::model::ModelKind::Order0Adaptive,
            &[&transform],
        )
        .unwrap();
        let decompressed = decompress_silent(&compressed).unwrap();

        let original_decoded = decode_still_image_bytes(&original).unwrap();
        let decompressed_decoded = decode_still_image_bytes(&decompressed).unwrap();
        assert_eq!(decompressed_decoded.pixels, original_decoded.pixels);
    }
}
