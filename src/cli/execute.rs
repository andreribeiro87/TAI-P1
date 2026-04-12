use std::{collections::HashSet, fs, path::PathBuf, time::Instant};

use file_type::FileType;
use tai_p1::{
    compress::{compress, compress_parallel},
    decompress::decompress,
    lcg::{create_lcg_with_seed, pack_u2},
    mmap::mmap_read,
    model::ModelKind,
    prng::analyze_glibc_random_bytes,
    transformation::Transformation,
};

use super::pipeline::{contains_image_native_transform, shortlist_text};
use super::plan::{build_byte_exact_cli_plan, build_image_native_cli_plan, measure_archive_len};
use super::types::{CliModelKind, CliTransform, ImageNativeGuard, LcgCommand, PlannedCompression};

pub fn execute_compress(
    input: PathBuf,
    output: PathBuf,
    model: Option<CliModelKind>,
    block_size: Option<usize>,
    transforms: Vec<CliTransform>,
    image_native: bool,
    image_native_guard: ImageNativeGuard,
) {
    let data = mmap_read(&input).unwrap_or_else(|e| {
        eprintln!("error: cannot read {}: {e}", input.display());
        std::process::exit(1);
    });
    let inferred_image_type = infer_image_native_file_type(&data);
    let manual_transforms: Vec<CliTransform> = transforms
        .iter()
        .copied()
        .filter(|t| !matches!(t, CliTransform::ImageNativeStill))
        .collect();
    let explicit_image_native = contains_image_native_transform(&transforms);
    let auto_image_native =
        inferred_image_type.is_some() && !image_native && !explicit_image_native;

    if block_size.is_some() && (image_native || explicit_image_native) {
        eprintln!(
            "error: image-native front end requires whole-file compression; do not combine it with --block-size"
        );
        std::process::exit(1);
    }

    if block_size.is_some() && auto_image_native {
        let detected =
            inferred_image_type.expect("auto image-native detection should carry a type");
        eprintln!(
            "warning: detected {} from magic bytes, but image-native front end requires whole-file compression; continuing with byte-exact compression because --block-size was provided",
            format_detected_file_type(detected)
        );
    }

    let auto_transforms =
        transforms.is_empty() || transforms.iter().any(|t| matches!(t, CliTransform::Auto));
    let use_image_native_auto_mode = image_native || (auto_image_native && block_size.is_none());

    let selected_plan = if use_image_native_auto_mode {
        if auto_image_native {
            let detected =
                inferred_image_type.expect("auto image-native detection should carry a type");
            println!(
                "detected {} from magic bytes; evaluating image-native front end",
                format_detected_file_type(detected)
            );
        }

        match build_image_native_cli_plan(
            model.map(|a| a.into()),
            &data,
            &manual_transforms,
            auto_transforms,
        ) {
            Ok(img_plan) => {
                let byte_plan = build_byte_exact_cli_plan(
                    model.map(|a| a.into()),
                    &input,
                    &data,
                    &manual_transforms,
                    auto_transforms,
                );
                apply_image_native_guard(image_native_guard, &data, img_plan, byte_plan)
            }
            Err(err) if auto_image_native => {
                let detected =
                    inferred_image_type.expect("auto image-native detection should carry a type");
                eprintln!(
                    "warning: detected {} from magic bytes, but {err}; falling back to byte-exact compression",
                    format_detected_file_type(detected)
                );
                build_byte_exact_cli_plan(
                    model.map(|a| a.into()),
                    &input,
                    &data,
                    &transforms,
                    auto_transforms,
                )
            }
            Err(err) => {
                eprintln!("error: {err}");
                std::process::exit(1);
            }
        }
    } else {
        build_byte_exact_cli_plan(
            model.map(|a| a.into()),
            &input,
            &data,
            &transforms,
            auto_transforms,
        )
    };

    let transform_refs: Vec<&dyn Transformation> =
        selected_plan.chain.iter().map(|b| b.as_ref()).collect();
    let effective_block_size = block_size.or(selected_plan.parallel_block_size);
    println!("model: {}", selected_plan.model.label());
    if let Some((label, shortlist)) = &selected_plan.shortlist_label {
        println!("{label}: {}", shortlist_text(shortlist));
    }
    println!(
        "transform pipeline: {}",
        selected_plan.transform_names.join(" → ")
    );
    if let Some(size) = effective_block_size {
        println!("parallel block size: {size}");
    }

    let t0 = Instant::now();
    let compressed = match effective_block_size {
        Some(size) => compress_parallel(&data, selected_plan.model, size, &transform_refs)
            .unwrap_or_else(|e| {
                eprintln!("error: compression failed: {e}");
                std::process::exit(1);
            }),
        None => compress(&data, selected_plan.model, &transform_refs).unwrap_or_else(|e| {
            eprintln!("error: compression failed: {e}");
            std::process::exit(1);
        }),
    };
    let elapsed = t0.elapsed();

    fs::write(&output, &compressed).unwrap_or_else(|e| {
        eprintln!("error: cannot write {}: {e}", output.display());
        std::process::exit(1);
    });

    let ratio = data.len() as f64 / compressed.len() as f64;
    println!(
        "compressed  {} → {}  ({:.3} MB → {:.3} MB, ratio {ratio:.3}, {elapsed:.3?})",
        input.display(),
        output.display(),
        data.len() as f64 / 1_048_576.0,
        compressed.len() as f64 / 1_048_576.0,
    );
}

pub fn execute_decompress(input: PathBuf, output: PathBuf) {
    let data = mmap_read(&input).unwrap_or_else(|e| {
        eprintln!("error: cannot read {}: {e}", input.display());
        std::process::exit(1);
    });
    let t0 = Instant::now();
    let decompressed = decompress(&data).unwrap_or_else(|e| {
        eprintln!("error: decompression failed: {e}");
        std::process::exit(1);
    });
    let elapsed = t0.elapsed();
    fs::write(&output, &decompressed).unwrap_or_else(|e| {
        eprintln!("error: cannot write {}: {e}", output.display());
        std::process::exit(1);
    });
    println!(
        "decompressed {} → {}  ({:.3} MB, {elapsed:.3?})",
        input.display(),
        output.display(),
        decompressed.len() as f64 / 1_048_576.0,
    );
}

pub fn execute_benchmark(
    data_dir: String,
    output: String,
    plots_dir: String,
    models: Vec<CliModelKind>,
    from_csv: Option<String>,
    external: bool,
    smart: bool,
) {
    use tai_p1::benchmark::benchmark::{
        ALL_MODELS, append_csv, generate_plots, read_csv, run_benchmarks, run_external_benchmarks,
        write_csv,
    };

    println!("=== Arithmetic-Coding Benchmark ===\n");

    fs::create_dir_all(&plots_dir)
        .unwrap_or_else(|e| eprintln!("warning: cannot create '{plots_dir}': {e}"));

    let mut results = if smart {
        let already_done: HashSet<String> = if std::path::Path::new(&output).exists() {
            read_csv(&output).into_iter().map(|r| r.model).collect()
        } else {
            HashSet::new()
        };
        let missing_kinds: Vec<ModelKind> = ALL_MODELS
            .iter()
            .filter(|(_, label)| !already_done.contains(*label))
            .map(|(kind, _)| *kind)
            .collect();

        if missing_kinds.is_empty() {
            println!("Smart mode: all models already present in '{output}', nothing to run.");
            read_csv(&output)
        } else {
            let missing_labels: Vec<&str> = ALL_MODELS
                .iter()
                .filter(|(_, label)| !already_done.contains(*label))
                .map(|(_, label)| *label)
                .collect();
            println!(
                "Smart mode: {} model(s) missing — running: {}",
                missing_kinds.len(),
                missing_labels.join(", ")
            );
            let new_results = run_benchmarks(&data_dir, &missing_kinds, &[]);
            append_csv(&new_results, &output);
            read_csv(&output)
        }
    } else if let Some(ref csv_path) = from_csv {
        println!("Loading results from {csv_path} …");
        read_csv(csv_path)
    } else {
        let model_kinds: Vec<ModelKind> = models.into_iter().map(Into::into).collect();
        let r = run_benchmarks(&data_dir, &model_kinds, &[]);
        write_csv(&r, &output);
        r
    };

    if external {
        println!("\n=== External Compressors ===\n");
        let ext = run_external_benchmarks(&data_dir, &[]);
        append_csv(&ext, &output);
        results.extend(ext);
    }

    generate_plots(&results, &plots_dir);
    println!("\nDone.");
}

pub fn execute_lcg(lcg_sub: LcgCommand) {
    match lcg_sub {
        LcgCommand::Gen {
            idx,
            seed,
            count,
            output,
        } => {
            let lcg = create_lcg_with_seed(seed)[idx as usize];
            let packed = pack_u2(lcg.take(count));
            fs::write(&output, packed).unwrap_or_else(|e| {
                eprintln!("error: cannot write {}: {e}", output.display());
                std::process::exit(1);
            });
        }
        LcgCommand::Break { input } => {
            let data = mmap_read(&input).unwrap_or_else(|e| {
                eprintln!("error: cannot read {}: {e}", input.display());
                std::process::exit(1);
            });
            let analysis = analyze_glibc_random_bytes(&data);
            println!("bytes: {}", analysis.sample_len);
            println!("warmup: {}", analysis.warmup_len);
            println!("post-warmup: {}", analysis.post_warmup_len);
            println!(
                "lagged hits: {} / {} ({:.6}%)",
                analysis.total_hits(),
                analysis.post_warmup_len,
                analysis.hit_rate() * 100.0,
            );
            println!(
                "candidate branch rates: base={:.6}% plus_one={:.6}%",
                analysis.branch_zero_rate() * 100.0,
                analysis.branch_one_rate() * 100.0,
            );
            println!("misses: {}", analysis.misses);
            println!(
                "glibc-like lagged-byte generator: {}",
                if analysis.is_confident_glibc_like() {
                    "yes"
                } else {
                    "no"
                }
            );
            if analysis.is_confident_glibc_like() {
                println!("recommended model: {}", ModelKind::GlibcRandByte.label());
            }
        }
    }
}

fn infer_image_native_file_type(data: &[u8]) -> Option<&'static FileType> {
    let file_type = FileType::from_bytes(data);
    file_type
        .media_types()
        .iter()
        .any(|media_type| media_type.starts_with("image/"))
        .then_some(file_type)
}

fn format_detected_file_type(file_type: &FileType) -> String {
    match file_type.media_types().first().copied() {
        Some(media_type) => format!("{} ({media_type})", file_type.name()),
        None => file_type.name().to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::infer_image_native_file_type;
    use image::{DynamicImage, ImageBuffer, ImageFormat, Rgb};
    use std::io::Cursor;

    fn png_fixture() -> Vec<u8> {
        let buffer = ImageBuffer::from_fn(1, 1, |_, _| Rgb([17, 33, 99]));
        let image = DynamicImage::ImageRgb8(buffer);
        let mut cursor = Cursor::new(Vec::new());
        image.write_to(&mut cursor, ImageFormat::Png).unwrap();
        cursor.into_inner()
    }

    #[test]
    fn infer_image_native_file_type_detects_png_bytes() {
        let file_type = infer_image_native_file_type(&png_fixture()).expect("png should detect");
        assert!(file_type.media_types().contains(&"image/png"));
    }

    #[test]
    fn infer_image_native_file_type_ignores_text_bytes() {
        assert!(infer_image_native_file_type(b"plain text\n").is_none());
    }
}

fn apply_image_native_guard(
    guard: ImageNativeGuard,
    data: &[u8],
    img_plan: PlannedCompression,
    byte_plan: PlannedCompression,
) -> PlannedCompression {
    let img_len = img_plan.estimated_archive_len.unwrap_or_else(|| {
        measure_archive_len(
            data,
            img_plan.model,
            &img_plan.chain,
            img_plan.parallel_block_size,
        )
        .unwrap_or_else(|err| {
            eprintln!("error: {err}");
            std::process::exit(1);
        })
    });
    let byte_len = measure_archive_len(
        data,
        byte_plan.model,
        &byte_plan.chain,
        byte_plan.parallel_block_size,
    )
    .unwrap_or_else(|err| {
            eprintln!("error: {err}");
            std::process::exit(1);
        });

    if img_len <= byte_len {
        return img_plan;
    }

    let warning = format!(
        "best image-native candidate ({}; {}) would produce {:.3} MB, but byte-exact compression ({}; {}) produces {:.3} MB",
        img_plan.model.label(),
        img_plan.transform_names.join(" → "),
        img_len as f64 / 1_048_576.0,
        byte_plan.model.label(),
        byte_plan.transform_names.join(" → "),
        byte_len as f64 / 1_048_576.0,
    );

    match guard {
        ImageNativeGuard::Warn => {
            eprintln!(
                "warning: {warning}; falling back to byte-exact compression and original container reconstruction"
            );
            byte_plan
        }
        ImageNativeGuard::Refuse => {
            eprintln!("error: image-native mode refused: {warning}");
            std::process::exit(1);
        }
    }
}
