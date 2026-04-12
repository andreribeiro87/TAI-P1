use std::{collections::HashMap, fs};

use plotters::prelude::*;
use plotters::style::text_anchor::{HPos, Pos, VPos};

use super::{
    constants::PALETTE,
    helpers::{format_bar_value, unique_ordered},
    types::{BenchmarkResult, ModelStats},
};

/// Renders a combined bar+line PNG for a single metric (2400 × 900 px).
///
/// * **Left panel** — grouped bar chart (files on x-axis, one bar per model).
/// * **Right panel** — line chart with the same data for trend comparison.
pub fn plot_metric<F>(
    results: &[BenchmarkResult],
    models: &[&str],
    files: &[&str],
    output_dir: &str,
    filename: &str,
    title: &str,
    y_label: &str,
    value_fn: F,
) where
    F: Fn(&BenchmarkResult) -> f64,
{
    const PX_PER_BAR: u32 = 18;
    const CANVAS_H: u32 = 900;
    const MIN_PANEL_W: u32 = 1400;

    let path = format!("{output_dir}/{filename}");

    let model_idx: HashMap<&str, usize> = models.iter().enumerate().map(|(i, &m)| (m, i)).collect();
    let file_idx: HashMap<&str, usize> = files.iter().enumerate().map(|(i, &f)| (f, i)).collect();

    let mut lookup: HashMap<(usize, usize), f64> = HashMap::new();
    for r in results {
        if let (Some(&mi), Some(&fi)) = (
            model_idx.get(r.model.as_str()),
            file_idx.get(r.file.as_str()),
        ) {
            lookup.insert((mi, fi), value_fn(r));
        }
    }

    let n_models = models.len();
    let n_files = files.len();
    let group_w = n_models as i32 + 1;
    let total_w = group_w * n_files as i32;
    let bar_panel_w = (total_w as u32 * PX_PER_BAR + 400).max(MIN_PANEL_W);
    let canvas_w = bar_panel_w * 2;

    let max_val = {
        let raw = results.iter().map(|r| value_fn(r)).fold(0.0f64, f64::max);
        if raw < 1e-12 { 1.0 } else { raw * 1.15 }
    };

    let root = BitMapBackend::new(&path, (canvas_w, CANVAS_H)).into_drawing_area();
    root.fill(&WHITE).expect("fill background");
    let panels = root.split_evenly((1, 2));

    draw_bar_panel(
        &panels[0], title, y_label, models, files, &lookup, n_models, group_w, total_w, max_val,
    );
    draw_line_panel(
        &panels[1], title, y_label, models, files, &lookup, n_files, max_val,
    );

    root.present().expect("flush bitmap");
    println!("Plot saved  → {path}");
}

fn draw_bar_panel(
    area: &DrawingArea<BitMapBackend, plotters::coord::Shift>,
    title: &str,
    y_label: &str,
    models: &[&str],
    files: &[&str],
    lookup: &HashMap<(usize, usize), f64>,
    n_models: usize,
    group_w: i32,
    total_w: i32,
    max_val: f64,
) {
    let mut chart = ChartBuilder::on(area)
        .caption(format!("{title}  — bars"), ("sans-serif", 22).into_font())
        .margin(40)
        .x_label_area_size(55)
        .y_label_area_size(90)
        .build_cartesian_2d(0i32..total_w, 0.0f64..max_val)
        .expect("build bar chart");

    let group_label_style = ("sans-serif", 14u32)
        .into_font()
        .color(&BLACK)
        .pos(Pos::new(HPos::Center, VPos::Top));

    chart
        .configure_mesh()
        .x_labels(1)
        .x_label_formatter(&|_| String::new())
        .y_desc(y_label)
        .disable_x_mesh()
        .draw()
        .expect("draw bar mesh");

    for (mi, &model) in models.iter().enumerate() {
        let color = PALETTE[mi % PALETTE.len()];
        let bars: Vec<_> = files
            .iter()
            .enumerate()
            .filter_map(|(fi, _)| {
                let val = *lookup.get(&(mi, fi))?;
                let x0 = fi as i32 * group_w + mi as i32;
                Some(Rectangle::new([(x0, 0.0), (x0 + 1, val)], color.filled()))
            })
            .collect();
        chart
            .draw_series(bars)
            .expect("draw bars")
            .label(model)
            .legend(move |(x, y)| Rectangle::new([(x, y - 6), (x + 28, y + 6)], color.filled()));
    }

    for (fi, &name) in files.iter().enumerate() {
        let centre = fi as i32 * group_w + n_models as i32 / 2;
        chart
            .draw_series(std::iter::once(
                EmptyElement::at((centre, 0.0_f64))
                    + Text::new(name.to_string(), (0, 8), group_label_style.clone()),
            ))
            .expect("draw group label");
    }

    chart
        .configure_series_labels()
        .background_style(WHITE.mix(0.8))
        .border_style(BLACK.mix(0.5))
        .label_font(("sans-serif", 13))
        .position(SeriesLabelPosition::UpperRight)
        .draw()
        .expect("draw bar legend");
}

fn draw_line_panel(
    area: &DrawingArea<BitMapBackend, plotters::coord::Shift>,
    title: &str,
    y_label: &str,
    models: &[&str],
    files: &[&str],
    lookup: &HashMap<(usize, usize), f64>,
    n_files: usize,
    max_val: f64,
) {
    let x_range = 0.0f64..(n_files as f64 - 1.0 + 0.5);
    let mut chart = ChartBuilder::on(area)
        .caption(format!("{title}  — lines"), ("sans-serif", 22).into_font())
        .margin(40)
        .x_label_area_size(55)
        .y_label_area_size(90)
        .build_cartesian_2d(x_range, 0.0f64..max_val)
        .expect("build line chart");

    let files_owned: Vec<String> = files.iter().map(|s| s.to_string()).collect();
    chart
        .configure_mesh()
        .x_labels(n_files)
        .x_label_formatter(&|x| {
            files_owned
                .get(x.round() as usize)
                .cloned()
                .unwrap_or_default()
        })
        .y_desc(y_label)
        .draw()
        .expect("draw line mesh");

    for (mi, &model) in models.iter().enumerate() {
        let color = PALETTE[mi % PALETTE.len()];
        let points: Vec<(f64, f64)> = files
            .iter()
            .enumerate()
            .filter_map(|(fi, _)| Some((fi as f64, *lookup.get(&(mi, fi))?)))
            .collect();
        if points.is_empty() {
            continue;
        }

        chart
            .draw_series(LineSeries::new(points.clone(), color.stroke_width(2)))
            .expect("draw line")
            .label(model)
            .legend(move |(x, y)| {
                PathElement::new(vec![(x, y), (x + 24, y)], color.stroke_width(2))
            });

        chart
            .draw_series(
                points
                    .iter()
                    .map(|&(x, y)| Circle::new((x, y), 4, color.filled())),
            )
            .expect("draw line dots");
    }

    chart
        .configure_series_labels()
        .background_style(WHITE.mix(0.8))
        .border_style(BLACK.mix(0.5))
        .label_font(("sans-serif", 13))
        .position(SeriesLabelPosition::UpperRight)
        .draw()
        .expect("draw line legend");
}

/// Renders a 2-panel aggregate-statistics PNG (median bits/byte + median total time).
pub fn plot_aggregate_stats(stats: &[ModelStats], output_dir: &str) {
    let path = format!("{output_dir}/aggregate_stats.png");
    if stats.is_empty() {
        return;
    }

    let models: Vec<&str> = stats.iter().map(|s| s.model.as_str()).collect();
    let n = models.len();
    let max_bpb = stats.iter().map(|s| s.median_bpb).fold(0.0f64, f64::max) * 1.15;
    let max_time = stats
        .iter()
        .map(|s| s.median_total_secs)
        .fold(0.0f64, f64::max)
        * 1.15;

    let root = BitMapBackend::new(&path, (2400, 760)).into_drawing_area();
    root.fill(&WHITE).expect("fill");
    let panels = root.split_evenly((1, 2));

    for (panel_idx, (title, y_label, max_y)) in [
        (
            "Aggregate – Median Bits/Byte  (lower → better)",
            "bits / byte",
            max_bpb,
        ),
        (
            "Aggregate – Median Total Time  (lower → better)",
            "seconds",
            max_time,
        ),
    ]
    .iter()
    .enumerate()
    {
        let panel = &panels[panel_idx];
        let models_owned: Vec<String> = models.iter().map(|s| s.to_string()).collect();
        let mut chart = ChartBuilder::on(panel)
            .caption(title, ("sans-serif", 20).into_font())
            .margin(30)
            .x_label_area_size(80)
            .y_label_area_size(80)
            .build_cartesian_2d(0i32..n as i32, 0.0f64..*max_y)
            .expect("build agg chart");

        chart
            .configure_mesh()
            .x_labels(n)
            .x_label_formatter(&|x| {
                let idx = *x as usize;
                models_owned
                    .get(idx)
                    .map(|s| {
                        if s.len() > 10 {
                            format!("{}…", &s[..9])
                        } else {
                            s.clone()
                        }
                    })
                    .unwrap_or_default()
            })
            .x_label_style(("sans-serif", 11).into_font())
            .y_desc(*y_label)
            .disable_x_mesh()
            .draw()
            .expect("draw agg mesh");

        for (i, s) in stats.iter().enumerate() {
            let color = PALETTE[i % PALETTE.len()];
            let val = if panel_idx == 0 {
                s.median_bpb
            } else {
                s.median_total_secs
            };
            chart
                .draw_series(std::iter::once(Rectangle::new(
                    [(i as i32, 0.0), (i as i32 + 1, val)],
                    color.filled(),
                )))
                .expect("draw agg bar");
            let label_style = ("sans-serif", 12u32)
                .into_font()
                .color(&BLACK)
                .pos(Pos::new(HPos::Center, VPos::Bottom));
            chart
                .draw_series(std::iter::once(
                    EmptyElement::at((i as i32, val))
                        + Text::new(format_bar_value(val), (8, -6), label_style),
                ))
                .expect("draw agg label");
        }
    }

    root.present().expect("flush bitmap");
    println!("Plot saved  → {path}");
}

/// Generates five metric PNGs plus an aggregate-stats PNG inside `output_dir`.
pub fn generate_plots(results: &[BenchmarkResult], output_dir: &str) {
    let models = unique_ordered(results.iter().map(|r| r.model.as_str()));
    let mut files = unique_ordered(results.iter().map(|r| r.file.as_str()));
    files.sort_unstable();

    for (filename, title, y_label, value_fn) in [
        (
            "compression_ratio.png",
            "Compression Ratio  (higher → better)",
            "Ratio (×)",
            (|r: &BenchmarkResult| r.ratio) as fn(&BenchmarkResult) -> f64,
        ),
        (
            "bits_per_byte.png",
            "Bits per Byte  (lower → better)",
            "bits / byte",
            |r: &BenchmarkResult| r.bits_per_byte,
        ),
        (
            "compression_time.png",
            "Compression Time  (lower → better)",
            "seconds",
            |r: &BenchmarkResult| r.compress_secs,
        ),
        (
            "decompression_time.png",
            "Decompression Time  (lower → better)",
            "seconds",
            |r: &BenchmarkResult| r.decompress_secs,
        ),
        (
            "total_time.png",
            "Total Time – compress + decompress  (lower → better)",
            "seconds",
            |r: &BenchmarkResult| r.compress_secs + r.decompress_secs,
        ),
    ] {
        plot_metric(
            results, &models, &files, output_dir, filename, title, y_label, value_fn,
        );
    }

    let stats = super::stats::compute_aggregate_stats(results);
    super::stats::print_aggregate_stats(&stats);
    super::stats::write_aggregate_stats_csv(&stats, &format!("{output_dir}/aggregate_stats.csv"));
    plot_aggregate_stats(&stats, output_dir);
    super::plot_scatter::plot_scatter(&stats, output_dir);
}
