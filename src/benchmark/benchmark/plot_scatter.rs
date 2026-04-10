use plotters::prelude::*;
use plotters::style::text_anchor::{HPos, Pos, VPos};

use super::{constants::PALETTE, types::ModelStats};

/// Renders a scatter plot of median bits/byte vs median total time.
///
/// * X axis — median total time (compress + decompress, in seconds).
/// * Y axis — median bits per byte.
///
/// Lower-left corner = best. Output: `{output_dir}/scatter_bpb_vs_time.png`
pub fn plot_scatter(stats: &[ModelStats], output_dir: &str) {
    let path = format!("{output_dir}/scatter_bpb_vs_time.png");
    if stats.is_empty() { return; }

    let max_time = stats.iter().map(|s| s.median_total_secs).fold(0.0f64, f64::max) * 1.20;
    let max_bpb = stats.iter().map(|s| s.mean_bpb).fold(0.0f64, f64::max) * 1.10;
    let min_bpb = (stats.iter().map(|s| s.mean_bpb).fold(f64::MAX, f64::min) * 0.92).max(0.0);

    let root = BitMapBackend::new(&path, (1800, 960)).into_drawing_area();
    root.fill(&WHITE).expect("fill");

    let mut chart = ChartBuilder::on(&root)
        .caption(
            "Mean Bits/Byte  vs  Median Total Time  (lower-left = better)",
            ("sans-serif", 24).into_font(),
        )
        .margin(60).x_label_area_size(60).y_label_area_size(90)
        .build_cartesian_2d(0.0f64..max_time, min_bpb..max_bpb)
        .expect("build scatter chart");

    chart.configure_mesh()
        .x_desc("Median total time — compress + decompress  (s)")
        .y_desc("Median bits / byte")
        .draw().expect("draw scatter mesh");

    let label_style = ("sans-serif", 12u32).into_font().color(&BLACK.mix(0.80))
        .pos(Pos::new(HPos::Left, VPos::Bottom));

    for (mi, s) in stats.iter().enumerate() {
        let color = PALETTE[mi % PALETTE.len()];
        let (x, y) = (s.median_total_secs, s.mean_bpb);

        chart.draw_series(std::iter::once(Circle::new((x, y), 8, color.filled())))
            .expect("draw scatter dot")
            .label(s.model.as_str())
            .legend(move |(lx, ly)| Circle::new((lx + 8, ly), 7, color.filled()));

        chart.draw_series(std::iter::once(
            EmptyElement::at((x, y)) + Text::new(s.model.clone(), (12, -10), label_style.clone()),
        )).expect("draw scatter label");
    }

    chart.configure_series_labels()
        .background_style(WHITE.mix(0.85)).border_style(BLACK.mix(0.4))
        .label_font(("sans-serif", 12)).position(SeriesLabelPosition::UpperLeft)
        .draw().expect("draw scatter legend");

    root.present().expect("flush bitmap");
    println!("Plot saved  → {path}");
}
