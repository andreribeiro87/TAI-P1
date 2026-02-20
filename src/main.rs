use tai_p1::benchmark::benchmark::{generate_plots, run_benchmarks, write_csv};

fn main() {
    println!("=== Arithmetic-Coding Benchmark ===\n");

    let results = run_benchmarks();

    write_csv(&results, "results.csv");
    generate_plots(&results, "plots");

    println!("\nDone.");
}
