use std::error::Error;
use std::fs;
use z3::*;

fn main() -> Result<(), Box<dyn Error>> {
    let input_path = "z3/image.png";
    let output_dir = "z3/output/original";
    fs::create_dir_all(output_dir)?;

    // 1. Wczytanie obrazu, dopasowanie do 512x512 (2^9) i konwersja na HSV w [0, 1]
    println!("Wczytywanie obrazu: {input_path}");
    let hsv = HsvMatrices::load_from_path(input_path, Some(512))?;
    let (h, w) = hsv.dim();
    println!("Wymiary macierzy HSV: {h} x {w}");

    // 2. Zapis oryginalnego obrazu (po przeskalowaniu) oraz osobnych kanałów H, S, V
    hsv.save_rgb(format!("{output_dir}/original_rgb.png"))?;
    hsv.save_channels(
        format!("{output_dir}/original_h.png"),
        format!("{output_dir}/original_s.png"),
        format!("{output_dir}/original_v.png"),
    )?;
    println!("Zapisano oryginał oraz kanały H, S, V w katalogu: {output_dir}");

    // 3. Pełne SVD dla całych kanałów H, S, V (wartości osobliwe σ)
    println!("Obliczanie wartości osobliwych dla kanałów H, S, V...");
    let sigma_h = singular_values(&hsv.h.view())?;
    let sigma_s = singular_values(&hsv.s.view())?;
    let sigma_v = singular_values(&hsv.v.view())?;

    let csv_path = "z3/output/singular_values.csv";
    save_singular_values_csv(&sigma_h, &sigma_s, &sigma_v, csv_path)?;
    println!("Zapisano wartości osobliwe do: {csv_path}\n");

    // Podgląd kluczowych wartości osobliwych do późniejszego doboru progów δ
    for (name, sigma) in [("H", &sigma_h), ("S", &sigma_s), ("V", &sigma_v)] {
        let n = sigma.len();
        println!(
            "Kanał {name}: σ_1 = {:.4}, σ_5 = {:.4}, σ_20 = {:.4}, σ_{mid} = {:.4}, σ_{n} = {:.6}",
            sigma[0],
            sigma[4.min(n - 1)],
            sigma[19.min(n - 1)],
            sigma[(n / 2) - 1],
            sigma[n - 1],
            mid = n / 2,
        );
    }

    // 4. Przykład użycia kompresji i rekonstrukcji dla wszystkich 3 kanałów HSV
    let max_rank = 4;
    let epsilon = 2.0;
    println!("\n--- Przykład kompresji (max_rank = {max_rank}, epsilon = {epsilon}) ---");

    let tree_h = compress_full_matrix(&hsv.h.view(), max_rank, epsilon)?;
    let tree_s = compress_full_matrix(&hsv.s.view(), max_rank, epsilon)?;
    let tree_v = compress_full_matrix(&hsv.v.view(), max_rank, epsilon)?;

    let orig_floats = h * w;
    for (name, tree) in [("H", &tree_h), ("S", &tree_s), ("V", &tree_v)] {
        let stored = tree.stored_floats();
        let ratio = (stored as f64 / orig_floats as f64) * 100.0;
        println!(
            "Drzewo {name}: liście = {}, głębokość = {}, floaty = {stored}/{orig_floats} ({ratio:.1}% oryginału)",
            tree.leaf_count(),
            tree.depth(),
        );
    }

    // Rekonstrukcja skompresowanych macierzy z powrotem do HsvMatrices
    let compressed_hsv = HsvMatrices {
        h: reconstruct_matrix(&tree_h),
        s: reconstruct_matrix(&tree_s),
        v: reconstruct_matrix(&tree_v),
    };
    let preview_path = "z3/output/example_compressed_rgb.png";
    compressed_hsv.save_rgb(preview_path)?;
    println!("Zapisano podgląd zrekonstruowanego obrazu: {preview_path}");

    // 5. Wizualizacja macierzy hierarchicznych (grubość ramki = efektywny rank liścia)
    // oraz osobnych kanałów H, S, V po kompresji
    let drawer_cfg = DrawerConfig {
        scale: 2, // 1024x1024 dla wyraźnego rozróżnienia grubości linii ranku
        zero_rank_thickness: 1,
        base_thickness: 1,
        thickness_per_rank: 1,
    };

    let example_dir = "z3/output/visualisation";
    fs::create_dir_all(example_dir)?;

    save_hmatrix_image(&tree_h, format!("{example_dir}/hmatrix_h.png"), drawer_cfg)?;
    save_hmatrix_image(&tree_s, format!("{example_dir}/hmatrix_s.png"), drawer_cfg)?;
    save_hmatrix_image(&tree_v, format!("{example_dir}/hmatrix_v.png"), drawer_cfg)?;

    compressed_hsv.save_rgb(format!("{example_dir}/compressed_rgb.png"))?;
    compressed_hsv.save_channels(
        format!("{example_dir}/compressed_h.png"),
        format!("{example_dir}/compressed_s.png"),
        format!("{example_dir}/compressed_v.png"),
    )?;

    println!("Zapisano wizualizacje macierzy hierarchicznych i kanałów w: {example_dir}");

    let experiments = [
        ("exp1_r1_d2.0", 1usize, 2.0f64),
        ("exp2_r2_d1.0", 2usize, 1.0f64),
        ("exp3_r4_d0.5", 4usize, 0.5f64),
        ("exp4_r8_d0.15", 8usize, 0.15f64),
    ];
    let summary_path = "z3/output/experiments_summary.csv";
    let mut summary_wtr = csv::Writer::from_path(summary_path)?;
    summary_wtr.write_record([
        "experiment",
        "max_rank",
        "delta",
        "leaves_h",
        "leaves_s",
        "leaves_v",
        "leaves_total",
        "depth_h",
        "depth_s",
        "depth_v",
        "depth_max",
        "stored_floats_total",
        "orig_floats_total",
        "ratio_pct",
    ])?;
    for (name, max_rank, delta) in experiments {
        let out_dir = format!("z3/output/experiments/{name}");
        fs::create_dir_all(&out_dir)?;

        let tree_h = compress_full_matrix(&hsv.h.view(), max_rank, delta)?;
        let tree_s = compress_full_matrix(&hsv.s.view(), max_rank, delta)?;
        let tree_v = compress_full_matrix(&hsv.v.view(), max_rank, delta)?;

        println!("\n=== Eksperyment: {name} (max_rank = {max_rank}, delta = {delta}) ===");
        for (channel_name, tree) in [("H", &tree_h), ("S", &tree_s), ("V", &tree_v)] {
            let stored = tree.stored_floats();
            let ratio = (stored as f64 / orig_floats as f64) * 100.0;
            println!(
                "Drzewo {channel_name}: liście = {}, głębokość = {}, floaty = {stored}/{orig_floats} ({ratio:.1}% oryginału)",
                tree.leaf_count(),
                tree.depth(),
            );
        }

        let total_stored = tree_h.stored_floats() + tree_s.stored_floats() + tree_v.stored_floats();
        let total_orig = 3 * orig_floats;
        let total_ratio = (total_stored as f64 / total_orig as f64) * 100.0;
        println!(
            "Łącznie (H+S+V): floaty = {total_stored}/{total_orig} ({total_ratio:.1}% oryginału)"
        );

        save_hmatrix_image(&tree_h, format!("{out_dir}/hmatrix_h.png"), drawer_cfg)?;
        save_hmatrix_image(&tree_s, format!("{out_dir}/hmatrix_s.png"), drawer_cfg)?;
        save_hmatrix_image(&tree_v, format!("{out_dir}/hmatrix_v.png"), drawer_cfg)?;

        let rec_hsv = HsvMatrices {
            h: reconstruct_matrix(&tree_h),
            s: reconstruct_matrix(&tree_s),
            v: reconstruct_matrix(&tree_v),
        };

        rec_hsv.save_rgb(format!("{out_dir}/reconstructed_rgb.png"))?;
        rec_hsv.save_channels(
            format!("{out_dir}/reconstructed_h.png"),
            format!("{out_dir}/reconstructed_s.png"),
            format!("{out_dir}/reconstructed_v.png"),
        )?;

        println!(
            "[{name}] max_rank={max_rank}, delta={delta} -> zapisano w {out_dir}"
        );
        let leaves_h = tree_h.leaf_count();
        let leaves_s = tree_s.leaf_count();
        let leaves_v = tree_v.leaf_count();
        let leaves_total = leaves_h + leaves_s + leaves_v;

        let depth_h = tree_h.depth();
        let depth_s = tree_s.depth();
        let depth_v = tree_v.depth();
        let depth_max = depth_h.max(depth_s).max(depth_v);

        summary_wtr.write_record([
            name,
            &max_rank.to_string(),
            &delta.to_string(),
            &leaves_h.to_string(),
            &leaves_s.to_string(),
            &leaves_v.to_string(),
            &leaves_total.to_string(),
            &depth_h.to_string(),
            &depth_s.to_string(),
            &depth_v.to_string(),
            &depth_max.to_string(),
            &total_stored.to_string(),
            &total_orig.to_string(),
            &format!("{total_ratio:.4}"),
        ])?;
    }
    Ok(())
}
