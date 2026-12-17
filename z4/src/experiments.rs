use std::error::Error;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

use z4::hmat_mul::hmatrix_square;
use z4::hmat_vec::hmatrix_vec_mul;
use z4::mesh::{generate_3d_mesh_matrix, generate_random_vector, mesh_size};
use z4::verification::{verify_hmatrix_square, verify_hmatrix_vec_mul};
use z3::{DrawerConfig, compress_full_matrix, save_hmatrix_image};

#[derive(Debug, Clone)]
struct ExperimentRow {
    k: u32,
    n: usize,
    max_rank: usize,
    epsilon: f64,
    compress_ms: f64,
    vec_mul_avg_us: f64,
    vec_mul_min_us: f64,
    sq_mul_avg_ms: f64,
    sq_mul_min_ms: f64,
    vec_err_orig_sq: f64,
    vec_err_recon_sq: f64,
    sq_err_orig_sq: f64,
    sq_err_recon_sq: f64,
}

fn run_single_k(
    k: u32,
    max_rank: usize,
    epsilon: f64,
    vec_iters: usize,
    sq_iters: usize,
    seed_matrix: u64,
    seed_vec: u64,
) -> Result<ExperimentRow, Box<dyn Error>> {
    let n = mesh_size(k);
    println!("=== Start eksperymentu dla k = {k} (N = 2^(3*{k}) = {n}×{n}) ===");

    // 1. Generowanie macierzy topologii siatki 3D oraz losowego wektora x
    let a = generate_3d_mesh_matrix(k, seed_matrix);
    let x = generate_random_vector(n, seed_vec);

    // 2. Kompresja procedurą z Zadania 3 (z pomiarem czasu kompresji informacyjnie)
    let t_comp = Instant::now();
    let h = compress_full_matrix(&a.view(), max_rank, epsilon)?;
    let compress_ms = t_comp.elapsed().as_secs_f64() * 1e3;

    // Zapis wizualizacji H-macierzy z rysowacza z Zadania 3:
    let scale = match k {
        2 => 8, // 64 * 8 = 512x512 px
        3 => 2, // 512 * 2 = 1024x1024 px
        _ => 1, // 4096x4096 px
    };

    let drawer_cfg = DrawerConfig {
        scale,
        zero_rank_thickness: 0,
        base_thickness: 1,
        thickness_per_rank: 1,
    };

    save_hmatrix_image(&h, format!("z4/output/hmatrix_z4_k{k}.png"), drawer_cfg)?;

    // 3. Pomiar czystego czasu mnożenia H * x (kilka powtórzeń bez I/O i dekonstrukcji)
    let _warmup_vec = hmatrix_vec_mul(&h, &x.view());
    let mut vec_times_us = Vec::with_capacity(vec_iters);
    for _ in 0..vec_iters {
        let start = Instant::now();
        let y = hmatrix_vec_mul(&h, &x.view());
        let elapsed_us = start.elapsed().as_secs_f64() * 1e6;
        std::hint::black_box(&y);
        vec_times_us.push(elapsed_us);
    }
    let vec_mul_avg_us = vec_times_us.iter().sum::<f64>() / (vec_iters as f64);
    let vec_mul_min_us = vec_times_us
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);

    // 4. Pomiar czystego czasu mnożenia H * H = H^2
    let sq_rank = (max_rank * 2).max(max_rank);
    let _warmup_sq = hmatrix_square(&h, sq_rank, epsilon)?;
    let mut sq_times_ms = Vec::with_capacity(sq_iters);
    let mut last_h_sq = None;
    for _ in 0..sq_iters {
        let start = Instant::now();
        let h_sq = hmatrix_square(&h, sq_rank, epsilon)?;
        let elapsed_ms = start.elapsed().as_secs_f64() * 1e3;
        std::hint::black_box(&h_sq);
        sq_times_ms.push(elapsed_ms);
        last_h_sq = Some(h_sq);
    }
    let h_sq = last_h_sq.expect("sq_iters powinno być >= 1");
    let sq_mul_avg_ms = sq_times_ms.iter().sum::<f64>() / (sq_iters as f64);
    let sq_mul_min_ms = sq_times_ms.iter().copied().fold(f64::INFINITY, f64::min);

    // Zapis wizualizacji H^2:
    save_hmatrix_image(&h_sq, format!("z4/output/hmatrix_sq_z4_k{k}.png"), drawer_cfg)?;

    // 5. Dekonstrukcja do macierzy gęstej i weryfikacja błędów (kwadrat normy Frobeniusa)
    // Uwaga: dla dużego k=4 gęste A^2 zajmuje ~128 MB i liczy się wyraźnie dłużej niż k=2, 3.
    let vec_err = verify_hmatrix_vec_mul(&a.view(), &h, &x.view());
    let sq_err = verify_hmatrix_square(&a.view(), &h, &h_sq);

    println!(
        "k={k} (N={n}): compress={compress_ms:.2} ms | H*x avg={vec_mul_avg_us:.2} us (min={vec_mul_min_us:.2} us) | H^2 avg={sq_mul_avg_ms:.2} ms (min={sq_mul_min_ms:.2} ms)"
    );
    println!(
        "  ||Ax - Hx||_2^2 = {:.3e}, ||Ãx - Hx||_2^2 = {:.3e}",
        vec_err.error_vs_original_sq, vec_err.error_vs_reconstructed_sq
    );
    println!(
        "  ||A^2 - H^2||_F^2 = {:.3e}, ||Ã^2 - H^2||_F^2 = {:.3e}",
        sq_err.error_vs_original_sq, sq_err.error_vs_reconstructed_sq
    );

    Ok(ExperimentRow {
        k,
        n,
        max_rank,
        epsilon,
        compress_ms,
        vec_mul_avg_us,
        vec_mul_min_us,
        sq_mul_avg_ms,
        sq_mul_min_ms,
        vec_err_orig_sq: vec_err.error_vs_original_sq,
        vec_err_recon_sq: vec_err.error_vs_reconstructed_sq,
        sq_err_orig_sq: sq_err.error_vs_original_sq,
        sq_err_recon_sq: sq_err.error_vs_reconstructed_sq,
    })
}

fn write_csv(path: &str, rows: &[ExperimentRow]) -> Result<(), Box<dyn Error>> {
    let mut file = File::create(path)?;
    writeln!(
        file,
        "k,n,max_rank,epsilon,compress_ms,vec_mul_avg_us,vec_mul_min_us,sq_mul_avg_ms,sq_mul_min_ms,vec_err_orig_sq,vec_err_recon_sq,sq_err_orig_sq,sq_err_recon_sq"
    )?;

    for r in rows {
        writeln!(
            file,
            "{},{},{},{:.3e},{:.6},{:.6},{:.6},{:.6},{:.6},{:.12e},{:.12e},{:.12e},{:.12e}",
            r.k,
            r.n,
            r.max_rank,
            r.epsilon,
            r.compress_ms,
            r.vec_mul_avg_us,
            r.vec_mul_min_us,
            r.sq_mul_avg_ms,
            r.sq_mul_min_ms,
            r.vec_err_orig_sq,
            r.vec_err_recon_sq,
            r.sq_err_orig_sq,
            r.sq_err_recon_sq,
        )?;
    }

    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let max_rank: usize = 8;
    let epsilon: f64 = 1e-6;
    let ks = [2u32, 3u32, 4u32];

    let mut rows = Vec::with_capacity(ks.len());
    for k in ks {
        // Dla k=4 mnożenie H^2 jest najkosztowniejsze, więc dajemy mniej powtórzeń niż dla k=2, 3
        let (vec_iters, sq_iters) = match k {
            2 => (200, 25),
            3 => (100, 10),
            4 => (50, 3),
            _ => (20, 3),
        };

        let row = run_single_k(
            k,
            max_rank,
            epsilon,
            vec_iters,
            sq_iters,
            1000 + u64::from(k),
            2000 + u64::from(k),
        )?;
        rows.push(row);
    }

    let csv_path = "z4/output/results_z4.csv";
    write_csv(csv_path, &rows)?;
    println!("Zapisano wyniki eksperymentu do pliku: {csv_path}");

    Ok(())
}