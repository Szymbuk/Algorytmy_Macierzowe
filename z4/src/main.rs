use std::error::Error;
use std::fs;
use z4::*;

fn main() -> Result<(), Box<dyn Error>> {
    let k = 2u32;
    let max_rank = 4usize;
    let epsilon = 1e-3f64;

    let a = generate_3d_mesh_matrix(k, 42);
    let x = generate_random_vector(a.ncols(), 77);

    println!(
        "Wygenerowano macierz siatki 3D dla k={k}: rozmiar {}x{}",
        a.nrows(),
        a.ncols()
    );

    let h = compress_full_matrix(&a.view(), max_rank, epsilon)?;
    println!(
        "H-macierz: liście={}, głębokość={}, floaty={}/{}",
        h.leaf_count(),
        h.depth(),
        h.stored_floats(),
        a.len()
    );

    fs::create_dir_all("z4/output")?;
    let drawer_cfg = DrawerConfig {
        scale: 8,
        ..DrawerConfig::default()
    };
    let preview_path = "z4/output/example_hmatrix_k2.png";
    save_hmatrix_image(&h, preview_path, drawer_cfg)?;
    println!("Zapisano podgląd H-macierzy do: {preview_path}");

    let y = hmatrix_vec_mul(&h, &x.view());
    let vec_report = verify_hmatrix_vec_mul(&a.view(), &h, &x.view());
    println!(
        "H * x (len={}): ||Ax - Hx||_2^2 = {:.6e}, ||Ãx - Hx||_2^2 = {:.6e}",
        y.len(),
        vec_report.error_vs_original_sq,
        vec_report.error_vs_reconstructed_sq
    );

    let h_sq = hmatrix_square(&h, max_rank, epsilon)?;
    let mat_report = verify_hmatrix_square(&a.view(), &h, &h_sq);
    println!(
        "H^2 (liście={}, głębokość={}): ||A^2 - H^2||_F^2 = {:.6e}, ||Ã^2 - H^2||_F^2 = {:.6e}",
        h_sq.leaf_count(),
        h_sq.depth(),
        mat_report.error_vs_original_sq,
        mat_report.error_vs_reconstructed_sq
    );

    Ok(())
}
