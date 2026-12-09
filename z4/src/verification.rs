use crate::hmat_vec::hmatrix_vec_mul;
use ndarray::{Array2, ArrayView1, ArrayView2};
use z3::{HNode, reconstruct_matrix};

/// Odtwarza gęstą macierz z drzewa H-macierzy (dekonstrukcja).
pub fn deconstruct_matrix(root: &HNode) -> Array2<f64> {
    reconstruct_matrix(root)
}

/// Oblicza sumę kwadratów różnic dwóch wektorów: `||a - b||_2^2 = Σ_i (a_i - b_i)^2`.
pub fn vec_squared_diff_norm(a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> f64 {
    assert_eq!(
        a.len(),
        b.len(),
        "Wektory muszą mieć równą długość ({} vs {})",
        a.len(),
        b.len()
    );
    a.iter().zip(b.iter()).map(|(&x, &y)| (x - y) * (x - y)).sum()
}

/// Oblicza kwadrat normy Frobeniusa różnicy dwóch macierzy:
/// `||A - B||_F^2 = Σ_{i,j} (A_{ij} - B_{ij})^2`.
pub fn matrix_frobenius_diff_sq(a: &ArrayView2<f64>, b: &ArrayView2<f64>) -> f64 {
    assert_eq!(
        a.dim(),
        b.dim(),
        "Macierze muszą mieć identyczne wymiary ({:?} vs {:?})",
        a.dim(),
        b.dim()
    );
    a.iter().zip(b.iter()).map(|(&x, &y)| (x - y) * (x - y)).sum()
}

/// Raport błędów mnożenia H-macierzy przez wektor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VecMulErrorReport {
    /// `||A * x - H * x||_2^2` — błąd przybliżenia względem oryginalnej macierzy `A`.
    pub error_vs_original_sq: f64,
    /// `||Ã * x - H * x||_2^2` — spójność `H * x` względem zdekonstruowanej macierzy `Ã`.
    pub error_vs_reconstructed_sq: f64,
}

/// Porównuje wynik mnożenia `H * x` z gęstym mnożeniem dla oryginału `A` oraz dekonstrukcji `Ã`.
pub fn verify_hmatrix_vec_mul(
    original: &ArrayView2<f64>,
    compressed: &HNode,
    x: &ArrayView1<f64>,
) -> VecMulErrorReport {
    let hx = hmatrix_vec_mul(compressed, x);
    let ax = original.dot(x);
    let a_tilde = deconstruct_matrix(compressed);
    let a_tilde_x = a_tilde.dot(x);

    VecMulErrorReport {
        error_vs_original_sq: vec_squared_diff_norm(&ax.view(), &hx.view()),
        error_vs_reconstructed_sq: vec_squared_diff_norm(&a_tilde_x.view(), &hx.view()),
    }
}

/// Raport błędów mnożenia H-macierzy przez samą siebie (`H^2`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatMulErrorReport {
    /// `||A^2 - H^2||_F^2` — błąd względem kwadratu oryginalnej macierzy `A`.
    pub error_vs_original_sq: f64,
    /// `||Ã^2 - H^2||_F^2` — błąd rekompresji względem kwadratu zdekonstruowanej macierzy `Ã`.
    pub error_vs_reconstructed_sq: f64,
}

/// Porównuje zdekonstruowaną macierz `H^2` z kwadratem oryginału `A^2` oraz dekonstrukcji `Ã^2`.
pub fn verify_hmatrix_square(
    original: &ArrayView2<f64>,
    compressed: &HNode,
    h_squared: &HNode,
) -> MatMulErrorReport {
    let a_sq = original.dot(original);
    let a_tilde = deconstruct_matrix(compressed);
    let a_tilde_sq = a_tilde.dot(&a_tilde);
    let h_sq_dense = deconstruct_matrix(h_squared);

    MatMulErrorReport {
        error_vs_original_sq: matrix_frobenius_diff_sq(&a_sq.view(), &h_sq_dense.view()),
        error_vs_reconstructed_sq: matrix_frobenius_diff_sq(&a_tilde_sq.view(), &h_sq_dense.view()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hmat_mul::hmatrix_square;
    use crate::mesh::{generate_3d_mesh_matrix, generate_random_vector};
    use ndarray::{arr1, arr2};
    use z3::compress_full_matrix;

    #[test]
    fn test_norm_formulas_exact() {
        let v1 = arr1(&[1.0, 2.0, 3.0]);
        let v2 = arr1(&[1.0, 4.0, 0.0]);
        // (0)^2 + (-2)^2 + (3)^2 = 13
        assert!((vec_squared_diff_norm(&v1.view(), &v2.view()) - 13.0).abs() < 1e-12);

        let m1 = arr2(&[[1.0, 2.0], [3.0, 4.0]]);
        let m2 = arr2(&[[2.0, 2.0], [1.0, 7.0]]);
        // (-1)^2 + 0^2 + 2^2 + (-3)^2 = 14
        assert!((matrix_frobenius_diff_sq(&m1.view(), &m2.view()) - 14.0).abs() < 1e-12);
    }

    #[test]
    fn test_verify_reports_on_mesh_k2() {
        let a = generate_3d_mesh_matrix(2, 42);
        let x = generate_random_vector(a.ncols(), 7);
        let h = compress_full_matrix(&a.view(), 8, 1e-5).unwrap();

        let vec_rep = verify_hmatrix_vec_mul(&a.view(), &h, &x.view());
        assert!(vec_rep.error_vs_reconstructed_sq < 1e-22);
        assert!(vec_rep.error_vs_original_sq >= 0.0);

        let h_sq = hmatrix_square(&h, 16, 1e-5).unwrap();
        let mat_rep = verify_hmatrix_square(&a.view(), &h, &h_sq);
        assert!(mat_rep.error_vs_reconstructed_sq < 1e-5);
        assert!(mat_rep.error_vs_original_sq >= 0.0);
    }
}
