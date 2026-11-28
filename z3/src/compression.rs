use crate::svd::{TruncatedSvdResult, truncated_svd};
use crate::tree::{BlockBounds, HNode, NodeKind};
use ndarray::{Array2, ArrayView2, s};
use std::error::Error;

/// Próg uznawania elementu lub wartości osobliwej za numeryczne zero.
const ZERO_TOL: f64 = 1e-12;

/// Punkt wejścia: kompresuje całą macierz do drzewa H-macierzy dla parametrów `(max_rank, epsilon)`.
pub fn compress_full_matrix(
    matrix: &ArrayView2<f64>,
    max_rank: usize,
    epsilon: f64,
) -> Result<HNode, Box<dyn Error>> {
    let (rows, cols) = matrix.dim();
    let bounds = BlockBounds::full(rows, cols);
    create_tree(matrix, bounds, max_rank, epsilon)
}

/// Rekurencyjny algorytm `CreateTree(t_min, t_max, s_min, s_max, r, ε)`:
/// 1. Jeśli blok składa się z samych zer → liść `Zero` (rank = 0).
/// 2. Obliczamy `truncated_svd(blok, r + 1)`.
/// 3. Warunek dopuszczalności: jeśli `σ_{r+1} < ε` (lub blok ma już wymiar `<= r` / nie da się go podzielić)
///    → tworzymy skompresowany liść przez `compress_matrix`.
/// 4. W przeciwnym razie dzielimy blok na 4 ćwiartki i wywołujemy `create_tree` rekurencyjnie.
pub fn create_tree(
    matrix: &ArrayView2<f64>,
    bounds: BlockBounds,
    max_rank: usize,
    epsilon: f64,
) -> Result<HNode, Box<dyn Error>> {
    let block = matrix.slice(s![bounds.t_min..bounds.t_max, bounds.s_min..bounds.s_max]);

    // 1. Szybka obsługa bloku zerowego
    if block.iter().all(|&x| x.abs() <= ZERO_TOL) {
        return Ok(HNode {
            bounds,
            kind: NodeKind::Zero,
        });
    }

    // 2. Częściowe SVD dla (r + 1) składowych
    let svd = truncated_svd(&block, max_rank + 1)?;

    // 3. Warunek dopuszczalności:
    //    - brak (r+1)-szej wartości osobliwej (bo min(h, w) <= r), LUB
    //    - σ_{r+1} < ε (w 0-based indeksowaniu: sigma[max_rank] < epsilon), LUB
    //    - bloku nie można już podzielić na 4 ćwiartki
    let admissible = svd.sigma.len() <= max_rank
        || svd.sigma[max_rank] < epsilon
        || !bounds.can_split();

    if admissible {
        Ok(compress_matrix(bounds, &svd, max_rank, epsilon))
    } else {
        // 4. Rekurencyjny podział na 4 ćwiartki
        let [q1, q2, q3, q4] = bounds.split_quadrants();
        let children = Box::new([
            create_tree(matrix, q1, max_rank, epsilon)?,
            create_tree(matrix, q2, max_rank, epsilon)?,
            create_tree(matrix, q3, max_rank, epsilon)?,
            create_tree(matrix, q4, max_rank, epsilon)?,
        ]);

        Ok(HNode {
            bounds,
            kind: NodeKind::Internal { children },
        })
    }
}

/// Obsługa liścia `CompressMatrix(bounds, U, D, V, r, ε)`:
/// Wyznacza rzeczywisty (efektywny) rząd liścia — odrzuca wartości osobliwe mniejsze od `epsilon`
/// (i numeryczne zera), zachowując co najwyżej `max_rank` składowych.
/// Zapisuje:
/// - `u = U[:, 0..rank]`
/// - `v = diag(σ[0..rank]) * V^T[0..rank, :]`
pub fn compress_matrix(
    bounds: BlockBounds,
    svd: &TruncatedSvdResult,
    max_rank: usize,
    epsilon: f64,
) -> HNode {
    let limit = max_rank.min(svd.sigma.len());
    let threshold = epsilon.max(ZERO_TOL);

    // Efektywny rząd: liczba σ_i >= threshold (co najwyżej `limit`)
    let rank = svd
        .sigma
        .slice(s![0..limit])
        .iter()
        .take_while(|&&s_val| s_val >= threshold)
        .count();

    if rank == 0 {
        return HNode {
            bounds,
            kind: NodeKind::Zero,
        };
    }

    let singular_values = svd.sigma.slice(s![0..rank]).to_owned();
    let u = svd.u.slice(s![.., 0..rank]).to_owned();

    // V = D(0..rank, 0..rank) * V^T(0..rank, *)
    let mut v = svd.vt.slice(s![0..rank, ..]).to_owned();
    for (i, mut row) in v.rows_mut().into_iter().enumerate() {
        row *= singular_values[i];
    }

    HNode {
        bounds,
        kind: NodeKind::Leaf {
            rank,
            singular_values,
            u,
            v,
        },
    }
}

/// Odtwarza gęstą macierz z drzewa H-macierzy (dekompresja).
pub fn reconstruct_matrix(root: &HNode) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((root.bounds.height(), root.bounds.width()));
    fill_reconstructed(root, root.bounds.t_min, root.bounds.s_min, &mut out);
    out
}

fn fill_reconstructed(node: &HNode, t_offset: usize, s_offset: usize, out: &mut Array2<f64>) {
    match &node.kind {
        NodeKind::Zero => {
            // Macierz `out` jest już wyzerowana
        }
        NodeKind::Leaf { u, v, .. } => {
            let approx = u.dot(v);
            let t0 = node.bounds.t_min - t_offset;
            let t1 = node.bounds.t_max - t_offset;
            let s0 = node.bounds.s_min - s_offset;
            let s1 = node.bounds.s_max - s_offset;
            out.slice_mut(s![t0..t1, s0..s1]).assign(&approx);
        }
        NodeKind::Internal { children } => {
            for child in children.iter() {
                fill_reconstructed(child, t_offset, s_offset, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_zero_matrix_produces_single_zero_leaf() {
        let zeros = Array2::<f64>::zeros((16, 16));
        let tree = compress_full_matrix(&zeros.view(), 2, 0.1).unwrap();

        assert!(matches!(tree.kind, NodeKind::Zero));
        assert_eq!(tree.leaf_count(), 1);
        assert_eq!(tree.stored_floats(), 0);

        let rec = reconstruct_matrix(&tree);
        assert_eq!(rec, zeros);
    }

    #[test]
    fn test_rank_one_matrix_compresses_at_root() {
        // Macierz stała (rzędu 1): σ_1 > 0, σ_2 = 0 → kompresja od razu w korzeniu
        let mat = Array2::<f64>::from_elem((16, 16), 0.75);
        let tree = compress_full_matrix(&mat.view(), 4, 1e-6).unwrap();

        match &tree.kind {
            NodeKind::Leaf { rank, .. } => assert_eq!(*rank, 1),
            other => panic!("Oczekiwano pojedynczego liścia rzędu 1, otrzymano: {:?}", other),
        }
        assert_eq!(tree.depth(), 0);
        assert_eq!(tree.stored_floats(), 1 * (16 + 16));

        let rec = reconstruct_matrix(&tree);
        let max_err = (&mat - &rec)
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-10, "Zbyt duży błąd rekonstrukcji: {max_err}");
    }

    #[test]
    fn test_smaller_epsilon_reduces_reconstruction_error() {
        // Macierz 16x16 o bogatych wartościach (niebanalne podziały)
        let mut mat = Array2::<f64>::zeros((16, 16));
        for i in 0..16 {
            for j in 0..16 {
                mat[[i, j]] = ((i * j) as f64 * 0.2).sin().abs()
                    + if i == j { 1.0 } else { 0.0 };
            }
        }

        let tree_coarse = compress_full_matrix(&mat.view(), 2, 1.5).unwrap();
        let tree_fine = compress_full_matrix(&mat.view(), 2, 0.05).unwrap();

        let err_coarse: f64 = (&mat - &reconstruct_matrix(&tree_coarse))
            .iter()
            .map(|x| x * x)
            .sum::<f64>()
            .sqrt();
        let err_fine: f64 = (&mat - &reconstruct_matrix(&tree_fine))
            .iter()
            .map(|x| x * x)
            .sum::<f64>()
            .sqrt();

        assert!(
            err_fine < err_coarse,
            "Mniejsze ε powinno dać mniejszy błąd: fine={err_fine} vs coarse={err_coarse}"
        );
        assert!(tree_fine.leaf_count() >= tree_coarse.leaf_count());
    }
}
