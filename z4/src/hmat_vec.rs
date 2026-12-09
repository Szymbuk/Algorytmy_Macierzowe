use ndarray::{Array1, ArrayView1, ArrayViewMut1, s};
use z3::{HNode, NodeKind};

/// Rekurencyjnie oblicza iloczyn H-macierzy przez wektor: `y = H * x`.
pub fn hmatrix_vec_mul(root: &HNode, x: &ArrayView1<f64>) -> Array1<f64> {
    assert_eq!(
        x.len(),
        root.bounds.width(),
        "Długość wektora x ({}) musi odpowiadać szerokości H-macierzy ({})",
        x.len(),
        root.bounds.width()
    );

    let mut y = Array1::<f64>::zeros(root.bounds.height());
    hmatrix_vec_mul_rec(root, root.bounds.t_min, root.bounds.s_min, x, &mut y.view_mut());
    y
}

fn hmatrix_vec_mul_rec(
    node: &HNode,
    t_offset: usize,
    s_offset: usize,
    x: &ArrayView1<f64>,
    y: &mut ArrayViewMut1<f64>,
) {
    match &node.kind {
        NodeKind::Zero => {}
        NodeKind::Leaf { u, v, .. } => {
            let t0 = node.bounds.t_min - t_offset;
            let t1 = node.bounds.t_max - t_offset;
            let s0 = node.bounds.s_min - s_offset;
            let s1 = node.bounds.s_max - s_offset;

            let x_sub = x.slice(s![s0..s1]);
            let tmp = v.dot(&x_sub);
            let contrib = u.dot(&tmp);
            let mut y_sub = y.slice_mut(s![t0..t1]);
            y_sub += &contrib;
        }
        NodeKind::Internal { children } => {
            for child in children.iter() {
                hmatrix_vec_mul_rec(child, t_offset, s_offset, x, y);
            }
        }
    }
}

/// Rekurencyjnie oblicza iloczyn transponowanej H-macierzy przez wektor: `y = H^T * w`.
/// Równoważnie oblicza wektor wierszowy `(w^T * H)^T`, co jest wykorzystywane
/// przy mnożeniu `Leaf * Internal` w `hmat_mul`.
pub fn hmatrix_transpose_vec_mul(root: &HNode, w: &ArrayView1<f64>) -> Array1<f64> {
    assert_eq!(
        w.len(),
        root.bounds.height(),
        "Długość wektora w ({}) musi odpowiadać wysokości H-macierzy ({})",
        w.len(),
        root.bounds.height()
    );

    let mut y = Array1::<f64>::zeros(root.bounds.width());
    hmatrix_transpose_vec_mul_rec(root, root.bounds.t_min, root.bounds.s_min, w, &mut y.view_mut());
    y
}

fn hmatrix_transpose_vec_mul_rec(
    node: &HNode,
    t_offset: usize,
    s_offset: usize,
    w: &ArrayView1<f64>,
    y: &mut ArrayViewMut1<f64>,
) {
    match &node.kind {
        NodeKind::Zero => {}
        NodeKind::Leaf { u, v, .. } => {
            let t0 = node.bounds.t_min - t_offset;
            let t1 = node.bounds.t_max - t_offset;
            let s0 = node.bounds.s_min - s_offset;
            let s1 = node.bounds.s_max - s_offset;

            let w_sub = w.slice(s![t0..t1]);
            let tmp = u.t().dot(&w_sub);
            let contrib = v.t().dot(&tmp);
            let mut y_sub = y.slice_mut(s![s0..s1]);
            y_sub += &contrib;
        }
        NodeKind::Internal { children } => {
            for child in children.iter() {
                hmatrix_transpose_vec_mul_rec(child, t_offset, s_offset, w, y);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{generate_3d_mesh_matrix, generate_random_vector};
    use z3::{BlockBounds, compress_full_matrix, reconstruct_matrix};

    fn squared_diff_sum(a: &ArrayView1<f64>, b: &ArrayView1<f64>) -> f64 {
        a.iter().zip(b.iter()).map(|(&x, &y)| (x - y) * (x - y)).sum()
    }

    #[test]
    fn test_zero_tree_vec_mul() {
        let zero_node = HNode {
            bounds: BlockBounds::full(16, 16),
            kind: NodeKind::Zero,
        };
        let x = generate_random_vector(16, 1);
        let y = hmatrix_vec_mul(&zero_node, &x.view());
        assert!(y.iter().all(|&v| v == 0.0));

        let yt = hmatrix_transpose_vec_mul(&zero_node, &x.view());
        assert!(yt.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_hmatrix_vec_mul_matches_reconstructed_k1_k2() {
        for k in [1u32, 2u32] {
            let a = generate_3d_mesh_matrix(k, 42);
            let h = compress_full_matrix(&a.view(), 4, 1e-3).unwrap();
            let a_tilde = reconstruct_matrix(&h);
            let x = generate_random_vector(a.ncols(), 77);

            let y_h = hmatrix_vec_mul(&h, &x.view());
            let y_ref = a_tilde.dot(&x);
            let err_sq = squared_diff_sum(&y_h.view(), &y_ref.view());
            assert!(
                err_sq < 1e-22,
                "k={k}: błąd H*x względem Ã*x wyniósł {err_sq}"
            );

            let wt_h = hmatrix_transpose_vec_mul(&h, &x.view());
            let wt_ref = a_tilde.t().dot(&x);
            let err_t_sq = squared_diff_sum(&wt_h.view(), &wt_ref.view());
            assert!(
                err_t_sq < 1e-22,
                "k={k}: błąd H^T*w względem Ã^T*w wyniósł {err_t_sq}"
            );
        }
    }

    #[test]
    fn test_subtree_with_nonzero_offsets() {
        let a = generate_3d_mesh_matrix(2, 11);
        let h = compress_full_matrix(&a.view(), 2, 1e-3).unwrap();
        let NodeKind::Internal { children } = &h.kind else {
            panic!("Oczekiwano węzła Internal dla macierzy 64x64 przy r=2, eps=1e-3");
        };

        // Wybieramy dolną-prawą ćwiartkę (ma niezerowe t_min i s_min)
        let child = &children[3];
        assert!(child.bounds.t_min > 0 && child.bounds.s_min > 0);

        let sub_dense = reconstruct_matrix(child);
        let x_sub = generate_random_vector(child.bounds.width(), 55);
        let y_sub = hmatrix_vec_mul(child, &x_sub.view());
        let y_ref = sub_dense.dot(&x_sub);
        let err_sq = squared_diff_sum(&y_sub.view(), &y_ref.view());
        assert!(err_sq < 1e-22, "Błąd dla poddrzewa z offsetami: {err_sq}");
    }
}
