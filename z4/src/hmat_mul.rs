use crate::hmat_vec::{hmatrix_transpose_vec_mul, hmatrix_vec_mul};
use ndarray::{Array2, ArrayView2, Axis, concatenate, s};
#[cfg(not(target_os = "windows"))]
use ndarray_linalg::QR;
use std::error::Error;
use z3::{BlockBounds, HNode, NodeKind, compress_matrix, truncated_svd};

/// Próg uznawania elementu lub wartości osobliwej za numeryczne zero (spójny z `z3`).
const ZERO_TOL: f64 = 1e-12;

/// Zwraca zredukowany rozkład QR (`Q` o wymiarach `m × k`, `R` o wymiarach `k × n`,
/// gdzie `k = min(m, n)`) dla macierzy `m` (`m × n`) w sposób niezależny od systemu.
#[cfg(not(target_os = "windows"))]
fn thin_qr(m: &ArrayView2<f64>) -> Result<(Array2<f64>, Array2<f64>), Box<dyn Error>> {
    let (rows, cols) = m.dim();
    let k = rows.min(cols);
    let (q_full, r_full) = m.to_owned().qr()?;
    let q = q_full.slice(s![.., 0..k]).to_owned();
    let r = r_full.slice(s![0..k, ..]).to_owned();
    Ok((q, r))
}

#[cfg(target_os = "windows")]
fn thin_qr(m: &ArrayView2<f64>) -> Result<(Array2<f64>, Array2<f64>), Box<dyn Error>> {
    use nalgebra::DMatrix;

    let (rows, cols) = m.dim();
    let k = rows.min(cols);

    // `ndarray` domyślnie przechowuje dane w układzie wierszowym (row-major),
    // więc transpozycja daje ciągły bufor kolumnowy (column-major) zgodny z `nalgebra`.
    let m_std = m.as_standard_layout();
    let col_major_data: Vec<f64> = m_std.t().iter().copied().collect();
    let na_mat = DMatrix::from_column_slice(rows, cols, &col_major_data);

    let qr = na_mat.qr();
    let q_full = qr.q();
    let r_full = qr.r();

    let mut q = Array2::<f64>::zeros((rows, k));
    for r_idx in 0..rows {
        for c_idx in 0..k {
            q[[r_idx, c_idx]] = q_full[(r_idx, c_idx)];
        }
    }

    let mut r = Array2::<f64>::zeros((k, cols));
    for r_idx in 0..k {
        for c_idx in 0..cols {
            r[[r_idx, c_idx]] = r_full[(r_idx, c_idx)];
        }
    }

    Ok((q, r))
}

fn is_zero_matrix(m: &ArrayView2<f64>) -> bool {
    m.iter().all(|&x| x.abs() <= ZERO_TOL)
}

fn make_internal_or_zero(bounds: BlockBounds, children: [HNode; 4]) -> HNode {
    if children.iter().all(|c| matches!(c.kind, NodeKind::Zero)) {
        HNode {
            bounds,
            kind: NodeKind::Zero,
        }
    } else {
        HNode {
            bounds,
            kind: NodeKind::Internal {
                children: Box::new(children),
            },
        }
    }
}

/// Dzieli parę czynników niskiego rzędu `(u, v)` na 4 ćwiartki i kompresuje rekurencyjnie.
fn split_and_compress_low_rank(
    bounds: BlockBounds,
    u: &ArrayView2<f64>,
    v: &ArrayView2<f64>,
    max_rank: usize,
    epsilon: f64,
) -> Result<HNode, Box<dyn Error>> {
    let [q1, q2, q3, q4] = bounds.split_quadrants();
    let t_mid_rel = q1.t_max - bounds.t_min;
    let s_mid_rel = q1.s_max - bounds.s_min;
    let h = bounds.height();
    let w = bounds.width();

    let u_top = u.slice(s![0..t_mid_rel, ..]);
    let u_bot = u.slice(s![t_mid_rel..h, ..]);
    let v_left = v.slice(s![.., 0..s_mid_rel]);
    let v_right = v.slice(s![.., s_mid_rel..w]);

    let c11 = compress_low_rank(q1, &u_top, &v_left, max_rank, epsilon)?;
    let c12 = compress_low_rank(q2, &u_top, &v_right, max_rank, epsilon)?;
    let c21 = compress_low_rank(q3, &u_bot, &v_left, max_rank, epsilon)?;
    let c22 = compress_low_rank(q4, &u_bot, &v_right, max_rank, epsilon)?;

    Ok(make_internal_or_zero(bounds, [c11, c12, c21, c22]))
}

/// Kompresuje lub rekompresuje blok zadany w postaci niskiego rzędu `U * V`
/// (gdzie `U` ma wymiar `h × r`, a `V` ma wymiar `r × w`) do węzła H-macierzy
/// bez rozwijania dużych bloków do postaci gęstej (poprzez rozkład QR + SVD).
fn compress_low_rank(
    bounds: BlockBounds,
    u: &ArrayView2<f64>,
    v: &ArrayView2<f64>,
    max_rank: usize,
    epsilon: f64,
) -> Result<HNode, Box<dyn Error>> {
    let (h, r) = u.dim();
    let (r_v, w) = v.dim();
    assert_eq!(r, r_v, "Niezgodne wymiary czynników U ({h}×{r}) i V ({r_v}×{w})");
    assert_eq!(h, bounds.height());
    assert_eq!(w, bounds.width());

    if h == 0 || w == 0 || r == 0 || is_zero_matrix(u) || is_zero_matrix(v) {
        return Ok(HNode {
            bounds,
            kind: NodeKind::Zero,
        });
    }

    // Szybka ścieżka QR-SVD dla r < h i r < w: unika tworzenia gęstej macierzy h × w
    if r < h && r < w {
        let (q_u, r_u) = thin_qr(u)?;
        let vt_view = v.t();
        let (q_v, r_v_qr) = thin_qr(&vt_view)?;
        let core = r_u.dot(&r_v_qr.t());

        let svd = truncated_svd(&core.view(), max_rank + 1)?;
        let admissible = svd.sigma.len() <= max_rank
            || svd.sigma[max_rank] < epsilon
            || !bounds.can_split();

        if admissible {
            let limit = max_rank.min(svd.sigma.len());
            let threshold = epsilon.max(ZERO_TOL);
            let rank = svd
                .sigma
                .slice(s![0..limit])
                .iter()
                .take_while(|&&s_val| s_val >= threshold)
                .count();

            if rank == 0 {
                return Ok(HNode {
                    bounds,
                    kind: NodeKind::Zero,
                });
            }

            let singular_values = svd.sigma.slice(s![0..rank]).to_owned();
            let u_new = q_u.dot(&svd.u.slice(s![.., 0..rank]));
            let mut v_new = svd.vt.slice(s![0..rank, ..]).dot(&q_v.t());
            for (i, mut row) in v_new.rows_mut().into_iter().enumerate() {
                row *= singular_values[i];
            }

            return Ok(HNode {
                bounds,
                kind: NodeKind::Leaf {
                    rank,
                    singular_values,
                    u: u_new,
                    v: v_new,
                },
            });
        }

        return split_and_compress_low_rank(bounds, u, v, max_rank, epsilon);
    }

    // Małe bloki (r >= h lub r >= w): bezpieczne utworzenie małej macierzy gęstej i SVD
    let dense = u.dot(v);
    if is_zero_matrix(&dense.view()) {
        return Ok(HNode {
            bounds,
            kind: NodeKind::Zero,
        });
    }

    let svd = truncated_svd(&dense.view(), max_rank + 1)?;
    let admissible = svd.sigma.len() <= max_rank
        || svd.sigma[max_rank] < epsilon
        || !bounds.can_split();

    if admissible {
        Ok(compress_matrix(bounds, &svd, max_rank, epsilon))
    } else {
        split_and_compress_low_rank(bounds, u, v, max_rank, epsilon)
    }
}

/// Dodaje macierz niskiego rzędu `U * V` do istniejącego węzła H-macierzy z rekompresją.
fn add_low_rank_to_node(
    node: &HNode,
    u: &ArrayView2<f64>,
    v: &ArrayView2<f64>,
    max_rank: usize,
    epsilon: f64,
) -> Result<HNode, Box<dyn Error>> {
    if is_zero_matrix(u) || is_zero_matrix(v) {
        return Ok(node.clone());
    }

    match &node.kind {
        NodeKind::Zero => compress_low_rank(node.bounds, u, v, max_rank, epsilon),
        NodeKind::Leaf { u: u1, v: v1, .. } => {
            let u_cat = concatenate(Axis(1), &[u1.view(), *u])?;
            let v_cat = concatenate(Axis(0), &[v1.view(), *v])?;
            compress_low_rank(node.bounds, &u_cat.view(), &v_cat.view(), max_rank, epsilon)
        }
        NodeKind::Internal { children } => {
            let t_mid_rel = (node.bounds.t_min + node.bounds.t_max) / 2 - node.bounds.t_min;
            let s_mid_rel = (node.bounds.s_min + node.bounds.s_max) / 2 - node.bounds.s_min;
            let h = node.bounds.height();
            let w = node.bounds.width();

            let u_top = u.slice(s![0..t_mid_rel, ..]);
            let u_bot = u.slice(s![t_mid_rel..h, ..]);
            let v_left = v.slice(s![.., 0..s_mid_rel]);
            let v_right = v.slice(s![.., s_mid_rel..w]);

            let c11 = add_low_rank_to_node(&children[0], &u_top, &v_left, max_rank, epsilon)?;
            let c12 = add_low_rank_to_node(&children[1], &u_top, &v_right, max_rank, epsilon)?;
            let c21 = add_low_rank_to_node(&children[2], &u_bot, &v_left, max_rank, epsilon)?;
            let c22 = add_low_rank_to_node(&children[3], &u_bot, &v_right, max_rank, epsilon)?;

            Ok(make_internal_or_zero(node.bounds, [c11, c12, c21, c22]))
        }
    }
}

/// Formatowane dodawanie dwóch H-macierzy o identycznym obszarze indeksów: `C = A ⊕ B`.
pub fn hmatrix_add(
    a: &HNode,
    b: &HNode,
    max_rank: usize,
    epsilon: f64,
) -> Result<HNode, Box<dyn Error>> {
    assert_eq!(
        a.bounds, b.bounds,
        "Dodawane H-macierze muszą mieć identyczne granice bloków"
    );

    match (&a.kind, &b.kind) {
        (NodeKind::Zero, NodeKind::Zero) => Ok(HNode {
            bounds: a.bounds,
            kind: NodeKind::Zero,
        }),
        (NodeKind::Zero, _) => Ok(b.clone()),
        (_, NodeKind::Zero) => Ok(a.clone()),
        (NodeKind::Leaf { u, v, .. }, _) => {
            add_low_rank_to_node(b, &u.view(), &v.view(), max_rank, epsilon)
        }
        (_, NodeKind::Leaf { u, v, .. }) => {
            add_low_rank_to_node(a, &u.view(), &v.view(), max_rank, epsilon)
        }
        (NodeKind::Internal { children: ac }, NodeKind::Internal { children: bc }) => {
            let c11 = hmatrix_add(&ac[0], &bc[0], max_rank, epsilon)?;
            let c12 = hmatrix_add(&ac[1], &bc[1], max_rank, epsilon)?;
            let c21 = hmatrix_add(&ac[2], &bc[2], max_rank, epsilon)?;
            let c22 = hmatrix_add(&ac[3], &bc[3], max_rank, epsilon)?;
            Ok(make_internal_or_zero(a.bounds, [c11, c12, c21, c22]))
        }
    }
}

/// Rekurencyjne mnożenie dwóch H-macierzy z rekompresją iloczynów: `C = A * B`.
pub fn hmatrix_mul(
    a: &HNode,
    b: &HNode,
    max_rank: usize,
    epsilon: f64,
) -> Result<HNode, Box<dyn Error>> {
    assert_eq!(
        a.bounds.width(),
        b.bounds.height(),
        "Niezgodne wymiary mnożonych H-macierzy: {}×{} i {}×{}",
        a.bounds.height(),
        a.bounds.width(),
        b.bounds.height(),
        b.bounds.width()
    );

    let out_bounds = BlockBounds {
        t_min: a.bounds.t_min,
        t_max: a.bounds.t_max,
        s_min: b.bounds.s_min,
        s_max: b.bounds.s_max,
    };

    match (&a.kind, &b.kind) {
        (NodeKind::Zero, _) | (_, NodeKind::Zero) => Ok(HNode {
            bounds: out_bounds,
            kind: NodeKind::Zero,
        }),
        (
            NodeKind::Leaf {
                u: u_a,
                v: v_a,
                rank: r_a,
                ..
            },
            NodeKind::Leaf {
                u: u_b,
                v: v_b,
                rank: r_b,
                ..
            },
        ) => {
            let m = v_a.dot(u_b);
            if *r_a <= *r_b {
                let v_new = m.dot(v_b);
                compress_low_rank(out_bounds, &u_a.view(), &v_new.view(), max_rank, epsilon)
            } else {
                let u_new = u_a.dot(&m);
                compress_low_rank(out_bounds, &u_new.view(), &v_b.view(), max_rank, epsilon)
            }
        }
        (
            NodeKind::Leaf {
                u: u_a,
                v: v_a,
                rank: r_a,
                ..
            },
            NodeKind::Internal { .. },
        ) => {
            let mut v_new = Array2::<f64>::zeros((*r_a, b.bounds.width()));
            for i in 0..*r_a {
                let row = hmatrix_transpose_vec_mul(b, &v_a.row(i));
                v_new.row_mut(i).assign(&row);
            }
            compress_low_rank(out_bounds, &u_a.view(), &v_new.view(), max_rank, epsilon)
        }
        (
            NodeKind::Internal { .. },
            NodeKind::Leaf {
                u: u_b,
                v: v_b,
                rank: r_b,
                ..
            },
        ) => {
            let mut u_new = Array2::<f64>::zeros((a.bounds.height(), *r_b));
            for j in 0..*r_b {
                let col = hmatrix_vec_mul(a, &u_b.column(j));
                u_new.column_mut(j).assign(&col);
            }
            compress_low_rank(out_bounds, &u_new.view(), &v_b.view(), max_rank, epsilon)
        }
        (NodeKind::Internal { children: ac }, NodeKind::Internal { children: bc }) => {
            let p11_a = hmatrix_mul(&ac[0], &bc[0], max_rank, epsilon)?;
            let p11_b = hmatrix_mul(&ac[1], &bc[2], max_rank, epsilon)?;
            let c11 = hmatrix_add(&p11_a, &p11_b, max_rank, epsilon)?;

            let p12_a = hmatrix_mul(&ac[0], &bc[1], max_rank, epsilon)?;
            let p12_b = hmatrix_mul(&ac[1], &bc[3], max_rank, epsilon)?;
            let c12 = hmatrix_add(&p12_a, &p12_b, max_rank, epsilon)?;

            let p21_a = hmatrix_mul(&ac[2], &bc[0], max_rank, epsilon)?;
            let p21_b = hmatrix_mul(&ac[3], &bc[2], max_rank, epsilon)?;
            let c21 = hmatrix_add(&p21_a, &p21_b, max_rank, epsilon)?;

            let p22_a = hmatrix_mul(&ac[2], &bc[1], max_rank, epsilon)?;
            let p22_b = hmatrix_mul(&ac[3], &bc[3], max_rank, epsilon)?;
            let c22 = hmatrix_add(&p22_a, &p22_b, max_rank, epsilon)?;

            Ok(make_internal_or_zero(out_bounds, [c11, c12, c21, c22]))
        }
    }
}

/// Mnoży H-macierz przez samą siebie: `H^2 = H * H`.
pub fn hmatrix_square(
    root: &HNode,
    max_rank: usize,
    epsilon: f64,
) -> Result<HNode, Box<dyn Error>> {
    hmatrix_mul(root, root, max_rank, epsilon)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::generate_3d_mesh_matrix;
    use ndarray::Array1;
    use z3::{compress_full_matrix, reconstruct_matrix};

    fn frobenius_diff_sq(a: &ArrayView2<f64>, b: &ArrayView2<f64>) -> f64 {
        a.iter().zip(b.iter()).map(|(&x, &y)| (x - y) * (x - y)).sum()
    }

    fn make_rank1_leaf(bounds: BlockBounds, val: f64) -> HNode {
        let h = bounds.height();
        let w = bounds.width();
        let u = Array2::from_elem((h, 1), 1.0);
        let v = Array2::from_elem((1, w), val);
        HNode {
            bounds,
            kind: NodeKind::Leaf {
                rank: 1,
                singular_values: Array1::from_vec(vec![val * ((h * w) as f64).sqrt()]),
                u,
                v,
            },
        }
    }

    #[test]
    fn test_mul_with_zero_gives_zero() {
        let a = generate_3d_mesh_matrix(1, 5);
        let h = compress_full_matrix(&a.view(), 4, 1e-3).unwrap();
        let zero = HNode {
            bounds: h.bounds,
            kind: NodeKind::Zero,
        };

        let prod1 = hmatrix_mul(&h, &zero, 4, 1e-3).unwrap();
        let prod2 = hmatrix_mul(&zero, &h, 4, 1e-3).unwrap();
        assert!(matches!(prod1.kind, NodeKind::Zero));
        assert!(matches!(prod2.kind, NodeKind::Zero));
    }

    #[test]
    fn test_all_node_kind_combinations() {
        let bounds = BlockBounds::full(8, 8);
        let leaf = make_rank1_leaf(bounds, 0.5);

        let a = generate_3d_mesh_matrix(1, 17);
        let internal = compress_full_matrix(&a.view(), 2, 1e-3).unwrap();
        assert!(matches!(internal.kind, NodeKind::Internal { .. }));

        let leaf_dense = reconstruct_matrix(&leaf);
        let int_dense = reconstruct_matrix(&internal);

        // Leaf * Leaf
        let ll = hmatrix_mul(&leaf, &leaf, 8, 1e-10).unwrap();
        let ll_err = frobenius_diff_sq(&reconstruct_matrix(&ll).view(), &leaf_dense.dot(&leaf_dense).view());
        assert!(ll_err < 1e-20, "Leaf*Leaf err={ll_err}");

        // Leaf * Internal
        let li = hmatrix_mul(&leaf, &internal, 8, 1e-10).unwrap();
        let li_err = frobenius_diff_sq(&reconstruct_matrix(&li).view(), &leaf_dense.dot(&int_dense).view());
        assert!(li_err < 1e-20, "Leaf*Internal err={li_err}");

        // Internal * Leaf
        let il = hmatrix_mul(&internal, &leaf, 8, 1e-10).unwrap();
        let il_err = frobenius_diff_sq(&reconstruct_matrix(&il).view(), &int_dense.dot(&leaf_dense).view());
        assert!(il_err < 1e-20, "Internal*Leaf err={il_err}");

        // Internal * Internal
        let ii = hmatrix_mul(&internal, &internal, 8, 1e-10).unwrap();
        let ii_err = frobenius_diff_sq(&reconstruct_matrix(&ii).view(), &int_dense.dot(&int_dense).view());
        assert!(ii_err < 1e-18, "Internal*Internal err={ii_err}");
    }

    #[test]
    fn test_hmatrix_add_mesh_k2() {
        let a1 = generate_3d_mesh_matrix(2, 10);
        let a2 = generate_3d_mesh_matrix(2, 20);
        let h1 = compress_full_matrix(&a1.view(), 8, 1e-6).unwrap();
        let h2 = compress_full_matrix(&a2.view(), 8, 1e-6).unwrap();

        let sum_h = hmatrix_add(&h1, &h2, 16, 1e-9).unwrap();
        let sum_rec = reconstruct_matrix(&sum_h);
        let ref_sum = reconstruct_matrix(&h1) + reconstruct_matrix(&h2);

        let err = frobenius_diff_sq(&sum_rec.view(), &ref_sum.view());
        assert!(err < 1e-10, "Błąd dodawania H1 + H2: {err}");
    }

    #[test]
    fn test_hmatrix_square_k1_and_k2() {
        for k in [1u32, 2u32] {
            let a = generate_3d_mesh_matrix(k, 42);
            let h = compress_full_matrix(&a.view(), 8, 1e-6).unwrap();
            let a_tilde = reconstruct_matrix(&h);

            let h_sq_fine = hmatrix_square(&h, 16, 1e-6).unwrap();
            let rec_sq_fine = reconstruct_matrix(&h_sq_fine);
            let ref_tilde_sq = a_tilde.dot(&a_tilde);

            let err_vs_tilde = frobenius_diff_sq(&rec_sq_fine.view(), &ref_tilde_sq.view());
            assert!(
                err_vs_tilde < 1e-6,
                "k={k}: ||Ã^2 - H^2||_F^2 = {err_vs_tilde} zbyt duży"
            );

            let h_sq_coarse = hmatrix_square(&h, 2, 1e-1).unwrap();
            let rec_sq_coarse = reconstruct_matrix(&h_sq_coarse);
            let a_sq = a.dot(&a);

            let err_fine_vs_orig = frobenius_diff_sq(&a_sq.view(), &rec_sq_fine.view());
            let err_coarse_vs_orig = frobenius_diff_sq(&a_sq.view(), &rec_sq_coarse.view());
            assert!(
                err_fine_vs_orig < err_coarse_vs_orig,
                "k={k}: dokładniejsza rekompresja powinna dać mniejszy błąd ({err_fine_vs_orig} vs {err_coarse_vs_orig})"
            );
        }
    }
}