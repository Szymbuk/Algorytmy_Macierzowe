use ndarray::{Array1, Array2, ArrayView2, s};
#[cfg(target_os = "linux")]
use ndarray_linalg::SVD;
use std::error::Error;
use std::path::Path;

/// Wynik obciętego rozkładu SVD dla bloku macierzy A (h × w):
/// A ≈ u * diag(sigma) * vt
/// - `u`:     macierz wymiaru h × k
/// - `sigma`: wektor k największych wartości osobliwych (malejąco)
/// - `vt`:    macierz wymiaru k × w
#[derive(Debug, Clone)]
pub struct TruncatedSvdResult {
    pub u: Array2<f64>,
    pub sigma: Array1<f64>,
    pub vt: Array2<f64>,
}

/// Wylicza wszystkie wartości osobliwe σ_1 ≥ σ_2 ≥ ... ≥ σ_min(h,w) dla całej macierzy.
/// Nie liczy macierzy U i V^T, dzięki czemu jest znacznie szybsze od pełnego SVD.
pub fn singular_values(matrix: &ArrayView2<f64>) -> Result<Array1<f64>, Box<dyn Error>> {
    #[cfg(target_os = "linux")]
    {
        let (_, sigma, _) = matrix.svd(false, false)?;
        Ok(sigma)
    }

    #[cfg(target_os = "windows")]
    {
        let (h, w) = matrix.dim();
        if h == 0 || w == 0 {
            return Ok(Array1::zeros(0));
        }
        let m = nalgebra::DMatrix::from_row_iterator(h, w, matrix.iter().copied());
        let svd = m.svd(false, false);
        let sigma_vec: Vec<f64> = svd.singular_values.iter().copied().collect();
        Ok(Array1::from_vec(sigma_vec))
    }
}

/// Wylicza częściowe (obcięte) SVD dla podbloku macierzy, zachowując `k` największych składowych.
/// Jeśli `k` przekracza mniejszy z wymiarów bloku, jest automatycznie przycinane do `min(h, w)`.
pub fn truncated_svd(
    block: &ArrayView2<f64>,
    k: usize,
) -> Result<TruncatedSvdResult, Box<dyn Error>> {
    #[cfg(target_os = "linux")]
    {
        let (u_opt, sigma, vt_opt) = block.svd(true, true)?;
        let u_full = u_opt.ok_or("SVD nie zwróciło macierzy U")?;
        let vt_full = vt_opt.ok_or("SVD nie zwróciło macierzy V^T")?;

        let actual_k = k.min(sigma.len());

        Ok(TruncatedSvdResult {
            u: u_full.slice(s![.., 0..actual_k]).to_owned(),
            sigma: sigma.slice(s![0..actual_k]).to_owned(),
            vt: vt_full.slice(s![0..actual_k, ..]).to_owned(),
        })
    }

    #[cfg(target_os = "windows")]
    {
        let (h, w) = block.dim();
        let m = nalgebra::DMatrix::from_row_iterator(h, w, block.iter().copied());
        let svd = m.svd(true, true);

        let u_na = svd.u.ok_or("nalgebra SVD nie zwróciło macierzy U")?;
        let vt_na = svd.v_t.ok_or("nalgebra SVD nie zwróciło macierzy V^T")?;

        let actual_k = k.min(svd.singular_values.len());

        // u_na ma wymiar (h, min(h, w)) -> bierzemy pierwsze actual_k kolumn
        let mut u = Array2::<f64>::zeros((h, actual_k));
        for r in 0..h {
            for c in 0..actual_k {
                u[[r, c]] = u_na[(r, c)];
            }
        }

        // vt_na ma wymiar (min(h, w), w) -> bierzemy pierwsze actual_k wierszy
        let mut vt = Array2::<f64>::zeros((actual_k, w));
        for r in 0..actual_k {
            for c in 0..w {
                vt[[r, c]] = vt_na[(r, c)];
            }
        }

        let sigma = Array1::from_vec(
            svd.singular_values
                .iter()
                .take(actual_k)
                .copied()
                .collect(),
        );

        Ok(TruncatedSvdResult { u, sigma, vt })
    }
}

/// Zapisuje wartości osobliwe dla kanałów H, S, V do pliku CSV (kolumny: index,H,S,V).
pub fn save_singular_values_csv<P: AsRef<Path>>(
    h_sigma: &Array1<f64>,
    s_sigma: &Array1<f64>,
    v_sigma: &Array1<f64>,
    path: P,
) -> Result<(), Box<dyn Error>> {
    let mut writer = csv::Writer::from_path(path)?;
    writer.write_record(["index", "H", "S", "V"])?;

    let n = h_sigma.len().min(s_sigma.len()).min(v_sigma.len());
    for i in 0..n {
        writer.write_record([
            (i + 1).to_string(),
            format!("{:.6}", h_sigma[i]),
            format!("{:.6}", s_sigma[i]),
            format!("{:.6}", v_sigma[i]),
        ])?;
    }
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_low_rank_matrix_singular_values() {
        // Macierz rzędu 2 o wymiarach 6x6: A = u1*v1^T + u2*v2^T
        let mut a = Array2::<f64>::zeros((6, 6));
        for i in 0..6 {
            for j in 0..6 {
                let x = (i + 1) as f64;
                let y = (j + 1) as f64;
                a[[i, j]] = x * y + (x * 0.5).sin() * (y * 0.5).cos();
            }
        }

        let sigma = singular_values(&a.view()).unwrap();
        assert_eq!(sigma.len(), 6);
        assert!(sigma[0] > 1.0);
        assert!(sigma[1] > 1e-3);
        // Od 3. wartości osobliwej (indeks 2) wszystko powinno być równe 0
        for i in 2..6 {
            assert!(
                sigma[i] < 1e-10,
                "Oczekiwano σ[{}] ≈ 0, otrzymano {}",
                i,
                sigma[i]
            );
        }
    }

    #[test]
    fn test_truncated_svd_reconstruction() {
        // Macierz 4x4 pełnego rzędu — sprawdzamy pełną rekonstrukcję dla k = 4
        let a = Array2::from_shape_vec(
            (4, 4),
            vec![
                3.0, 1.0, 2.0, 0.0,
                1.0, 4.0, 1.0, 2.0,
                2.0, 1.0, 5.0, 1.0,
                0.0, 2.0, 1.0, 6.0,
            ],
        )
            .unwrap();

        let res = truncated_svd(&a.view(), 4).unwrap();
        assert_eq!(res.u.dim(), (4, 4));
        assert_eq!(res.sigma.len(), 4);
        assert_eq!(res.vt.dim(), (4, 4));

        // Rekonstrukcja: A ≈ U * (diag(sigma) * Vt)
        let mut scaled_vt = res.vt.clone();
        for (i, mut row) in scaled_vt.rows_mut().into_iter().enumerate() {
            row *= res.sigma[i];
        }
        let reconstructed = res.u.dot(&scaled_vt);

        for i in 0..4 {
            for j in 0..4 {
                assert!(
                    (a[[i, j]] - reconstructed[[i, j]]).abs() < 1e-10,
                    "Błąd rekonstrukcji na [{}, {}]: {} vs {}",
                    i,
                    j,
                    a[[i, j]],
                    reconstructed[[i, j]]
                );
            }
        }
    }
}
