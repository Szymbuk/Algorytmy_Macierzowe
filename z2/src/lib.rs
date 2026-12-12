pub mod invert_binet_strassen;
pub mod factorization_lu_binet_strassen;
pub mod invert_laderman;
pub use crate::invert_binet_strassen::{recursive_matrix_inversion};
pub use crate::factorization_lu_binet_strassen::{recursive_lu};
pub use crate::invert_laderman::{recursive_matrix_inversion_9block};
//use::z1::{generate_nxn_matrix,generate_seeded_matrix,generate_sizes, OperationCounter,Counter,EmptyCounter,binet_multiplication, strassen_multiplication,laderman_multiplication,dot_product,make_even};
pub use z1::*;
#[cfg(not(target_os = "windows"))]
pub use ndarray_linalg::{Factorize, Inverse};

#[cfg(target_os = "windows")]
pub trait NdarrayInverse {
    type Output;
    fn inv(&self) -> Result<Self::Output, &'static str>;
}

#[cfg(target_os = "windows")]
impl NdarrayInverse for Array2<f64> {
    type Output = Array2<f64>;

    fn inv(&self) -> Result<Self::Output, &'static str> {
        use nalgebra::DMatrix;

        let (nrows, ncols) = self.dim();
        if nrows != ncols {
            return Err("Macierz musi być kwadratowa, aby obliczyć odwrotność");
        }

        let std_view = self.as_standard_layout();
        // `nalgebra::DMatrix::from_column_slice` oczekuje danych po kolumnach (column-major).
        let col_major: Vec<f64> = std_view.t().iter().copied().collect();
        let na_mat = DMatrix::from_column_slice(nrows, ncols, &col_major);

        let inv_mat = na_mat
            .try_inverse()
            .ok_or("Macierz jest osobliwa i nie da się jej odwrócić")?;

        let mut out = Array2::<f64>::zeros((nrows, ncols));
        for r in 0..nrows {
            for c in 0..ncols {
                out[[r, c]] = inv_mat[(r, c)];
            }
        }
        Ok(out)
    }
}

#[derive(PartialEq, Eq, Clone, Copy)]
pub enum MatrixType {
    Normal, // Gęsta macierz ogólna (pełny Schur)
    Lower,  // Macierz dolnotrójkątna
    Upper,  // Macierz górnotrójkątna
}

#[derive(PartialEq, Eq, Clone, Copy)]
pub enum MultiplicationAlgorithm {
    Binet,
    Strassen,
    Laderman,
}

pub struct MatrixMultiplier<'a, C: OperationCounter> {
    counter: &'a mut C,
    algo: MultiplicationAlgorithm,
}

impl<'a, C: OperationCounter> MatrixMultiplier<'a, C> {
    pub fn new(counter: &'a mut C, algo: MultiplicationAlgorithm) -> Self {
        Self { counter, algo }
    }

    /// Jednolity interfejs do mnożenia – ukrywa wybór algorytmu i przekazywanie licznika
    pub fn multiply(&mut self, a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
        match self.algo {
            MultiplicationAlgorithm::Binet => binet_multiplication(a, b, self.counter),
            MultiplicationAlgorithm::Strassen => strassen_multiplication(a, b, self.counter),
            MultiplicationAlgorithm::Laderman => laderman_multiplication(a, b, self.counter),
        }
    }
}

pub fn make_divisible_by_3(a: &Array2<f64>) -> (Array2<f64>, bool, usize) {
    let n = a.nrows();
    let rem = n % 3;
    if rem == 0 {
        return (a.clone(), false, n);
    }
    let target_n = n + (3 - rem);
    let mut padded = Array2::eye(target_n);
    padded.slice_mut(s![0..n, 0..n]).assign(a);

    (padded, true, n)
}