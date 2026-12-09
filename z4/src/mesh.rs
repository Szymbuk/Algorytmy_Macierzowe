use ndarray::{Array1, Array2};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

/// Zwraca wymiar macierzy `N = 2^(3k)` dla siatki trójwymiarowej `2^k × 2^k × 2^k`.
pub fn mesh_size(k: u32) -> usize {
    1usize << (3 * k)
}

/// Odwzorowuje współrzędne wierzchołka `(x, y, z)` siatki `side × side × side`
/// na indeks liniowy w macierzy.
pub fn vertex_index(x: usize, y: usize, z: usize, side: usize) -> usize {
    (x * side + y) * side + z
}

/// Generuje macierz o rozmiarze `2^(3k) × 2^(3k)` opisującą topologię trójwymiarowej
/// siatki zbudowanej z elementów sześciennych (26 sąsiadów przez wspólny sześcian + przekątna).
/// Niezerowe elementy są losowane deterministycznie w przedziale `[1e-8, 1.0)`.
pub fn generate_3d_mesh_matrix(k: u32, seed: u64) -> Array2<f64> {
    let side = 1usize << k;
    let n = mesh_size(k);
    let mut matrix = Array2::<f64>::zeros((n, n));
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    for x in 0..side {
        for y in 0..side {
            for z in 0..side {
                let row = vertex_index(x, y, z, side);
                for dx in -1isize..=1 {
                    let nx = x as isize + dx;
                    if nx < 0 || nx >= side as isize {
                        continue;
                    }
                    for dy in -1isize..=1 {
                        let ny = y as isize + dy;
                        if ny < 0 || ny >= side as isize {
                            continue;
                        }
                        for dz in -1isize..=1 {
                            let nz = z as isize + dz;
                            if nz < 0 || nz >= side as isize {
                                continue;
                            }
                            let col = vertex_index(nx as usize, ny as usize, nz as usize, side);
                            matrix[[row, col]] = rng.random_range(1e-8..1.0);
                        }
                    }
                }
            }
        }
    }

    matrix
}

/// Generuje deterministyczny wektor losowy długości `n` o wartościach w `[1e-8, 1.0)`.
pub fn generate_random_vector(n: usize, seed: u64) -> Array1<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut vec = Array1::<f64>::zeros(n);
    for val in vec.iter_mut() {
        *val = rng.random_range(1e-8..1.0);
    }
    vec
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mesh_dimensions() {
        let a1 = generate_3d_mesh_matrix(1, 42);
        assert_eq!(a1.dim(), (8, 8));

        let a2 = generate_3d_mesh_matrix(2, 42);
        assert_eq!(a2.dim(), (64, 64));
    }

    #[test]
    fn test_mesh_neighbor_counts_k2() {
        let k = 2;
        let side = 1usize << k; // 4
        let a = generate_3d_mesh_matrix(k, 123);

        let nnz_in_row = |x: usize, y: usize, z: usize| -> usize {
            let row = vertex_index(x, y, z, side);
            a.row(row).iter().filter(|&&v| v != 0.0).count()
        };

        // Wierzchołek narożny: 2*2*2 = 8 niezerowych wpisów
        assert_eq!(nnz_in_row(0, 0, 0), 8);
        // Wierzchołek krawędziowy: 2*2*3 = 12 niezerowych wpisów
        assert_eq!(nnz_in_row(0, 0, 1), 12);
        // Wierzchołek ścienny: 2*3*3 = 18 niezerowych wpisów
        assert_eq!(nnz_in_row(0, 1, 1), 18);
        // Wierzchołek wewnętrzny: 3*3*3 = 27 niezerowych wpisów
        assert_eq!(nnz_in_row(1, 1, 1), 27);
    }

    #[test]
    fn test_mesh_deterministic() {
        let a1 = generate_3d_mesh_matrix(2, 999);
        let a2 = generate_3d_mesh_matrix(2, 999);
        assert_eq!(a1, a2);

        let v1 = generate_random_vector(64, 999);
        let v2 = generate_random_vector(64, 999);
        assert_eq!(v1, v2);
    }
}
