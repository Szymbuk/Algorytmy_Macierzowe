pub mod hmat_mul;
pub mod hmat_vec;
pub mod mesh;
pub mod verification;

pub use crate::hmat_mul::{hmatrix_add, hmatrix_mul, hmatrix_square};
pub use crate::hmat_vec::{hmatrix_transpose_vec_mul, hmatrix_vec_mul};
pub use crate::mesh::{
    generate_3d_mesh_matrix, generate_random_vector, mesh_size, vertex_index,
};
pub use crate::verification::{
    MatMulErrorReport, VecMulErrorReport, deconstruct_matrix, matrix_frobenius_diff_sq,
    vec_squared_diff_norm, verify_hmatrix_square, verify_hmatrix_vec_mul,
};

pub use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
pub use z3::{
    BlockBounds, DrawerConfig, HNode, NodeKind, compress_full_matrix, draw_hmatrix,
    reconstruct_matrix, save_hmatrix_image,
};
