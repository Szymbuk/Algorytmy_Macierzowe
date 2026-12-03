pub mod bitmap;
pub mod compression;
pub mod svd;
pub mod tree;
pub mod drawer;

pub use crate::bitmap::{HsvMatrices, hsv_to_rgb, rgb_to_hsv};
pub use crate::compression::{compress_full_matrix, compress_matrix, create_tree, reconstruct_matrix};
pub use crate::svd::{TruncatedSvdResult, save_singular_values_csv, singular_values, truncated_svd};
pub use crate::tree::{BlockBounds, HNode, NodeKind};
pub use crate::drawer::*;
pub use ndarray::{Array1, Array2, ArrayView2};
