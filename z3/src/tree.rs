use ndarray::{Array1, Array2};

/// Zakres indeksów prostokątnego bloku macierzy: wiersze `[t_min, t_max)`, kolumny `[s_min, s_max)`.
/// Używamy konwencji półotwartej (0-based), dzięki czemu podział na ćwiartki jest prosty i bez błędów off-by-one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockBounds {
    pub t_min: usize,
    pub t_max: usize,
    pub s_min: usize,
    pub s_max: usize,
}

impl BlockBounds {
    /// Tworzy granice obejmujące całą macierz o wymiarach `rows × cols`.
    pub fn full(rows: usize, cols: usize) -> Self {
        Self {
            t_min: 0,
            t_max: rows,
            s_min: 0,
            s_max: cols,
        }
    }

    pub fn height(&self) -> usize {
        self.t_max - self.t_min
    }

    pub fn width(&self) -> usize {
        self.s_max - self.s_min
    }

    /// Sprawdza, czy blok ma rozmiar co najmniej 2×2 i można go podzielić na 4 niepuste ćwiartki.
    pub fn can_split(&self) -> bool {
        self.height() >= 2 && self.width() >= 2
    }

    /// Dzieli blok na 4 ćwiartki: [lewa-górna, prawa-górna, lewa-dolna, prawa-dolna].
    pub fn split_quadrants(&self) -> [BlockBounds; 4] {
        let t_mid = (self.t_min + self.t_max) / 2;
        let s_mid = (self.s_min + self.s_max) / 2;

        [
            BlockBounds {
                t_min: self.t_min,
                t_max: t_mid,
                s_min: self.s_min,
                s_max: s_mid,
            },
            BlockBounds {
                t_min: self.t_min,
                t_max: t_mid,
                s_min: s_mid,
                s_max: self.s_max,
            },
            BlockBounds {
                t_min: t_mid,
                t_max: self.t_max,
                s_min: self.s_min,
                s_max: s_mid,
            },
            BlockBounds {
                t_min: t_mid,
                t_max: self.t_max,
                s_min: s_mid,
                s_max: self.s_max,
            },
        ]
    }
}

/// Rodzaj węzła w drzewie czwórkowym macierzy hierarchicznej (H-macierzy).
#[derive(Debug, Clone)]
pub enum NodeKind {
    /// Liść zerowy — blok zawiera same zera (lub wszystkie σ < ε), rank = 0.
    Zero,

    /// Liść skompresowany — blok przybliżony macierzami niskiego rzędu: A ≈ U * V,
    /// gdzie `u` ma wymiar `h × rank`, a `v = diag(sigma) * V^T` ma wymiar `rank × w`.
    Leaf {
        rank: usize,
        singular_values: Array1<f64>,
        u: Array2<f64>,
        v: Array2<f64>,
    },

    /// Węzeł wewnętrzny — blok podzielony rekurencyjnie na 4 ćwiartki.
    Internal {
        children: Box<[HNode; 4]>,
    },
}

/// Węzeł drzewa macierzy hierarchicznej.
#[derive(Debug, Clone)]
pub struct HNode {
    pub bounds: BlockBounds,
    pub kind: NodeKind,
}

impl HNode {
    /// Liczba wszystkich liści (`Zero` + `Leaf`) w poddrzewie.
    pub fn leaf_count(&self) -> usize {
        match &self.kind {
            NodeKind::Zero | NodeKind::Leaf { .. } => 1,
            NodeKind::Internal { children } => children.iter().map(HNode::leaf_count).sum(),
        }
    }

    /// Maksymalna głębokość poddrzewa (sam liść ma głębokość 0).
    pub fn depth(&self) -> usize {
        match &self.kind {
            NodeKind::Zero | NodeKind::Leaf { .. } => 0,
            NodeKind::Internal { children } => {
                1 + children.iter().map(HNode::depth).max().unwrap_or(0)
            }
        }
    }

    /// Liczba liczb zmiennoprzecinkowych przechowywanych w liściach poddrzewa:
    /// dla każdego liścia jest to `rank * (h + w)` (rozmiar U + rozmiar V).
    pub fn stored_floats(&self) -> usize {
        match &self.kind {
            NodeKind::Zero => 0,
            NodeKind::Leaf { rank, .. } => rank * (self.bounds.height() + self.bounds.width()),
            NodeKind::Internal { children } => children.iter().map(HNode::stored_floats).sum(),
        }
    }
}
