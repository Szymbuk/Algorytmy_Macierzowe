use crate::tree::{HNode, NodeKind};
use image::{GrayImage, Luma};
use std::error::Error;
use std::path::Path;

/// Konfiguracja wyglądu wizualizacji macierzy hierarchicznej.
#[derive(Debug, Clone, Copy)]
pub struct DrawerConfig {
    /// Mnożnik skali obrazu (1 = 1:1 z rozmiarem macierzy, 2 = 2x większy podgląd).
    pub scale: usize,
    /// Grubość linii (w pikselach przed skalowaniem) dla liścia `Zero` (rank = 0).
    pub zero_rank_thickness: usize,
    /// Bazowa grubość linii dla rank = 1.
    pub base_thickness: usize,
    /// Ile pikseli grubości dodawać za każdy kolejny stopień rzędu powyżej 1.
    pub thickness_per_rank: usize,
}

impl Default for DrawerConfig {
    fn default() -> Self {
        Self {
            scale: 1,
            zero_rank_thickness: 1,
            base_thickness: 1,
            thickness_per_rank: 1,
        }
    }
}

/// Renderuje drzewo H-macierzy jako obraz w skali szarości (białe tło, czarne ramki liści).
/// Grubość ramki każdego liścia odzwierciedla jego efektywny `rank`.
pub fn draw_hmatrix(root: &HNode, config: DrawerConfig) -> GrayImage {
    let scale = config.scale.max(1);
    let width = (root.bounds.width() * scale) as u32;
    let height = (root.bounds.height() * scale) as u32;

    // Białe płótno (255)
    let mut img = GrayImage::from_pixel(width, height, Luma([255]));
    draw_node(root, root.bounds.t_min, root.bounds.s_min, config, &mut img);
    img
}

/// Zapisuje wizualizację drzewa H-macierzy bezpośrednio do pliku PNG.
pub fn save_hmatrix_image<P: AsRef<Path>>(
    root: &HNode,
    path: P,
    config: DrawerConfig,
) -> Result<(), Box<dyn Error>> {
    let img = draw_hmatrix(root, config);
    img.save(path)?;
    Ok(())
}

fn draw_node(
    node: &HNode,
    t_offset: usize,
    s_offset: usize,
    config: DrawerConfig,
    img: &mut GrayImage,
) {
    match &node.kind {
        NodeKind::Zero => {
            draw_leaf_border(
                node,
                t_offset,
                s_offset,
                config.zero_rank_thickness,
                160, // lekko szara cienka linia odróżniająca blok zerowy od rank = 1
                config.scale.max(1),
                img,
            );
        }
        NodeKind::Leaf { rank, .. } => {
            let thickness = config.base_thickness
                + rank.saturating_sub(1) * config.thickness_per_rank;
            draw_leaf_border(
                node,
                t_offset,
                s_offset,
                thickness,
                0, // czarna linia dla rzędów >= 1
                config.scale.max(1),
                img,
            );
        }
        NodeKind::Internal { children } => {
            for child in children.iter() {
                draw_node(child, t_offset, s_offset, config, img);
            }
        }
    }
}

fn draw_leaf_border(
    node: &HNode,
    t_offset: usize,
    s_offset: usize,
    raw_thickness: usize,
    color: u8,
    scale: usize,
    img: &mut GrayImage,
) {
    if raw_thickness == 0 {
        return;
    }

    // Uwaga na osie: kolumny (s) -> X, wiersze (t) -> Y
    let x0 = (node.bounds.s_min - s_offset) * scale;
    let x1 = (node.bounds.s_max - s_offset) * scale;
    let y0 = (node.bounds.t_min - t_offset) * scale;
    let y1 = (node.bounds.t_max - t_offset) * scale;

    let w = x1.saturating_sub(x0);
    let h = y1.saturating_sub(y0);
    if w == 0 || h == 0 {
        return;
    }

    // Przycinamy grubość do połowy mniejszego boku (jeśli blok jest bardzo mały,
    // górna i dolna / lewa i prawa krawędź spotkają się w środku, zamalowując go)
    let t = (raw_thickness * scale).min(w.div_ceil(2)).min(h.div_ceil(2));
    let pixel = Luma([color]);

    // Górna krawędź (reprezentująca rank)
    for y in y0..(y0 + t) {
        for x in x0..x1 {
            img.put_pixel(x as u32, y as u32, pixel);
        }
    }

    // Lewa krawędź (reprezentująca rank)
    for y in y0..y1 {
        for x in x0..(x0 + t) {
            img.put_pixel(x as u32, y as u32, pixel);
        }
    }

    // Cienkie szare obramowanie całego bloku (1 px, bez zamazywania pasa rangi na górze i po lewej)
    let outline_px = Luma([140]);
    let y_bottom = y1.saturating_sub(1);
    let x_right = x1.saturating_sub(1);

    // Dolna krawędź
    for x in x0..x1 {
        img.put_pixel(x as u32, y_bottom as u32, outline_px);
    }
    // Prawa krawędź
    for y in y0..y1 {
        img.put_pixel(x_right as u32, y as u32, outline_px);
    }
    // Górna i lewa obwódka (tylko po zewnętrznej stronie lub w miejscach niepokrytych przez pas rangi)
    if t == 0 {
        for x in x0..x1 {
            img.put_pixel(x as u32, y0 as u32, outline_px);
        }
        for y in y0..y1 {
            img.put_pixel(x0 as u32, y as u32, outline_px);
        }
    }
}