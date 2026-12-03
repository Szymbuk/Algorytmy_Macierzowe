use image::imageops::FilterType;
use image::{DynamicImage, GrayImage, Rgb, RgbImage};
use ndarray::Array2;
use std::error::Error;
use std::path::Path;

/// Trzy macierze kanałów HSV znormalizowane do przedziału [0.0, 1.0].
/// - `h` (Hue / barwa):       [0.0, 1.0] (odpowiada kątowi 0°..360°)
/// - `s` (Saturation / nasyc.): [0.0, 1.0]
/// - `v` (Value / jasność):   [0.0, 1.0]
#[derive(Debug, Clone)]
pub struct HsvMatrices {
    pub h: Array2<f64>,
    pub s: Array2<f64>,
    pub v: Array2<f64>,
}

impl HsvMatrices {
    /// Zwraca wymiar (wysokość, szerokość) macierzy kanałów.
    pub fn dim(&self) -> (usize, usize) {
        self.h.dim()
    }

    /// Wczytuje obraz z dysku, opcjonalnie skaluje do kwadratu `target_size x target_size`
    /// (np. 512 = 2^9) i konwertuje go do 3 znormalizowanych macierzy HSV w [0.0, 1.0].
    pub fn load_from_path<P: AsRef<Path>>(
        path: P,
        target_size: Option<u32>,
    ) -> Result<Self, Box<dyn Error>> {
        let img = image::open(path)?;
        let img = match target_size {
            Some(size) => resize_square(&img, size),
            None => img,
        };
        Ok(Self::from_rgb_image(&img.to_rgb8()))
    }

    /// Konwertuje `RgbImage` na trzy znormalizowane macierze HSV.
    pub fn from_rgb_image(img: &RgbImage) -> Self {
        let (width, height) = img.dimensions();
        let (width, height) = (width as usize, height as usize);

        let mut h_mat = Array2::<f64>::zeros((height, width));
        let mut s_mat = Array2::<f64>::zeros((height, width));
        let mut v_mat = Array2::<f64>::zeros((height, width));

        for y in 0..height {
            for x in 0..width {
                let Rgb([r, g, b]) = *img.get_pixel(x as u32, y as u32);
                let (h, s, v) = rgb_to_hsv(r, g, b);
                h_mat[[y, x]] = h;
                s_mat[[y, x]] = s;
                v_mat[[y, x]] = v;
            }
        }

        Self {
            h: h_mat,
            s: s_mat,
            v: v_mat,
        }
    }

    /// Składa macierze HSV z powrotem w kolorowy obraz RGB.
    pub fn to_rgb_image(&self) -> RgbImage {
        let (h_dim, w) = self.dim();
        let mut img = RgbImage::new(w as u32, h_dim as u32);

        for y in 0..h_dim {
            for x in 0..w {
                let (r, g, b) = hsv_to_rgb(self.h[[y, x]], self.s[[y, x]], self.v[[y, x]]);
                img.put_pixel(x as u32, y as u32, Rgb([r, g, b]));
            }
        }

        img
    }

    /// Zapisuje złożony obraz kolorowy RGB pod wskazaną ścieżką.
    pub fn save_rgb<P: AsRef<Path>>(&self, path: P) -> Result<(), Box<dyn Error>> {
        self.to_rgb_image().save(path)?;
        Ok(())
    }

    /// Zapisuje pojedyncze kanały do podglądu w raporcie:
    /// - `H` jako kolorowa mapa barw (przy S = 1.0, V = 1.0),
    /// - `S` i `V` jako obrazy w skali szarości.
    pub fn save_channels<P: AsRef<Path>>(
        &self,
        h_path: P,
        s_path: P,
        v_path: P,
    ) -> Result<(), Box<dyn Error>> {
        let (h_dim, w) = self.dim();

        // Kanał H w pełnym kolorze (łatwiej zinterpretować barwy niż w skali szarości)
        let mut h_img = RgbImage::new(w as u32, h_dim as u32);
        for y in 0..h_dim {
            for x in 0..w {
                let (r, g, b) = hsv_to_rgb(self.h[[y, x]], 1.0, 1.0);
                h_img.put_pixel(x as u32, y as u32, Rgb([r, g, b]));
            }
        }
        h_img.save(h_path)?;

        // Kanały S i V w skali szarości
        matrix_to_gray_image(&self.s).save(s_path)?;
        matrix_to_gray_image(&self.v).save(v_path)?;

        Ok(())
    }
}

/// Skaluje obraz do dokładnego rozmiaru `size x size` (np. 512x512 = 2^9).
/// Jeśli obraz nie jest kwadratowy, najpierw przycina go centralnie do kwadratu.
fn resize_square(img: &DynamicImage, size: u32) -> DynamicImage {
    let (w, h) = (img.width(), img.height());
    let side = w.min(h);
    let cropped = if w != h {
        let x = (w - side) / 2;
        let y = (h - side) / 2;
        img.crop_imm(x, y, side, side)
    } else {
        img.clone()
    };

    if side == size {
        cropped
    } else {
        cropped.resize_exact(size, size, FilterType::Lanczos3)
    }
}

/// Konwersja pojedynczego piksela RGB (u8: 0..=255) -> HSV (f64: [0.0, 1.0]).
pub fn rgb_to_hsv(r: u8, g: u8, b: u8) -> (f64, f64, f64) {
    let rf = r as f64 / 255.0;
    let gf = g as f64 / 255.0;
    let bf = b as f64 / 255.0;

    let max = rf.max(gf).max(bf);
    let min = rf.min(gf).min(bf);
    let delta = max - min;

    let h_deg = if delta == 0.0 {
        0.0
    } else if (max - rf).abs() < f64::EPSILON {
        60.0 * (((gf - bf) / delta).rem_euclid(6.0))
    } else if (max - gf).abs() < f64::EPSILON {
        60.0 * (((bf - rf) / delta) + 2.0)
    } else {
        60.0 * (((rf - gf) / delta) + 4.0)
    };

    let s = if max == 0.0 { 0.0 } else { delta / max };
    let v = max;

    // Normalizacja H z [0, 360) do [0.0, 1.0]
    (h_deg / 360.0, s, v)
}

/// Konwersja pojedynczego piksela HSV (f64: [0.0, 1.0]) -> RGB (u8: 0..=255).
/// Obsługuje wartości lekko wychodzące poza [0, 1] po rekonstrukcji SVD:
/// - `h` jest zawijane cyklicznie (barwa jest kołowa),
/// - `s` i `v` są przycinane (clamp) do [0.0, 1.0].
pub fn hsv_to_rgb(h: f64, s: f64, v: f64) -> (u8, u8, u8) {
    let h_deg = h.rem_euclid(1.0) * 360.0;
    let s = s.clamp(0.0, 1.0);
    let v = v.clamp(0.0, 1.0);

    let c = v * s;
    let x = c * (1.0 - (((h_deg / 60.0) % 2.0) - 1.0).abs());
    let m = v - c;

    let (r1, g1, b1) = match h_deg {
        h if h < 60.0 => (c, x, 0.0),
        h if h < 120.0 => (x, c, 0.0),
        h if h < 180.0 => (0.0, c, x),
        h if h < 240.0 => (0.0, x, c),
        h if h < 300.0 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };

    let to_u8 = |val: f64| ((val + m).clamp(0.0, 1.0) * 255.0).round() as u8;
    (to_u8(r1), to_u8(g1), to_u8(b1))
}

/// Zamienia pojedynczą macierz z wartościami w [0.0, 1.0] na obraz w skali szarości.
fn matrix_to_gray_image(mat: &Array2<f64>) -> GrayImage {
    let (h_dim, w) = mat.dim();
    let mut img = GrayImage::new(w as u32, h_dim as u32);
    for y in 0..h_dim {
        for x in 0..w {
            let px = (mat[[y, x]].clamp(0.0, 1.0) * 255.0).round() as u8;
            img.put_pixel(x as u32, y as u32, image::Luma([px]));
        }
    }
    img
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rgb_hsv_roundtrip() {
        let samples = [
            (0, 0, 0),
            (255, 255, 255),
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (123, 45, 210),
            (200, 180, 30),
        ];

        for &(r, g, b) in &samples {
            let (h, s, v) = rgb_to_hsv(r, g, b);
            assert!((0.0..=1.0).contains(&h));
            assert!((0.0..=1.0).contains(&s));
            assert!((0.0..=1.0).contains(&v));

            let (r2, g2, b2) = hsv_to_rgb(h, s, v);
            assert!((r as i16 - r2 as i16).abs() <= 1);
            assert!((g as i16 - g2 as i16).abs() <= 1);
            assert!((b as i16 - b2 as i16).abs() <= 1);
        }
    }

    #[test]
    fn test_hsv_matrices_image_roundtrip() {
        let mut img = RgbImage::new(4, 4);
        for y in 0..4 {
            for x in 0..4 {
                img.put_pixel(x, y, Rgb([(x * 60) as u8, (y * 60) as u8, 128]));
            }
        }

        let hsv = HsvMatrices::from_rgb_image(&img);
        assert_eq!(hsv.dim(), (4, 4));

        let restored = hsv.to_rgb_image();
        assert_eq!(img.dimensions(), restored.dimensions());

        for y in 0..4 {
            for x in 0..4 {
                let p1 = img.get_pixel(x, y).0;
                let p2 = restored.get_pixel(x, y).0;
                for c in 0..3 {
                    assert!((p1[c] as i16 - p2[c] as i16).abs() <= 1);
                }
            }
        }
    }
}
