use std::error::Error;
use std::fs;
use z3::*;

fn main() -> Result<(), Box<dyn Error>> {
    let input_path = "z3/image.png";
    let output_dir = "z3/output/original";
    fs::create_dir_all(output_dir)?;

    // 1. Wczytanie obrazu, dopasowanie do 512x512 (2^9) i konwersja na HSV w [0, 1]
    println!("Wczytywanie obrazu: {input_path}");
    let hsv = HsvMatrices::load_from_path(input_path, Some(512))?;
    let (h, w) = hsv.dim();
    println!("Wymiary macierzy HSV: {h} x {w}");

    // 2. Zapis oryginalnego obrazu (po przeskalowaniu) oraz osobnych kanałów H, S, V
    hsv.save_rgb(format!("{output_dir}/original_rgb.png"))?;
    hsv.save_channels(
        format!("{output_dir}/original_h.png"),
        format!("{output_dir}/original_s.png"),
        format!("{output_dir}/original_v.png"),
    )?;
    println!("Zapisano oryginał oraz kanały H, S, V w katalogu: {output_dir}");

    // 3. Pełne SVD dla całych kanałów H, S, V (wartości osobliwe σ)
    println!("Obliczanie wartości osobliwych dla kanałów H, S, V...");
    let sigma_h = singular_values(&hsv.h.view())?;
    let sigma_s = singular_values(&hsv.s.view())?;
    let sigma_v = singular_values(&hsv.v.view())?;

    let csv_path = "z3/output/singular_values.csv";
    save_singular_values_csv(&sigma_h, &sigma_s, &sigma_v, csv_path)?;
    println!("Zapisano wartości osobliwe do: {csv_path}\n");

    // Podgląd kluczowych wartości osobliwych do późniejszego doboru progów δ
    for (name, sigma) in [("H", &sigma_h), ("S", &sigma_s), ("V", &sigma_v)] {
        let n = sigma.len();
        println!(
            "Kanał {name}: σ_1 = {:.4}, σ_5 = {:.4}, σ_20 = {:.4}, σ_{mid} = {:.4}, σ_{n} = {:.6}",
            sigma[0],
            sigma[4.min(n - 1)],
            sigma[19.min(n - 1)],
            sigma[(n / 2) - 1],
            sigma[n - 1],
            mid = n / 2,
        );
    }

    Ok(())
}
