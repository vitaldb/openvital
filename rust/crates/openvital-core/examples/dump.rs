//! Debug aid: read one number per line (NaN allowed), print intermediates as JSON lines.
use openvital_core::dsp::*;
use std::io::BufRead;
fn main() {
    let x: Vec<f64> = std::io::stdin().lock().lines().map(|l| l.unwrap().trim().parse().unwrap_or(f64::NAN)).collect();
    let data = interp_undefined(&x);
    let (b, a) = butter_band(5, 0.1 / 50.0, 0.5 / 50.0).unwrap();
    println!("b {:?}", b);
    println!("a {:?}", a);
    let y1 = band_pass(&data, 100.0, 0.25, 10.0).unwrap();
    println!("y1 {:?}", &y1[..5]);
    println!("hf {}", estimate_heart_freq(&y1, 100.0));
    let (mn, mx) = detect_peaks(&data, 100.0).unwrap();
    println!("min {:?}", mn);
    println!("max {:?}", mx);
    let lf = band_pass(&data, 100.0, 0.1, 0.5).unwrap();
    println!("lf {:?}", &lf[1000..1005]);
}
