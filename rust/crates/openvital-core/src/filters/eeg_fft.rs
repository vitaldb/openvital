//! EEG frequency analysis (port of `eeg_fft.py`).

use crate::dsp::*;
use crate::out::*;

/// Savitzky-Golay smoothing, window 91, cubic (`savitzky_golay(y, 91, 3)`).
fn smooth(y: &[f64]) -> Res<Vec<f64>> {
    const H: usize = 45;
    let n = y.len();
    if n < H + 1 {
        return Err("operands could not be broadcast together".into());
    }
    // row 0 of pinv([k^0 k^1 k^2 k^3]): by symmetry m(k) = a + b k^2
    let (mut s0, mut s2, mut s4) = (0.0, 0.0, 0.0);
    for k in -(H as i64)..=H as i64 {
        let k2 = (k * k) as f64;
        s0 += 1.0;
        s2 += k2;
        s4 += k2 * k2;
    }
    let det = s0 * s4 - s2 * s2;
    let m: Vec<f64> = (-(H as i64)..=H as i64).map(|k| (s4 - s2 * (k * k) as f64) / det).collect();

    let mut pad = Vec::with_capacity(n + 2 * H);
    for i in 0..H {
        pad.push(y[0] - (y[H - i] - y[0]).abs());
    }
    pad.extend_from_slice(y);
    for i in 0..H {
        pad.push(y[n - 1] + (y[n - 2 - i] - y[n - 1]).abs());
    }
    Ok((0..n).map(|t| m.iter().zip(&pad[t..t + 2 * H + 1]).map(|(a, b)| a * b).sum()).collect())
}

pub fn run(vals: &[f64], srate: f64, interval: &N) -> Res<Out> {
    let mut data = interp_undefined(vals);
    let sm = smooth(&data)?;
    for (v, s) in data.iter_mut().zip(&sm) {
        *v -= s;
    }
    let srate = srate as usize;
    let fres = 0.5; // srate / (2 * srate)
    let epoch = srate * 2;
    let stride = srate / 2;
    if stride == 0 {
        return Err("range() arg 3 must not be zero".into());
    }
    let win = blackman(epoch);
    // 2 |X|^2 / (N * sum(win^2)): power (mean square) per frequency bin
    let norm = epoch as f64 * np_sum(&win.iter().map(|w| w * w).collect::<Vec<f64>>());
    let mut ps = vec![0.0; srate];
    let mut count = 0usize;
    let mut start = 0;
    while start + epoch <= data.len() {
        let w = &data[start..start + epoch];
        let mu = mean(w);
        let x: Vec<f64> = w.iter().zip(&win).map(|(v, h)| (v - mu) * h).collect();
        let mag = fft_abs(&x);
        for k in 1..srate {
            ps[k] += 2.0 * mag[k].powi(2) / norm;
        }
        count += 1;
        start += stride;
    }
    if count == 0 {
        return Ok(Out::Null); // shorter than one epoch
    }
    if srate <= 60 {
        return Err("index 60 is out of bounds".into());
    }
    let mut acc = 0.0;
    let pssum: Vec<f64> = ps
        .iter()
        .map(|p| {
            acc += p / count as f64;
            acc
        })
        .collect();
    let at = |hz: f64| pssum[(hz / fres) as usize];
    let last = pssum[srate - 1];
    let totpow = at(30.0);
    if !(totpow > 0.0) {
        return Ok(Out::Null); // flat signal
    }
    let first_above = |t: f64| pssum.iter().position(|p| *p > t).unwrap_or(0) as f64 * fres;
    let trks = [
        10.0 * totpow.log10(),
        first_above(0.95 * totpow),
        first_above(0.5 * totpow),
        at(4.0) / last * 100.0,
        (at(8.0) - at(4.0)) / last * 100.0,
        (at(12.0) - at(8.0)) / last * 100.0,
        (at(30.0) - at(12.0)) / last * 100.0,
        (last - at(30.0)) / last * 100.0,
    ];
    Ok(Out::Tracks(trks.iter().map(|&v| Out::one(interval, v)).collect()))
}
