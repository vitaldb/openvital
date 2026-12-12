//! Hypotension prediction index from the arterial wave (port of `abp_hpi.py`).
//!
//! The network shares one BatchNorm layer between its five convolutions, so, as in the
//! Python filter, batch normalisation uses the statistics of the input (not the stored
//! running ones) and dropout is off.

use crate::dsp::*;
use crate::nn::*;
use crate::out::*;
use std::sync::OnceLock;

fn weights() -> &'static Weights {
    static W: OnceLock<Weights> = OnceLock::new();
    W.get_or_init(|| Weights::parse(include_bytes!("../../weights/abp_hpi.ovw")))
}

/// Network output (0..1) for 2000 samples of (pressure - 65) / 65.
pub fn predict(x: &[f32]) -> Res<f32> {
    let w = weights();
    let mut t = T::from_signal(x);
    for name in ["conv1", "conv2", "conv3", "conv4", "conv5"] {
        t = w.bn_batch("batchnorm", w.conv(name, &t, 0, 1)?.relu())?.maxpool(2, 2, 0, false);
    }
    let h = relu_vec(w.linear("fc1", &t.gap())?);
    let y = w.linear("fc2", &h)?[0];
    Ok(1.0 / (1.0 + (-y).exp()))
}

pub fn run(vals: &[f64], srate: f64, interval: &N) -> Res<Out> {
    if vals.is_empty() {
        return Ok(Out::Null);
    }
    let nan = vals.iter().filter(|v| v.is_nan()).count() as f64 / vals.len() as f64;
    if nan > 0.1 {
        return Ok(Out::Null);
    }
    let mut sig = resample_hz(&interp_undefined(vals), srate, 100.0);
    if (sig.len() as f64) < 2000.0 * 0.9 {
        return Ok(Out::Null);
    }
    sig.resize(2000, f64::NAN);
    let sig = interp_undefined(&sig);

    let max = sig.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let min = sig.iter().cloned().fold(f64::INFINITY, f64::min);
    if max > 200.0 || min < 20.0 || max - min < 30.0 {
        return Ok(Out::Null);
    }
    if sig.windows(2).any(|w| (w[1] - w[0]).abs() > 30.0) {
        return Ok(Out::Null);
    }
    let x: Vec<f32> = sig.iter().map(|v| ((v - 65.0) / 65.0) as f32).collect();
    let hpi = (predict(&x)? as f64 * 100.0) as i64;
    Ok(Out::Tracks(vec![vec![(interval.clone(), N::I(hpi))]]))
}
