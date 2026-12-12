//! Beat and rhythm labels from two small CNNs (port of `ecg_classifier.py`).

use crate::dsp::*;
use crate::nn::*;
use crate::out::*;
use crate::qrs::detect_qrs;
use std::sync::OnceLock;

fn beat_weights() -> &'static Weights {
    static W: OnceLock<Weights> = OnceLock::new();
    W.get_or_init(|| Weights::parse(include_bytes!("../../weights/ecg_classifier_beat.ovw")))
}

fn rhythm_weights() -> &'static Weights {
    static W: OnceLock<Weights> = OnceLock::new();
    W.get_or_init(|| Weights::parse(include_bytes!("../../weights/ecg_classifier_rhythm.ovw")))
}

/// Class scores (before softmax, which does not change the largest) of a 200-sample beat.
pub fn beat_logits(x: &[f32]) -> Res<Vec<f32>> {
    let w = beat_weights();
    let mut t = T::from_signal(x);
    for b in 0..4 {
        t = w.conv_same(&format!("conv{}", 2 * b), &t)?.relu();
        t = w.conv_same(&format!("conv{}", 2 * b + 1), &t)?.relu().maxpool(2, 2, 0, true);
    }
    // Flatten of (time, channel)
    let mut flat = Vec::with_capacity(t.c * t.l);
    for i in 0..t.l {
        for c in 0..t.c {
            flat.push(t.d[c * t.l + i]);
        }
    }
    w.linear("dense1", &relu_vec(w.linear("dense0", &flat)?))
}

/// Class scores of a 1000-sample (10 s) segment.
pub fn rhythm_logits(x: &[f32]) -> Res<Vec<f32>> {
    let w = rhythm_weights();
    let mut t = w.conv("conv0", &T::from_signal(x), 0, 1)?.relu();
    for b in 0..6 {
        let y = w.conv_same(&format!("conv{}", 2 * b + 1), &t)?.relu();
        let y = w.conv_same(&format!("conv{}", 2 * b + 2), &y)?.relu();
        t = y.add(&t).relu().maxpool(2, 2, 0, true);
    }
    w.linear("dense1", &relu_vec(w.linear("dense0", &t.gap())?))
}

fn min_max(seg: &[f64]) -> (f64, f64) {
    (seg.iter().cloned().fold(f64::INFINITY, f64::min), seg.iter().cloned().fold(f64::NEG_INFINITY, f64::max))
}

pub fn run(vals: &[f64], srate: f64, overlap: f64) -> Res<Out> {
    let data = resample_hz(&interp_undefined(vals), srate, 100.0);
    let srate = 100usize;
    if data.len() < 200 {
        return Ok(Out::Null);
    }
    let peaks: Vec<usize> = detect_qrs(&data, srate as f64)?.into_iter().filter(|&p| srate <= p && p + srate < data.len()).collect();
    if peaks.is_empty() {
        return Ok(Out::Null);
    }
    let (mut bstr, mut bnum, mut rstr, mut rnum): (Trk, Trk, Trk, Trk) = (vec![], vec![], vec![], vec![]);

    for &peak in &peaks {
        let seg = &data[peak - srate..peak + srate];
        let (lo, hi) = min_max(seg);
        if !(hi - lo > 0.0) {
            continue;
        }
        // float32 min-max normalisation
        let mut x: Vec<f32> = seg.iter().map(|&v| v as f32).collect();
        let lo = x.iter().cloned().fold(f32::INFINITY, f32::min);
        x.iter_mut().for_each(|v| *v -= lo);
        let hi = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        x.iter_mut().for_each(|v| *v /= hi);
        let y = argmax32(&beat_logits(&x)?);
        let Some(s) = ["N", "S", "V"].get(y) else { continue };
        // The window before gave the beats of its last `overlap` seconds, except those of its
        // last second (a beat needs a second of signal after it): given again here they were in
        // the track twice (23 % of the beats at 15 s / 5 s).
        if (peak as f64 / srate as f64) < overlap - 1.0 {
            continue;
        }
        let dt = N::F(peak as f64 / srate as f64);
        bstr.push((dt.clone(), N::S(s.to_string())));
        bnum.push((dt, N::I(y as i64)));
    }

    let seglen = 10 * srate;
    if peaks.len() >= 3 && data.len() >= seglen {
        for start in (0..data.len() - seglen + 1).step_by(seglen) {
            let seg = &data[start..start + seglen];
            let (lo, hi) = min_max(seg);
            if !(hi - lo > 0.0) {
                continue;
            }
            let mut x: Vec<f32> = seg.iter().map(|&v| v as f32).collect();
            let lo = x.iter().cloned().fold(f32::INFINITY, f32::min);
            let hi = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            if !(lo < hi) {
                continue;
            }
            x.iter_mut().for_each(|v| *v -= lo);
            let y = argmax32(&rhythm_logits(&x)?);
            let Some(s) = ["SR", "AF", "Others", "Noise"].get(y) else { continue };
            let dt = N::F(start as f64 / srate as f64);
            rstr.push((dt.clone(), N::S(s.to_string())));
            rnum.push((dt, N::I(y as i64)));
        }
    }
    Ok(Out::Tracks(vec![rstr, bstr, rnum, bnum]))
}
