//! Beat type (N, S, V, U) and noise intervals (port of `ecg_beat_noise_detector.py`).

use crate::dsp::*;
use crate::nn::*;
use crate::out::*;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

fn weights() -> &'static Weights {
    static W: OnceLock<Weights> = OnceLock::new();
    W.get_or_init(|| Weights::parse(include_bytes!("../../weights/ecg_beat_noise_detector.ovw")))
}

const N_: usize = 0;
const S_: usize = 1;
const V_: usize = 2;
const U_: usize = 3;
const P_: usize = 4;
const NAMES: [&str; 5] = ["N", "S", "V", "U", "P"];

/// UniMSNet class scores of a 200-sample beat scaled to 0..1.
pub fn logits(x: &[f32]) -> Res<Vec<f32>> {
    let w = weights();
    let x = T::from_signal(x);
    let mut t = T::cat(&[w.conv_same("small_conv", &x)?.relu(), w.conv_same("medium_conv", &x)?.relu(), w.conv_same("large_conv", &x)?.relu()]);
    let y = w.conv_same("conv12", &w.conv_same("conv11", &t)?.relu())?;
    t = y.add(&t).relu().maxpool(5, 2, 0, false);
    for b in ["2", "3", "4"] {
        let id = w.conv(&format!("shortcut{b}"), &t, 0, 1)?;
        let y = w.conv_same(&format!("conv{b}2"), &w.conv_same(&format!("conv{b}1"), &t)?.relu())?;
        t = y.add(&id).relu().maxpool(5, 2, 0, false);
    }
    w.linear("fc2", &relu_vec(w.linear("fc1", &t.gap())?))
}

fn ptp(x: &[f64]) -> f64 {
    x.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - x.iter().cloned().fold(f64::INFINITY, f64::min)
}

fn noise_score(seg: &[f64]) -> f64 {
    if seg.len() < 2 || ptp(seg) < 1e-8 {
        return 0.0;
    }
    let lo = seg.iter().cloned().fold(f64::INFINITY, f64::min);
    let r = ptp(seg);
    let norm: Vec<f64> = seg.iter().map(|v| (v - lo) / r).collect();
    let grad: Vec<f64> = norm.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
    let mag = grad.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let freq = grad.iter().filter(|g| **g > 0.3).count() as f64;
    mag * (freq + 1.0)
}

type Iv = [usize; 2];

fn noise_from_u_beat(x: &[f64], r_peaks: &[usize], pred: &BTreeMap<usize, usize>, srate: usize) -> Vec<Iv> {
    let scores: Vec<(usize, usize, f64)> = r_peaks.windows(2).map(|w| (w[0], w[1], noise_score(&x[w[0]..w[1]]))).collect();
    let nn: Vec<f64> = scores.iter().filter(|s| pred.get(&s.0) == Some(&N_) && pred.get(&s.1) == Some(&N_)).map(|s| s.2).collect();
    if nn.is_empty() {
        return vec![];
    }
    let th = mean(&nn) * 1.5;
    let mut noisy = BTreeSet::new();
    for &(a, b, score) in &scores {
        let (pa, pb) = (pred.get(&a) == Some(&U_), pred.get(&b) == Some(&U_));
        if (pa || pb) && score > th {
            if pa {
                noisy.insert(a);
            }
            if pb {
                noisy.insert(b);
            }
        }
    }
    noisy.into_iter().map(|p| [p.saturating_sub(srate), (p + srate).min(x.len())]).collect()
}

fn isoelectric(x: &[f64], srate: usize, threshold: f64, min_dur: f64) -> Vec<Iv> {
    let min_len = (min_dur * srate as f64) as usize;
    let n = x.len();
    let mut flat = vec![false; n];
    for i in 0..n.saturating_sub(min_len) {
        if ptp(&x[i..i + min_len]) < threshold {
            flat[i..i + min_len].fill(true);
        }
    }
    let mut out = vec![];
    let (mut inside, mut start) = (false, 0);
    for (i, &f) in flat.iter().enumerate() {
        if f && !inside {
            inside = true;
            start = i;
        } else if !f && inside {
            inside = false;
            if i - start >= min_len {
                out.push([start.saturating_sub(srate), (i + srate).min(n)]);
            }
        }
    }
    if inside && n - start >= min_len {
        out.push([start.saturating_sub(srate), n]);
    }
    out
}

fn irregular_u(n: usize, pred: &BTreeMap<usize, usize>, srate: usize, std_thresh: f64, min_seq: usize) -> Vec<Iv> {
    let mut seqs: Vec<Vec<usize>> = vec![];
    let mut cur: Vec<usize> = vec![];
    for (&peak, &p) in pred {
        if p == U_ {
            cur.push(peak);
        } else if p != P_ {
            if cur.len() >= min_seq {
                seqs.push(std::mem::take(&mut cur));
            }
            cur.clear();
        }
    }
    if cur.len() >= min_seq {
        seqs.push(cur);
    }
    let mut out = vec![];
    for seq in seqs {
        let d: Vec<f64> = seq.windows(2).map(|w| (w[1] - w[0]) as f64).collect();
        if seq.len() > 1 && std(&d) > std_thresh {
            let a = seq[0].saturating_sub(2 * srate);
            let b = (seq[seq.len() - 1] + 2 * srate).min(n);
            if !pred.iter().any(|(&p, &c)| c == S_ && a <= p && p <= b) {
                out.push([a, b]);
            }
        }
    }
    out
}

fn steep_slope(x: &[f64], pred: &BTreeMap<usize, usize>, srate: usize, slope: f64, pad_sec: f64, exclude_sec: f64) -> Vec<Iv> {
    let n = x.len();
    let mut mask = vec![true; n];
    let ex = (exclude_sec * srate as f64) as usize;
    for &peak in pred.keys() {
        let (a, b) = (peak.saturating_sub(ex), (peak + ex).min(n));
        if a < b {
            mask[a..b].fill(false);
        }
    }
    let pad = (pad_sec * srate as f64) as usize;
    (0..n.saturating_sub(1))
        .filter(|&i| (x[i + 1] - x[i]).abs() > slope && mask[i])
        .map(|p| [p.saturating_sub(pad), (p + pad).min(n)])
        .collect()
}

fn consecutive_p(n: usize, pred: &BTreeMap<usize, usize>, srate: usize, min_seq: usize, pad_sec: f64) -> Vec<Iv> {
    let n_count = pred.values().filter(|&&c| c == N_).count();
    let s_count = pred.values().filter(|&&c| c == S_).count();
    if s_count > n_count {
        return vec![];
    }
    let pad = (pad_sec * srate as f64) as usize;
    let mut out = vec![];
    let mut cur: Vec<usize> = vec![];
    let mut flush = |cur: &mut Vec<usize>| {
        if cur.len() >= min_seq {
            out.push([cur[0].saturating_sub(pad), (cur[cur.len() - 1] + pad).min(n)]);
        }
        cur.clear();
    };
    for (&peak, &c) in pred {
        if c == P_ {
            cur.push(peak);
        } else {
            flush(&mut cur);
        }
    }
    flush(&mut cur);
    out
}

fn amp_variation(x: &[f64], pred: &BTreeMap<usize, usize>, srate: usize, ratio: f64, baseline_hz: f64) -> Res<Vec<Iv>> {
    let (b, a) = butter_high(1, baseline_hz / (0.5 * srate as f64))?;
    let corrected = filtfilt(&b, &a, x)?;
    let heights: Vec<f64> = pred.iter().filter(|(_, &c)| c == N_ || c == S_ || c == V_).map(|(&p, _)| corrected[p]).collect();
    if heights.len() < 2 {
        return Ok(vec![]);
    }
    let lo = heights.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = heights.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    Ok(if lo > 1e-6 && hi / lo > ratio { vec![[0, x.len()]] } else { vec![] })
}

pub fn run(vals: &[f64], srate_orig: f64, overlap: f64) -> Res<Out> {
    let empty = Out::Tracks(vec![vec![]]);
    let mut data = interp_undefined(vals);
    if data.is_empty() || data.iter().any(|v| v.is_nan()) {
        return Ok(empty);
    }
    let srate = 100usize;
    if srate_orig != 100.0 {
        data = resample_hz(&data, srate_orig, 100.0);
    }
    let n = data.len();

    // candidate peaks: local maxima at least 0.15 s apart, in 10-s segments overlapping 1 s
    let mut all = BTreeSet::new();
    for start in (0..n).step_by(9 * srate) {
        let end = (start + 10 * srate).min(n);
        if ((end - start) as f64) < srate as f64 * 0.5 {
            continue;
        }
        for p in find_peaks_distance(&data[start..end], (0.15 * srate as f64) as usize) {
            all.insert(p + start);
        }
    }

    let (lb, la) = butter_low(4, 20.0 / (0.5 * srate as f64))?;
    let mut pred: BTreeMap<usize, usize> = BTreeMap::new();
    let mut track: Trk = vec![];
    for &peak in &all {
        if peak < srate || peak + srate > n {
            continue;
        }
        let filtered = filtfilt(&lb, &la, &data[peak - srate..peak + srate])?;
        let r = ptp(&filtered);
        if !(r > 1e-8) {
            continue;
        }
        let lo = filtered.iter().cloned().fold(f64::INFINITY, f64::min);
        let x: Vec<f32> = filtered.iter().map(|v| ((v - lo) / r) as f32).collect();
        let c = argmax32(&logits(&x)?);
        pred.insert(peak, c);
        // The window before gave the beats of its last `overlap` seconds, except those of its
        // last second (a beat needs a second of signal after it): given again here they were in
        // the track twice (21 % of the records at 15 s / 5 s).
        if c != P_ && !((peak as f64 / srate as f64) < overlap - 1.0) {
            track.push((N::F(peak as f64 / srate as f64), N::S(NAMES[c].to_string())));
        }
    }

    let r_peaks: Vec<usize> = pred.iter().filter(|(_, &c)| c != P_).map(|(&p, _)| p).collect();
    let mut noise: Vec<Iv> = vec![];
    if !r_peaks.is_empty() {
        noise.extend(noise_from_u_beat(&data, &r_peaks, &pred, srate));
        noise.extend(isoelectric(&data, srate, 0.05, 0.5));
        noise.extend(irregular_u(n, &pred, srate, 10.0, 2));
        noise.extend(steep_slope(&data, &pred, srate, 0.9, 0.5, 0.15));
        noise.extend(consecutive_p(n, &pred, srate, 4, 1.0));
        noise.extend(amp_variation(&data, &pred, srate, 10.0, 0.5)?);
    }
    // merge overlapping intervals
    noise.sort_by_key(|iv| iv[0]);
    let mut merged: Vec<Iv> = vec![];
    for iv in noise {
        match merged.last_mut() {
            Some(last) if iv[0] <= last[1] => last[1] = last[1].max(iv[1]),
            _ => merged.push(iv),
        }
    }
    for (i, iv) in merged.iter().enumerate() {
        // noise up to `overlap` was reported by the window before: an interval begins there at the earliest
        let from = (overlap * srate as f64).round() as usize;
        if iv[1] <= from {
            continue;
        }
        track.push((N::F(iv[0].max(from) as f64 / srate as f64), N::S(format!("Noise_start{}", i + 1))));
        track.push((N::F(iv[1] as f64 / srate as f64), N::S(format!("Noise_end{}", i + 1))));
    }
    Ok(Out::Tracks(vec![track]))
}
