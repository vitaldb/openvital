//! QRS detection, QRS width and the rule-based AFib decision: ports of `openecg.qrs` and
//! `openecg.afib` (openecg 0.12.0), which the Python filters reach through
//! `openvital.detect_qrs` and `openecg.is_afib`.

use crate::dsp::*;

fn interp_nan(sig: &[f64]) -> Vec<f64> {
    if sig.iter().any(|v| v.is_nan()) {
        interp_undefined(sig)
    } else {
        sig.to_vec()
    }
}

/// Zero-phase 0.5 Hz Butterworth high-pass.
fn highpass_05(sig: &[f64], fs: f64) -> Res<Vec<f64>> {
    let cutoff = 0.5 / (0.5 * fs);
    if cutoff >= 1.0 {
        return Ok(sig.to_vec());
    }
    let (b, a) = butter_high(2, cutoff)?;
    let padlen = (sig.len() as i64 - 1).min(3 * (a.len().max(b.len()) as i64 + 1));
    if padlen <= 0 {
        filtfilt(&b, &a, sig)
    } else {
        filtfilt_pad(&b, &a, sig, padlen as usize)
    }
}

/// `openecg.detect_qrs(signal, fs)`: sorted R-peak sample indices.
pub fn detect_qrs(signal: &[f64], fs: f64) -> Res<Vec<usize>> {
    Ok(detect_qrs_opt(signal, fs)?.unwrap_or_default())
}

/// `detect_qrs`, telling apart the early exits of the Python function (`None`: no usable
/// signal or no QRS region at all) from a completed search. With `return_widths=True` the
/// Python function returns a bare empty array on those exits, which its callers cannot
/// unpack - so for them an early exit is an error.
pub fn detect_qrs_opt(signal: &[f64], fs: f64) -> Res<Option<Vec<usize>>> {
    if signal.is_empty() || signal.iter().all(|v| v.is_nan()) {
        return Ok(None);
    }
    let sig = interp_nan(signal);
    if (sig.len() as i64) < 8.max((0.05 * fs) as i64) {
        return Ok(None);
    }
    let proc = highpass_05(&sig, fs)?;

    let absgrad: Vec<f64> = gradient(&proc).iter().map(|v| v.abs()).collect();
    let smooth_n = 1.max(pyround(100.0 * fs / 1000.0) as i64) as usize;
    let avg_n = 1.max(pyround(750.0 * fs / 1000.0) as i64) as usize;
    let smoothgrad = boxcar_smooth(&absgrad, smooth_n);
    let avggrad = boxcar_smooth(&smoothgrad, avg_n);
    if avggrad.len() != smoothgrad.len() {
        return Err("operands could not be broadcast together".into()); // window shorter than 750 ms
    }
    let mindelay = 1.max(pyround(300.0 * fs / 1000.0) as i64);

    let mask: Vec<bool> = smoothgrad.iter().zip(&avggrad).map(|(s, a)| *s > 1.5 * a).collect();
    let mut beg: Vec<usize> = vec![];
    let mut end: Vec<usize> = vec![];
    for i in 0..mask.len().saturating_sub(1) {
        if !mask[i] && mask[i + 1] {
            beg.push(i);
        } else if mask[i] && !mask[i + 1] {
            end.push(i);
        }
    }
    if beg.is_empty() || end.is_empty() {
        return Ok(None);
    }
    let end: Vec<usize> = end.into_iter().filter(|&e| e > beg[0]).collect();
    let num = beg.len().min(end.len());
    if num == 0 {
        return Ok(None);
    }
    let lens: Vec<f64> = (0..num).map(|i| end[i] as f64 - beg[i] as f64).collect();
    let min_len = mean(&lens) * 0.4;

    let mut accepted: Vec<usize> = vec![];
    let mut last_peak = -mindelay - 1;
    for i in 0..num {
        let (b, e) = (beg[i], end[i]);
        if (e as f64 - b as f64) < min_len {
            continue;
        }
        let seg: &[f64] = if e > b { &sig[b..e] } else { &[] };
        let absmax = |s: &[f64]| argmax(&s.iter().map(|v| v.abs()).collect::<Vec<f64>>());
        let peak = if seg.len() < 3 {
            b + absmax(seg)
        } else {
            let neg: Vec<f64> = seg.iter().map(|v| -v).collect();
            let mut best: Option<usize> = None;
            let mut best_prom = f64::NEG_INFINITY;
            for s in [seg, &neg[..]] {
                let (loc, proms) = find_peaks_prom(s);
                if loc.is_empty() {
                    continue;
                }
                let k = argmax(&proms);
                if proms[k] > best_prom {
                    best_prom = proms[k];
                    best = Some(b + loc[k]);
                }
            }
            best.unwrap_or_else(|| b + absmax(seg))
        };
        if peak as i64 - last_peak > mindelay {
            accepted.push(peak);
            last_peak = peak as i64;
        }
    }

    // drop peaks whose deflection is far below the median peak deflection
    if accepted.len() >= 3 {
        let sig_med = median(&sig);
        let amp: Vec<f64> = accepted.iter().map(|&p| (sig[p] - sig_med).abs()).collect();
        let med = median(&amp);
        if med > 0.0 {
            accepted = accepted.iter().zip(&amp).filter(|(_, a)| **a >= 0.4 * med).map(|(p, _)| *p).collect();
        }
    }
    Ok(Some(accepted))
}

/// `openecg.measure_qrs_widths(signal, fs, peaks)` with default parameters: widths in ms.
pub fn measure_qrs_widths(signal: &[f64], fs: f64, peaks: &[usize]) -> Vec<f64> {
    const DEFAULT_MS: f64 = 80.0;
    if signal.is_empty() || peaks.is_empty() {
        return vec![0.0; peaks.len()];
    }
    let sig = interp_nan(signal);
    let mut grad: Vec<f64> = gradient(&sig).iter().map(|v| v.abs()).collect();
    let smooth_n = 1.max(pyround(8.0 * fs / 1000.0) as i64) as usize;
    if smooth_n > 1 {
        grad = boxcar_smooth(&grad, smooth_n);
    }
    let win_s = pyround(100.0 * fs / 1000.0) as i64;
    let iso_s = pyround(250.0 * fs / 1000.0) as i64;
    let min_samples = 1.max(pyround(40.0 * fs / 1000.0) as i64);
    let n = grad.len() as i64;

    peaks
        .iter()
        .map(|&p| {
            let p = p as i64;
            let (lo_iso, hi_iso) = ((p - iso_s).max(0), (p + iso_s).min(n));
            if hi_iso - lo_iso < 8 {
                return DEFAULT_MS;
            }
            let baseline = percentile(&grad[lo_iso as usize..hi_iso as usize], 25.0);
            if !(baseline > 0.0) {
                return DEFAULT_MS;
            }
            let (lo, hi) = ((p - win_s).max(0), (p + win_s).min(n));
            if hi <= lo {
                return DEFAULT_MS;
            }
            let local = &grad[lo as usize..hi as usize];
            let rel = p - lo;
            if rel < 0 || rel >= local.len() as i64 {
                return DEFAULT_MS;
            }
            let rel = rel as usize;
            let mut measured: i64 = 0;
            for mult in [3.0, 2.0, 1.5, 1.2, 1.0] {
                let thr = baseline * mult;
                if !(local[rel] > thr) {
                    continue;
                }
                let mut l = rel;
                while l > 0 && local[l - 1] > thr {
                    l -= 1;
                }
                let mut r = rel;
                while r < local.len() - 1 && local[r + 1] > thr {
                    r += 1;
                }
                let run = (r - l) as i64;
                if run >= min_samples {
                    measured = run;
                    break;
                }
                if run > measured {
                    measured = run;
                }
            }
            if measured >= min_samples {
                measured as f64 * 1000.0 / fs
            } else {
                DEFAULT_MS
            }
        })
        .collect()
}

// ---------------------------------------------------------------- AFib rules (openecg.afib)

fn cosen(rr: &[f64], deadband: f64) -> f64 {
    let n = rr.len();
    if n < 3 {
        return 0.0;
    }
    let mean_rr = mean(rr);
    if std(rr) < deadband {
        return 0.0;
    }
    let mut best: Option<f64> = None;
    for rf in [0.03, 0.05, 0.08, 0.12, 0.18, 0.25] {
        let r = deadband.max(rf * mean_rr);
        let (mut a, mut b) = (0u64, 0u64);
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let d = (rr[i] - rr[j]).abs();
                if d <= r {
                    b += 1;
                }
                if i < n - 1 && j < n - 1 && d.max((rr[i + 1] - rr[j + 1]).abs()) <= r {
                    a += 1;
                }
            }
        }
        if a == 0 || b == 0 {
            continue;
        }
        let se = -(a as f64 / b as f64).ln() - (mean_rr / 1000.0).ln();
        if best.map_or(true, |v| se > v) {
            best = Some(se);
        }
    }
    best.unwrap_or(0.0)
}

fn deadbanded_diff(rr: &[f64], deadband: f64) -> Vec<f64> {
    rr.windows(2)
        .map(|w| {
            let d = w[1] - w[0];
            if deadband > 0.0 && d.abs() < deadband { 0.0 } else { d }
        })
        .collect()
}

fn sarkar_fill(rr: &[f64], deadband: f64) -> f64 {
    let drr = deadbanded_diff(rr, deadband);
    if drr.len() < 3 {
        return 0.0;
    }
    let (bin, grid) = (80.0, 13i64);
    let lo = -((grid / 2) as f64) * bin;
    let cell = |v: f64| (((v - lo) / bin).floor() as i64).clamp(0, grid - 1);
    let mut seen = std::collections::BTreeSet::new();
    for w in drr.windows(2) {
        seen.insert(cell(w[0]) * grid + cell(w[1]));
    }
    seen.len() as f64 / (grid * grid) as f64
}

fn dom_cluster_frac(rr: &[f64], deadband: f64) -> f64 {
    let n = rr.len();
    if n == 0 {
        return 0.0;
    }
    let tol = deadband.max(0.06 * mean(rr));
    let most = (0..n).map(|i| rr.iter().filter(|&&v| (rr[i] - v).abs() <= tol).count()).max().unwrap();
    most as f64 / n as f64
}

fn rmssd_ms(rr: &[f64], deadband: f64) -> f64 {
    let drr = deadbanded_diff(rr, deadband);
    if drr.is_empty() {
        return 0.0;
    }
    mean(&drr.iter().map(|d| d * d).collect::<Vec<f64>>()).sqrt()
}

fn prr_rel8(rr: &[f64]) -> f64 {
    if rr.len() < 2 {
        return 0.0;
    }
    let thresh = 0.0f64.max(0.01 * 8.0 * mean(rr));
    let hits = rr.windows(2).filter(|w| (w[1] - w[0]).abs() >= thresh).count();
    hits as f64 / (rr.len() - 1) as f64
}

fn cv_rr(rr: &[f64]) -> f64 {
    if rr.len() < 2 {
        return 0.0;
    }
    let (s, m) = (std(rr), mean(rr));
    if s < 0.0 || m < 1e-6 {
        return 0.0;
    }
    s / m
}

fn mask_wide_related_rr(rr: &[f64], widths: &[f64]) -> Vec<f64> {
    if widths.is_empty() || rr.is_empty() {
        return rr.to_vec();
    }
    let thr = 120.0f64.max(1.25 * median(widths));
    let wide: Vec<bool> = widths.iter().map(|w| *w >= thr).collect();
    if !wide.iter().any(|w| *w) {
        return rr.to_vec();
    }
    (0..rr.len())
        .filter(|&i| !(i < wide.len() && wide[i]) && !(i + 1 < wide.len() && wide[i + 1]))
        .map(|i| rr[i])
        .collect()
}

fn main_rules_fire(rr: &[f64]) -> bool {
    if rr.len() < 4 {
        return false;
    }
    cosen(rr, 0.0) >= 3.078
        || cosen(rr, 5.0) >= 2.351
        || dom_cluster_frac(rr, 70.0) <= 0.25
        || sarkar_fill(rr, 15.0) >= 0.05917
        || cosen(rr, 70.0) >= 2.465
        || dom_cluster_frac(rr, 50.0) <= 0.2727
        || sarkar_fill(rr, 40.0) >= 0.05917
        || rmssd_ms(rr, 0.0) >= 682.6
}

fn short_window_safety_net(rr: &[f64], widths: &[f64]) -> bool {
    if rr.is_empty() || rr.len() > 10 {
        return false;
    }
    if widths.iter().any(|w| *w >= 120.0) {
        return false;
    }
    let rr_min = rr.iter().cloned().fold(f64::INFINITY, f64::min);
    let rr_max = rr.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if rr_min < 1.0 || rr_max / rr_min > 2.4 {
        return false;
    }
    prr_rel8(rr) >= 0.70 && cv_rr(rr) >= 0.15 && dom_cluster_frac(rr, 0.0) <= 0.40
}

/// `openecg.is_afib(signal, fs)` for a short (about 10 s) window.
pub fn is_afib(signal: &[f64], fs: f64) -> Res<bool> {
    let peaks = detect_qrs_opt(signal, fs)?.ok_or("not enough values to unpack (expected 2, got 0)")?;
    let widths = measure_qrs_widths(signal, fs, &peaks);
    let rr: Vec<f64> = peaks.windows(2).map(|w| (w[1] - w[0]) as f64 * (1000.0 / fs)).collect();
    if rr.len() < 4 {
        return Ok(false);
    }
    let n_wide = widths.iter().filter(|w| **w >= 115.0).count();
    if n_wide >= 2.max((0.30 * widths.len() as f64).ceil() as usize) {
        return Ok(false); // wide-QRS veto
    }
    let mut rr_clean = mask_wide_related_rr(&rr, &widths);
    if rr_clean.len() < 4 {
        rr_clean = rr.clone();
    }
    Ok(main_rules_fire(&rr_clean) || short_window_safety_net(&rr, &widths))
}
