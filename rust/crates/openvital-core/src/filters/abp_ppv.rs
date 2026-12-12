//! ART - Pulse Pressure Variation (port of `openvital/filters/abp_ppv.py`).

use crate::dsp::*;

/// What the Python module keeps in the globals `last_ppv` / `last_spv`: one per bed here.
#[derive(Default, Clone, Debug)]
pub struct State {
    pub last_ppv: f64,
    pub last_spv: f64,
    /// Calls in a row whose breaths all differed more than 25 from the last value. The last value
    /// is then dropped (`RESET_AFTER`): one value far off would otherwise reject every breath
    /// after it, for as long as the patient's PPV stays where it went (36 min on one case).
    pub rejected: u32,
}

/// Calls in a row with every breath rejected against the last value before it is dropped (24 s).
pub const RESET_AFTER: u32 = 3;
const MAX_STEP: f64 = 25.0;

#[derive(Debug, Clone, Copy)]
pub struct Output {
    pub ppv: f64,
    pub spv: f64,
    pub rr: f64,
}

/// `vals`: arterial pressure wave (NaN = missing). `Ok(None)` where the Python filter returns None.
pub fn run(vals: &[f64], srate: f64, st: &mut State) -> Res<Option<Output>> {
    run_traced(vals, srate, st, None)
}

/// `run`, optionally recording the raw (breath position, beats, PPV, SPV) candidates.
pub fn run_traced(vals: &[f64], srate: f64, st: &mut State, mut trace: Option<&mut Vec<(f64, usize, f64, f64)>>) -> Res<Option<Output>> {
    let data = interp_undefined(vals);
    let data = resample_hz(&data, srate, 100.0);
    let srate = 100.0;
    if (data.len() as f64) < 30.0 * srate {
        return Ok(None);
    }

    let (minlist, maxlist) = detect_peaks(&data, srate)?;
    let maxlist: Vec<usize> = maxlist.into_iter().skip(1).collect();

    let nb = minlist.len().saturating_sub(1);
    let mut beatlens: Vec<f64> = vec![];
    let mut beats: Vec<Option<Vec<f64>>> = Vec::with_capacity(nb);
    for i in 0..nb {
        let beatlen = minlist[i + 1] as i64 - minlist[i] as i64;
        if !(30 < beatlen && beatlen < 300) {
            beats.push(None);
            continue;
        }
        let pp = data[maxlist[i]] - data[minlist[i]];
        if !(20.0 < pp && pp < 100.0) {
            beats.push(None);
            continue;
        }
        beatlens.push(beatlen as f64);
        beats.push(Some(resample(&data[minlist[i]..minlist[i + 1]], 128)));
    }
    let valid: Vec<&Vec<f64>> = beats.iter().flatten().collect();
    if valid.is_empty() {
        return Ok(None);
    }
    let mut avgbeat = vec![0.0; 128];
    for b in &valid {
        for (a, v) in avgbeat.iter_mut().zip(b.iter()) {
            *a += v;
        }
    }
    for a in avgbeat.iter_mut() {
        *a /= valid.len() as f64;
    }
    if std(&beatlens) > mean(&beatlens) * 0.2 {
        return Ok(None); // irregular rhythm
    }

    // (position in samples, pulse pressure, systolic pressure) of beats resembling the average
    let mut pos: Vec<f64> = vec![];
    let mut pps: Vec<f64> = vec![];
    let mut sps: Vec<f64> = vec![];
    for i in 0..nb {
        let Some(b) = &beats[i] else { continue };
        if corrcoef(&avgbeat, b) < 0.9 {
            continue;
        }
        pos.push(minlist[i] as f64 / srate * srate);
        pps.push(data[maxlist[i]] - data[minlist[i]]);
        sps.push(data[maxlist[i]]);
    }

    // respiratory rate from the pulse-pressure envelope
    let lo = *minlist.iter().min().unwrap();
    let hi = *minlist.iter().max().unwrap();
    let (mlo, mhi) = match (maxlist.iter().min(), maxlist.iter().max()) {
        (Some(a), Some(b)) => (*a, *b),
        _ => return Err("no systolic peaks".into()),
    };
    let (idx_start, idx_end) = (lo.max(mlo), hi.min(mhi));
    let xq: Vec<f64> = (idx_start..idx_end).map(|v| v as f64).collect();
    let fx = |l: &[usize]| l.iter().map(|&v| v as f64).collect::<Vec<f64>>();
    let fy = |l: &[usize]| l.iter().map(|&v| data[v]).collect::<Vec<f64>>();
    let xa = cubic_spline(&fx(&maxlist), &fy(&maxlist), &xq)?;
    let xb = cubic_spline(&fx(&minlist), &fy(&minlist), &xq)?;
    let env: Vec<f64> = xa.iter().zip(&xb).map(|(a, b)| a - b).collect();
    let rr = estimate_resp_rate(&env, srate)?;

    let nsamp = (srate * 60.0 / rr) as i64;
    if nsamp == 0 {
        return Err("integer division or modulo by zero".into());
    }
    let m = (data.len() as f64 / nsamp as f64) as i64;
    let steps = if m - 1 > 0 { ((m - 1) as f64 / 0.5).ceil() as i64 } else { 0 };
    let mut ppvs: Vec<f64> = vec![];
    let mut spvs: Vec<f64> = vec![];
    let mut candidates = 0usize;
    for s in 0..steps {
        let ib = s as f64 * 0.5;
        let (from, to) = (ib * nsamp as f64, (ib + 1.0) * nsamp as f64);
        let sel: Vec<usize> = (0..pos.len()).filter(|&k| from < pos[k] && pos[k] < to).collect();
        if sel.len() < 4 {
            continue;
        }
        let range = |v: &[f64]| {
            let mut mn = f64::INFINITY;
            let mut mx = f64::NEG_INFINITY;
            for &k in &sel {
                mn = mn.min(v[k]);
                mx = mx.max(v[k]);
            }
            (mn, mx)
        };
        let (pmin, pmax) = range(&pps);
        let (smin, smax) = range(&sps);
        let mut ppv = (pmax - pmin) / (pmax + pmin) * 200.0;
        if !(0.0 < ppv && ppv < 50.0) {
            continue;
        }
        let mut spv = (smax - smin) / (smax + smin) * 200.0;
        if let Some(t) = trace.as_deref_mut() {
            t.push((ib, sel.len(), ppv, spv));
        }
        if !(0.0 < spv && spv < 50.0) {
            continue;
        }
        candidates += 1;
        // the value of a breath next to the last one: the same within 1, the mean within 25;
        // a breath is taken (and the last values move) only when PPV and SPV both pass
        let step = |last: f64, v: f64| -> Option<(f64, f64)> {
            if last == 0.0 {
                Some((v, v))
            } else if (last - v).abs() <= 1.0 {
                Some((last, last))
            } else if (last - v).abs() <= MAX_STEP {
                let m = (v + last) * 0.5;
                Some((m, m))
            } else {
                None
            }
        };
        let (Some((p, lp)), Some((s, ls))) = (step(st.last_ppv, ppv), step(st.last_spv, spv)) else { continue };
        (ppv, spv, st.last_ppv, st.last_spv) = (p, s, lp, ls);
        ppvs.push(ppv);
        spvs.push(spv);
    }
    if !ppvs.is_empty() {
        st.rejected = 0;
    } else if candidates > 0 {
        st.rejected += 1;
        if st.rejected >= RESET_AFTER {
            (st.last_ppv, st.last_spv, st.rejected) = (0.0, 0.0, 0);
        }
    }
    Ok(Some(Output { ppv: median(&ppvs), spv: median(&spvs), rr }))
}

// ------------------------------------------------------------------------- method "Philips type"

/// Seconds of wave the default method reads: the last 30 s of the window.
pub const DEFAULT_SECONDS: f64 = 30.0;

/// The PPV of the last 32 s computed the way the Philips IntelliVue numeric was found to be
/// (reconstructed from 100 recordings of 2023 with the monitor's PPV beside the 125 Hz
/// arterial wave; on 40 held-out cases the integer agrees exactly in 56 % of refreshes and
/// within 1 in 91 %). It is not Philips' code; how the monitor blanks the value or treats
/// ectopic beats is not known.
///
/// 1. Beats on the wave resampled to 125 Hz: upstrokes (maximum slope above 40 % of the 98.5th
///    percentile of the slope, per 10 s), SYS the maximum within 0.4 s after the upstroke and
///    DIA the minimum within 0.25 s before it, on the wave smoothed with a Gaussian of 12 ms;
///    PP = round(SYS) − round(DIA + 0.25), in whole mmHg.
/// 2. Four blocks of 8 s ending at the window's end; in each, beats whose PP is more than 20 %
///    from the block median are left out and PPV = 100·(PPmax − PPmin)/((PPmax + PPmin)/2).
/// 3. PPV = the mean of the four, rounded half up. `None` when a block has fewer than 2 beats.
///
/// The monitor shows the value about 5 s after the newest block ends; this filter gives it at
/// the window's end.
pub fn run_philips(vals: &[f64], srate: f64) -> Res<Option<f64>> {
    const FS: f64 = 125.0;
    const BLOCK: f64 = 8.0;
    if !(srate > 0.0) {
        return Ok(None);
    }
    let x = resample_hz(&interp_undefined(vals), srate, FS);
    let n = x.len();
    let dur = n as f64 / FS;
    if dur < 4.0 * BLOCK || x.iter().any(|v| !v.is_finite()) {
        return Ok(None);
    }
    let (t, pp) = philips_beats(&x, FS)?;
    let mut sum = 0.0;
    for j in 0..4 {
        let e = dur - BLOCK * j as f64;
        let mut p: Vec<f64> = t.iter().zip(&pp).filter(|(t, pp)| **t > e - BLOCK && **t <= e && **pp > 3.0 && **pp < 250.0).map(|(_, pp)| *pp).collect();
        if p.len() < 2 {
            return Ok(None);
        }
        let m = median(&p);
        p.retain(|v| (v - m).abs() <= 0.2 * m);
        if p.len() < 2 {
            return Ok(None);
        }
        let (mn, mx) = p.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(*v), b.max(*v)));
        sum += 200.0 * (mx - mn) / (mx + mn);
    }
    Ok(Some((sum / 4.0 + 0.5).floor()))
}

/// Beat times (s, at the systolic peak) and integer pulse pressures of a 125 Hz wave.
fn philips_beats(x: &[f64], fs: f64) -> Res<(Vec<f64>, Vec<f64>)> {
    let n = x.len();
    let (b, a) = butter_low(3, 12.0 / (fs / 2.0))?;
    let xs = filtfilt(&b, &a, x)?;
    let d: Vec<f64> = (0..n).map(|i| if i == 0 { 0.0 } else { xs[i] - xs[i - 1] }).collect();
    // slope threshold: 40 % of the 98.5th percentile per 10 s (median of 5 neighbours), at least 0.08
    let blk = (10.0 * fs) as usize;
    let nb = (n / blk).max(1);
    let p: Vec<f64> = (0..nb).map(|i| percentile(&d[i * blk..((i + 1) * blk).min(n)], 98.5)).collect();
    let p = median_filter_nearest(&p, 5);
    let centres: Vec<f64> = (0..nb).map(|i| (i as f64 + 0.5) * blk as f64).collect();
    let thr: Vec<f64> = (0..n).map(|i| (interp1(&centres, &p, i as f64) * 0.4).max(0.08)).collect();
    let up = find_peaks_height_distance(&d, &thr, (0.24 * fs) as usize);
    let xf = gaussian_filter1d(x, 1.5);
    let (w_pk, w_ft) = ((0.36 * fs) as usize, (0.25 * fs) as usize);
    let (mut t, mut pp) = (Vec::with_capacity(up.len()), Vec::with_capacity(up.len()));
    for (k, &u) in up.iter().enumerate() {
        let e = up.get(k + 1).copied().unwrap_or(n);
        let hi = n.min(u + w_pk).min(e).max(u + 1);
        let ipk = u + (u..hi).fold(0, |best, i| if x[i] > x[u + best] { i - u } else { best });
        let sys = xf[u..n.min(u + w_pk + 6).min(e + 4)].iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v));
        let dia = xf[u.saturating_sub(w_ft)..(u + 7).min(n)].iter().fold(f64::INFINITY, |m, v| m.min(*v));
        t.push(ipk as f64 / fs);
        pp.push(sys.round_ties_even() - (dia + 0.25).round_ties_even());
    }
    Ok((t, pp))
}

/// `np.interp(x, xp, fp)` at one point: linear, the end values outside.
fn interp1(xp: &[f64], fp: &[f64], x: f64) -> f64 {
    if x <= xp[0] {
        return fp[0];
    }
    if x >= xp[xp.len() - 1] {
        return fp[fp.len() - 1];
    }
    let i = xp.partition_point(|v| *v <= x);
    let (x0, x1, y0, y1) = (xp[i - 1], xp[i], fp[i - 1], fp[i]);
    y0 + (y1 - y0) * (x - x0) / (x1 - x0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No panic on missing, flat, absurd, noisy or broken waves at several sample rates
    /// (vrnserver aborts on a panic); a clean wave gives a value.
    #[test]
    fn philips_type_takes_anything() {
        let art = |t: f64| {
            let ph = (t * 1.2) % 1.0;
            let beat = (-((ph - 0.25) / 0.12).powi(2)).exp() + 0.35 * (-((ph - 0.6) / 0.15).powi(2)).exp();
            80.0 + 40.0 * (1.0 + 0.08 * (2.0 * std::f64::consts::PI * 0.25 * t).sin()) * beat
        };
        let mut seed = 7u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f64) / (1u64 << 31) as f64
        };
        for sr in [125.0f64, 100.0, 500.0, 62.5, 1.0, 0.0, -5.0] {
            for len_s in [0.0, 0.01, 5.0, 31.9, 40.0] {
                let n = (sr.max(0.0) * len_s) as usize;
                for kind in 0..8 {
                    let v: Vec<f64> = (0..n)
                        .map(|i| {
                            let t = i as f64 / sr;
                            match kind {
                                0 => f64::NAN,
                                1 => 0.0,
                                2 => 313.0,
                                3 => rnd() * 2e6 - 1e6,
                                4 => if rnd() < 0.5 { f64::NAN } else { art(t) },
                                5 => if i % 2 == 0 { f64::INFINITY } else { f64::NEG_INFINITY },
                                6 => -art(t),
                                _ => art(t),
                            }
                        })
                        .collect();
                    let r = run_philips(&v, sr);
                    if kind == 7 && len_s == 40.0 && sr >= 62.5 {
                        let p = r.unwrap().unwrap();
                        assert!(p > 10.0 && p < 22.0, "sr {sr}: {p}");
                    }
                }
            }
        }
    }
}
