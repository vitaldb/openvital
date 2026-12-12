//! ART - Pulse Pressure Variation (port of `openvital/filters/abp_ppv.py`).

use crate::dsp::*;

/// What the Python module keeps in the globals `last_ppv` / `last_spv`: one per bed here.
#[derive(Default, Clone, Debug)]
pub struct State {
    pub last_ppv: f64,
    pub last_spv: f64,
}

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
        if st.last_ppv == 0.0 {
            st.last_ppv = ppv;
        } else if (st.last_ppv - ppv).abs() <= 1.0 {
            ppv = st.last_ppv;
        } else if (st.last_ppv - ppv).abs() <= 25.0 {
            ppv = (ppv + st.last_ppv) * 0.5;
            st.last_ppv = ppv;
        } else {
            continue;
        }
        if st.last_spv == 0.0 {
            st.last_spv = spv;
        } else if (st.last_spv - spv).abs() <= 1.0 {
            spv = st.last_spv;
        } else if (st.last_spv - spv).abs() <= 25.0 {
            spv = (spv + st.last_spv) * 0.5;
            st.last_spv = spv;
        } else {
            continue;
        }
        ppvs.push(ppv);
        spvs.push(spv);
    }
    Ok(Some(Output { ppv: median(&ppvs), spv: median(&spvs), rr }))
}
