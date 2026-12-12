//! Delta POP - variation of the pleth waveform amplitude (port of `pleth_dpop.py`).

use super::pleth_pvi::envelope;
use crate::dsp::*;
use crate::out::*;

/// The Python module's global `last_ppv`: one per bed here.
#[derive(Default, Clone, Debug)]
pub struct State {
    pub last_ppv: f64,
}

pub fn run(vals: &[f64], srate: f64, interval: &N, st: &mut State) -> Res<Out> {
    let data = resample_hz(&interp_undefined(vals), srate, 100.0);
    let srate = 100.0;
    if (data.len() as f64) < 30.0 * srate {
        return Ok(Out::Null);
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
        return Ok(Out::Null);
    }
    let mut avgbeat = vec![0.0; 128];
    for bt in &valid {
        for (a, v) in avgbeat.iter_mut().zip(bt.iter()) {
            *a += v;
        }
    }
    for a in avgbeat.iter_mut() {
        *a /= valid.len() as f64;
    }
    if std(&beatlens) > mean(&beatlens) * 0.2 {
        return Ok(Out::Null); // irregular rhythm
    }

    let mut pulse: Vec<(f64, f64)> = vec![]; // (dt, pulse amplitude) of beats resembling the average
    for i in 0..nb {
        let Some(bt) = &beats[i] else { continue };
        if corrcoef(&avgbeat, bt) < 0.9 {
            continue;
        }
        pulse.push((minlist[i] as f64 / srate, data[maxlist[i]] - data[minlist[i]]));
    }

    let lower = envelope(&data, &minlist, srate);
    let upper = envelope(&data, &maxlist, srate);
    let env: Vec<f64> = upper.iter().zip(&lower).map(|(u, l)| (u.unwrap_or(0.0) - l.unwrap_or(0.0)).max(0.0)).collect();
    let rr = estimate_resp_rate(&env, srate)?;

    let nsamp = (srate * 60.0 / rr) as i64;
    if nsamp == 0 {
        return Err("division by zero".into());
    }
    let m = (data.len() as f64 / nsamp as f64) as i64;
    let steps = if m - 1 > 0 { ((m - 1) as f64 / 0.5).ceil() as i64 } else { 0 };
    let mut pps: Trk = vec![];
    for s in 0..steps {
        let ib = s as f64 * 0.5;
        let (from, to) = (ib * nsamp as f64, (ib + 1.0) * nsamp as f64);
        let sel: Vec<f64> = pulse.iter().filter(|(dt, _)| from < dt * srate && dt * srate < to).map(|p| p.1).collect();
        if sel.len() < 4 {
            continue;
        }
        let pmin = sel.iter().cloned().fold(f64::INFINITY, f64::min);
        let pmax = sel.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut ppv = 2.0 * (pmax - pmin) / (pmax + pmin) * 100.0;
        if !(0.0 < ppv && ppv < 50.0) {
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
        pps.push((N::F((ib + 1.0) * nsamp as f64 / srate), N::I(ppv as i64)));
    }
    let pulse_trk: Trk = pulse.iter().map(|&(dt, v)| (N::F(dt), N::F(v))).collect();
    Ok(Out::Tracks(vec![pps, pulse_trk, Out::one(interval, rr)]))
}
