//! PVI - Plethysmographic Variability Index (port of `openvital/filters/pleth_pvi.py`).
//!
//! The smoothed value is carried from call to call, per bed (`cfg['state']['pp']` in Python).

use crate::dsp::*;
use crate::out::*;

fn b(u: f64) -> f64 {
    if (-5.0..=5.0).contains(&u) { (-u * u / 2.0).exp() } else { 0.0 }
}

/// Gaussian-weighted envelope through the given beats, evaluated at every sample.
/// `None` where no beat is within reach (the Python arrays keep their initial 0 there).
pub(crate) fn envelope(data: &[f64], idxs: &[usize], srate: f64) -> Vec<Option<f64>> {
    let x: Vec<f64> = idxs.iter().map(|&i| data[i]).collect();
    (0..data.len())
        .map(|i| {
            let (mut s, mut d) = (0.0, 0.0);
            for (k, &idx) in idxs.iter().enumerate() {
                let be = b((i as f64 - idx as f64) / (0.2 * srate));
                s += be;
                d += x[k] * be;
            }
            if s != 0.0 { Some(d / s) } else { None }
        })
        .collect()
}

#[derive(Default)]
pub struct State {
    pub pp: f64,
}

pub fn run(vals: &[f64], srate: f64, interval: &N, st: &mut State) -> Res<Out> {
    let data = resample_hz(&interp_undefined(vals), srate, 100.0);
    let srate = 100.0;
    if (data.len() as f64) < 30.0 * srate {
        return Ok(Out::Null);
    }
    let (minlist, maxlist) = detect_peaks(&data, srate)?;
    let maxlist: Vec<usize> = maxlist.into_iter().skip(1).collect();

    let zero = |e: Vec<Option<f64>>| -> Vec<f64> { e.into_iter().map(|v| v.unwrap_or(0.0)).collect() };
    let le = zero(envelope(&data, &minlist, srate));
    let ue = zero(envelope(&data, &maxlist, srate));
    let re: Vec<f64> = ue.iter().zip(&le).map(|(u, l)| (u - l).max(0.0)).collect();

    let rr = estimate_resp_rate(&re, srate)?;
    let nsamp = (srate * 60.0 / rr) as i64;
    if nsamp == 0 {
        return Err("division by zero".into());
    }
    let m = (data.len() as f64 / nsamp as f64) as i64;
    let mut pps: Trk = vec![];
    for i in 0..(m - 1).max(0) {
        let imax = max_idx(&re, i * nsamp, (i + 2) * nsamp)?;
        let imin = min_idx(&re, i * nsamp, (i + 2) * nsamp)?;
        let (ppmax, ppmin) = (re[imax], re[imin]);
        if ppmax + ppmin <= 0.0 {
            continue;
        }
        let ppe = 2.0 * (ppmax - ppmin) / (ppmax + ppmin) * 100.0;
        if ppe > 50.0 || ppe < 0.0 {
            continue;
        }
        let mut pp = st.pp;
        if pp == 0.0 {
            pp = ppe;
        }
        let err = (ppe - pp).abs();
        if err < 1.0 {
            pp = ppe;
        } else if err < 25.0 {
            pp = (pp + ppe) / 2.0;
        }
        st.pp = pp;
        pps.push((N::F((i * nsamp) as f64 / srate), N::F(pp)));
    }
    Ok(Out::Tracks(vec![Out::one(interval, rr), pps]))
}
