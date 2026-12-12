//! Pulse transit time from ECG and pleth (port of `pleth_ptt.py`).

use crate::dsp::*;
use crate::out::*;
use crate::qrs::detect_qrs;

pub fn run(ecg: &[f64], ecg_srate: f64, pleth: &[f64], pleth_srate: f64, interval: f64, overlap: f64) -> Res<Out> {
    // a window without one of the waves (a host sends an empty track, srate 1): nothing
    if ecg.is_empty() || pleth.is_empty() {
        return Ok(Out::Null);
    }
    let ecg_data = interp_undefined(ecg);
    let pleth_data = band_pass(&interp_undefined(pleth), pleth_srate, 0.5, 15.0)?;

    let rlist = detect_qrs(&ecg_data, ecg_srate)?;
    let (minlist, maxlist) = detect_peaks(&pleth_data, pleth_srate)?;

    let dpleth: Vec<f64> = pleth_data.windows(2).map(|w| w[1] - w[0]).collect();
    let mut dmaxlist = Vec::with_capacity(minlist.len());
    for i in 0..minlist.len() {
        dmaxlist.push(max_idx(&dpleth, minlist[i] as i64, maxlist[i + 1] as i64)?);
    }

    // The pulse of a beat: the first foot (min) after its R peak and before the next one,
    // with the steepest upstroke and the peak that follow it
    // (minlist[k] < dmaxlist[k] < maxlist[k+1] are one pulse).
    let (mut tmin, mut tdmax, mut tmax): (Trk, Trk, Trk) = (vec![], vec![], vec![]);
    for i in 0..rlist.len().saturating_sub(1) {
        if minlist.is_empty() || maxlist.is_empty() {
            continue;
        }
        let rpeak_dt = rlist[i] as f64 / ecg_srate;
        let rpeak_dt_next = rlist[i + 1] as f64 / ecg_srate;
        if rpeak_dt < overlap {
            continue;
        }
        let Some(k) = minlist.iter().position(|&v| v as f64 > rpeak_dt * pleth_srate) else { continue };
        if minlist[k] as f64 > rpeak_dt_next * pleth_srate {
            continue;
        }
        let (fmin, fdmax, fmax) = (minlist[k], dmaxlist[k], maxlist[k + 1]);
        let max_dt = fmax as f64 / pleth_srate;
        if max_dt > interval {
            continue;
        }
        let (min_dt, dmax_dt) = (fmin as f64 / pleth_srate, fdmax as f64 / pleth_srate);
        tmax.push((N::F(max_dt), N::F((max_dt - rpeak_dt) * 1000.0)));
        tdmax.push((N::F(dmax_dt), N::F((dmax_dt - rpeak_dt) * 1000.0)));
        tmin.push((N::F(min_dt), N::F((min_dt - rpeak_dt) * 1000.0)));
    }
    // in the order of cfg['outputs']; the R peaks of the overlap were given by the window before
    let rpeaks: Trk = rlist.iter().map(|&i| i as f64 / ecg_srate).filter(|dt| *dt >= overlap).map(|dt| (N::F(dt), N::I(1))).collect();
    Ok(Out::Tracks(vec![tmin, tdmax, tmax, rpeaks]))
}
