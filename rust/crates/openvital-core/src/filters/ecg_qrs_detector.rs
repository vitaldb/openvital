//! R peaks, QRS widths and a rolling 10-s AFib decision (port of `ecg_qrs_detector.py`).

use crate::dsp::*;
use crate::out::*;
use crate::qrs::{detect_qrs_opt, is_afib, measure_qrs_widths};

pub fn run(vals: &[f64], srate: f64, overlap: f64) -> Res<Out> {
    let data = interp_undefined(vals);
    // no QRS region in the window: no beats (see qrs::detect_qrs_opt)
    let rlist = detect_qrs_opt(&data, srate)?.unwrap_or_default();
    let widths = measure_qrs_widths(&data, srate, &rlist);
    // The first `overlap` seconds are the end of the window before, which gave their beats:
    // given again here they were in the track twice (8 % too many beats at 40 s / 3 s).
    // As ecg_hrv, ecg_mtwa and ecg_classifier do.
    let keep = |i: &usize| !(*i as f64 / srate < overlap);
    let rpeak: Trk = rlist.iter().filter(|i| keep(i)).map(|&i| (N::F(i as f64 / srate), N::I(1))).collect();
    let qrsw: Trk = rlist.iter().zip(&widths).filter(|(i, _)| keep(i)).map(|(&i, &w)| (N::F(i as f64 / srate), N::F(w))).collect();

    let (win_n, hop_n) = (pyround(10.0 * srate) as i64, pyround(5.0 * srate) as i64);
    if hop_n <= 0 {
        return Err("range() arg 3 must not be zero".into());
    }
    let n = data.len() as i64;
    let mut afib: Trk = vec![];
    let mut start = 0;
    while start < (n - win_n + 1).max(1) {
        let end = start + win_n;
        if end > n {
            break;
        }
        if let Ok(v) = is_afib(&data[start as usize..end as usize], srate) {
            afib.push((N::F((start as f64 + win_n as f64 / 2.0) / srate), N::I(v as i64)));
        }
        start += hop_n;
    }
    Ok(Out::Tracks(vec![rpeak, qrsw, afib]))
}
