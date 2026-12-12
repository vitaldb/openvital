//! Heart rate variability (port of `ecg_hrv.py`).

use crate::dsp::*;
use crate::out::*;
use crate::qrs::detect_qrs;

/// `data[from:to]` with Python's slice rules (a negative start counts from the end).
fn pyslice(data: &[f64], from: i64, to: i64) -> &[f64] {
    let n = data.len() as i64;
    let f = if from < 0 { (from + n).max(0) } else { from.min(n) };
    let t = if to < 0 { (to + n).max(0) } else { to.min(n) };
    if t > f { &data[f as usize..t as usize] } else { &[] }
}

pub fn run(vals: &[f64], srate: f64, interval: &N, overlap: f64) -> Res<Out> {
    let data = interp_undefined(vals);
    // beats after the overlap, with room for the 200-ms template at both ends
    let w = (0.1 * srate) as i64;
    let n_data = data.len() as i64;
    let rlist: Vec<usize> = detect_qrs(&data, srate)?
        .into_iter()
        .filter(|&r| overlap <= r as f64 / srate && w <= r as i64 && r as i64 <= n_data - w)
        .collect();
    if rlist.len() < 2 {
        return Ok(Out::Null);
    }

    // correlation of every QRS with the average QRS
    let qrslist: Vec<&[f64]> = rlist.iter().map(|&r| pyslice(&data, r as i64 - w, r as i64 + w)).collect();
    let mut avg = vec![0.0; qrslist[0].len()];
    for q in &qrslist {
        for (a, v) in avg.iter_mut().zip(q.iter()) {
            *a += v;
        }
    }
    for a in avg.iter_mut() {
        *a /= qrslist.len() as f64;
    }
    let celist: Vec<f64> = qrslist.iter().map(|q| corrcoef(q, &avg)).collect();

    let rri: Vec<f64> = rlist.windows(2).map(|p| (p[1] - p[0]) as f64 / srate * 1000.0).collect();
    let mut nni: Vec<f64> = vec![];
    let mut ret_nni: Vec<(f64, f64)> = vec![];
    for i in 0..rlist.len() - 1 {
        if celist[i] < 0.9 || celist[i + 1] < 0.9 {
            continue;
        }
        let med = median(&rri[i.saturating_sub(5)..rri.len().min(i + 5)]);
        if med * 0.5 <= rri[i] && rri[i] <= med * 1.5 {
            nni.push(rri[i]);
            ret_nni.push((rlist[i + 1] as f64 / srate, rri[i]));
        }
    }

    // NN-interval series at 200 Hz by linear interpolation, mean removed, Hamming window;
    // one-sided power spectral density 2 |X|^2 / (fs * sum(win^2)) in ms2/Hz
    let has_spectrum = ret_nni.len() >= 2;
    let (mut vlf, mut lf, mut hf) = (0.0, 0.0, 0.0);
    if has_spectrum {
        let nni_srate = 200.0;
        let n = (data.len() as f64 / srate * nni_srate).ceil() as usize;
        let mut series = vec![f64::NAN; n];
        for &(dt, v) in &ret_nni {
            *series.get_mut((dt * nni_srate) as usize).ok_or("list assignment index out of range")? = v;
        }
        let mut series = interp_undefined(&series);
        let mu = mean(&series);
        let win = hamming(n);
        for (v, h) in series.iter_mut().zip(&win) {
            *v = (*v - mu) * h;
        }
        let denom = nni_srate * np_sum(&win.iter().map(|h| h * h).collect::<Vec<f64>>());
        let mag = fft_abs(&series);
        for k in 0..n {
            let f = k as f64 * nni_srate / n as f64;
            let psd = 2.0 * mag[k].powi(2) / denom;
            if f < 0.0033 {
            } else if f < 0.04 {
                vlf += psd;
            } else if f < 0.15 {
                lf += psd;
            } else if f < 0.4 {
                hf += psd;
            } else {
                break;
            }
        }
        vlf *= nni_srate / n as f64;
        lf *= nni_srate / n as f64;
        hf *= nni_srate / n as f64;
    }
    let tp = vlf + lf + hf;

    let dnni: Vec<f64> = nni.windows(2).map(|p| (p[1] - p[0]).abs()).collect();
    let nn50 = dnni.iter().filter(|d| **d > 50.0).count();
    let ss = dnni.iter().fold(0.0, |acc, d| acc + d * d);

    let one = |v: f64, present: bool| -> Trk { if present { vec![(interval.clone(), N::F(v))] } else { vec![] } };
    Ok(Out::Tracks(vec![
        one(std(&nni), !nni.is_empty()),
        one((ss / dnni.len() as f64).sqrt(), !dnni.is_empty()),
        one(nn50 as f64 * 100.0 / dnni.len() as f64, !dnni.is_empty()),
        ret_nni.iter().map(|&(dt, v)| (N::F(dt), N::F(v))).collect(),
        one(tp, has_spectrum),
        one(vlf, has_spectrum),
        one(lf, has_spectrum),
        one(hf, has_spectrum),
        one(lf / hf, has_spectrum && hf != 0.0),
    ]))
}
