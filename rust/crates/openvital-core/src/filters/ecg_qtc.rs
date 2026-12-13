//! QT and corrected QT every 30 s, from openecg's codec_v7 network, which labels each sample
//! (at 500 Hz) as P, QRS, T or other.
//!
//! The window is read in 10-s parts (the network's input). In each, a beat's QT runs from the
//! first sample of a QRS run to the last of the T run that follows it within 600 ms; a beat
//! cut by the part's edges is not measured. A beat counts when openecg's detector (as in
//! `ecg_af_burden`) found a clean beat (no artefact, SQI at least 0.67) in its QRS, the QRS is
//! narrower than 160 ms, and the RR before it is within 15 % of the median. With at least 5
//! such beats the window gives the median QT; a window whose RR intervals vary by more than
//! 15 % (atrial fibrillation, frequent ectopy) gives nothing, as the correction is not
//! meaningful there. QTcB = QT / sqrt(RR) (Bazett), QTcF = QT / RR^(1/3) (Fridericia), RR the
//! median RR in seconds.

use super::ecg_af_burden::{clean, window_beats};
use crate::dsp::{median, resample_hz, Res};
use crate::out::*;
use openecg_core::codec::{Codec, CODEC_FS};

pub struct Qt {
    pub qt_ms: f64,
    pub rr_s: f64,
    pub beats: usize,
}

const PART: usize = 5000;
const QRS: u8 = 2;
const T: u8 = 3;

/// (QRS onset, T end) at 500 Hz of the complete beats of one part, from its first sample `off`.
fn part_beats(codec: &Codec, x: &[f64], off: usize) -> Res<Vec<(usize, usize)>> {
    if x.iter().filter(|v| v.is_finite()).count() < x.len() * 9 / 10 {
        return Ok(vec![]);
    }
    let lab = codec.logits(x)?.frame_labels();
    let n = lab.len();
    let mut out = vec![];
    let mut i = 0;
    while i < n {
        if lab[i] != QRS {
            i += 1;
            continue;
        }
        let on = i;
        while i < n && lab[i] == QRS {
            i += 1;
        }
        let qrs_end = i;
        // a QRS that starts with the part or reaches its end is cut
        if on == 0 || qrs_end >= n || (qrs_end - on) as f64 >= 0.16 * CODEC_FS {
            continue;
        }
        // the T run after it, within 600 ms of the onset, before another QRS
        let lim = (on + (0.6 * CODEC_FS) as usize).min(n);
        let mut j = qrs_end;
        while j < lim && lab[j] != T && lab[j] != QRS {
            j += 1;
        }
        if j >= lim || lab[j] != T {
            continue;
        }
        while j < n && lab[j] == T {
            j += 1;
        }
        if j >= n {
            continue;
        }
        out.push((off + on, off + j));
    }
    Ok(out)
}

/// QT of the window, or None when it has no reliable one.
pub fn measure(vals: &[f64], srate: f64) -> Res<Option<Qt>> {
    if vals.iter().filter(|v| v.is_finite()).count() < (10.0 * srate) as usize {
        return Ok(None);
    }
    let beats = window_beats(vals, srate)?;
    let rr: Vec<f64> = beats.windows(2).map(|w| (w[1].index - w[0].index) as f64 / srate).collect();
    if rr.len() < 5 {
        return Ok(None);
    }
    let rr_med = median(&rr);
    let sd = (rr.iter().map(|r| (r - rr_med).powi(2)).sum::<f64>() / rr.len() as f64).sqrt();
    if sd > 0.15 * rr_med {
        return Ok(None);
    }
    // clean regular R peaks, in seconds
    let good: Vec<f64> = beats
        .iter()
        .enumerate()
        .filter(|(k, b)| *k > 0 && clean(b) && b.width_ms < 160.0 && (rr[k - 1] - rr_med).abs() <= 0.15 * rr_med)
        .map(|(_, b)| b.index as f64 / srate)
        .collect();
    let x = if (srate - CODEC_FS).abs() < 1e-9 { vals.to_vec() } else { resample_hz(vals, srate, CODEC_FS) };
    let codec = Codec::v7()?;
    let mut qts = vec![];
    for s in (0..x.len()).step_by(PART) {
        let e = (s + PART).min(x.len());
        if e - s < PART / 2 {
            break;
        }
        for (on, tend) in part_beats(codec, &x[s..e], s)? {
            let (on_s, end_s) = (on as f64 / CODEC_FS, tend as f64 / CODEC_FS);
            // the detector's R peak lies within the QRS (onset to onset + 160 ms)
            if good.iter().any(|r| *r >= on_s - 0.02 && *r <= on_s + 0.16) {
                qts.push((end_s - on_s) * 1000.0);
            }
        }
    }
    if qts.len() < 5 {
        return Ok(None);
    }
    let qt_ms = median(&qts);
    if !(200.0..=700.0).contains(&qt_ms) {
        return Ok(None);
    }
    Ok(Some(Qt { qt_ms, rr_s: rr_med, beats: qts.len() }))
}

pub fn run(vals: &[f64], srate: f64, interval: &N) -> Res<Out> {
    let Some(q) = measure(vals, srate)? else { return Ok(Out::Tracks(vec![vec![], vec![], vec![]])) };
    let one = |v: f64| vec![(interval.clone(), N::F(v))];
    Ok(Out::Tracks(vec![one(q.qt_ms), one(q.qt_ms / q.rr_s.sqrt()), one(q.qt_ms / q.rr_s.cbrt())]))
}
