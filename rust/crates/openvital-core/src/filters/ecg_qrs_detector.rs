//! R peaks, QRS widths and the rule-based AFib decision, from openecg's streaming detector
//! (`openecg_core::QrsStream`).
//!
//! The filter is called every second with the last 5 s (interval 5 s, overlap 4 s) and keeps
//! the detector between calls: the second that is new goes into it, and it gives the beats
//! that became final. Most are 1.5 to 2.5 s old; none is older than the detector's
//! `max_delay_s` (4 s), so with the 1-s step every beat lies in the window. A beat comes out
//! once, 1 to 5 s after it happened. Whether a call continues the one before is seen from
//! the overlap: its samples are those the call before ended with. If not (the first call, a
//! break, another sample rate) the detector starts again on the whole window.
//!
//! The detector runs with openecg's codec check (`codec_sqi` 0.95): in a step where a new beat
//! has SQI below 0.95 the codec_v7 network looks at the last 5 s, and a beat it does not see as
//! a QRS is marked an artefact (NSTDB 12 dB PPV 0.945 -> 0.980; 0.67 ms CPU per second of ECG).
//!
//! Each beat carries openecg's quality marks: SQI (0 to 1; below `SQI_THRESHOLD` = 0.67
//! the beat is likely noise) and ARTIFACT (1 when its shape matches no other beat of the
//! last 10 s nor of the 256 remembered ones, or the baseline jumps across it). Beats are
//! given whatever their marks; leaving them out is the reader's choice. An AFib window
//! with an artifact beat is not decided: one false beat makes the RR intervals irregular.

use crate::dsp::Res;
use crate::out::*;
use openecg_core::{afib_from_beats, QrsStream, StreamParams, CODEC_SQI};

/// Output tracks: RPEAK, QRSW, AFIB, SQI, ARTIFACT.
use std::collections::VecDeque;

/// The AFib rules look at the beats of the last 10 s, every 5 s.
const AFIB_WIN: f64 = 10.0;
const AFIB_HOP: f64 = 5.0;

#[derive(Default)]
pub struct State {
    qs: Option<QrsStream>,
    fs: f64,
    /// the last `overlap` seconds of the window before
    tail: Vec<f64>,
    /// (R peak, width, artifact) not older than an AFib window, by the detector's sample count
    beats: VecDeque<(u64, f64, bool)>,
    /// the sample where the next AFib window ends
    afib_end: u64,
}

pub fn run(vals: &[f64], srate: f64, overlap: f64, st: &mut State) -> Res<Out> {
    let n = vals.len();
    let (mut rpeak, mut qrsw, mut afib, mut sqi, mut art): (Trk, Trk, Trk, Trk, Trk) = (vec![], vec![], vec![], vec![], vec![]);
    if n == 0 {
        *st = State::default(); // no wave: what comes next is a new start
        return Ok(Out::Tracks(vec![rpeak, qrsw, afib, sqi, art]));
    }
    // the codec_v7 network checks the beats of a step where one has SQI below 0.95
    let p = StreamParams { codec_sqi: CODEC_SQI, ..Default::default() };
    let ov = ((overlap * srate).round().max(0.0) as usize).min(n);
    let same = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x == y || (x.is_nan() && y.is_nan()));
    let first = st.qs.is_none();
    let goes_on = !first && st.fs == srate && ov > 0 && ov < n && same(&st.tail, &vals[..ov]);
    if !goes_on {
        *st = State { qs: Some(QrsStream::new(srate, p)?), fs: srate, afib_end: (AFIB_WIN * srate).round() as u64, ..Default::default() };
    }
    let Some(qs) = st.qs.as_mut() else { return Err("no detector".into()) };
    let beats = qs.push(if goes_on { &vals[ov..] } else { vals });
    let seen = qs.samples_seen();
    // the detector's count of the window's first sample
    let base = seen as i64 - n as i64;
    // A new start that is not the first call: the calls before gave the beats up to
    // `lookahead` before their end, which is `overlap - lookahead` here.
    let from = if goes_on || first { 0 } else { ov as i64 - (p.lookahead_s * srate).round() as i64 };
    for b in beats {
        st.beats.push_back((b.index, b.width_ms, b.is_artifact()));
        let i = b.index as i64 - base;
        if i < from.max(0) || i >= n as i64 {
            continue;
        }
        let dt = i as f64 / srate;
        rpeak.push((N::F(dt), N::I(1)));
        qrsw.push((N::F(dt), N::F(b.width_ms)));
        if b.sqi.is_finite() {
            sqi.push((N::F(dt), N::F(b.sqi)));
        }
        art.push((N::F(dt), N::I(b.is_artifact() as i64)));
    }
    // An AFib window is judged when no beat of it can come any more (the detector's
    // `max_delay_s`) and is given at its end, which lies in this window.
    let (win, hop, wait) = ((AFIB_WIN * srate).round() as u64, ((AFIB_HOP * srate).round() as u64).max(1), (p.max_delay_s * srate).round() as u64);
    while seen >= st.afib_end + wait {
        let lo = st.afib_end.saturating_sub(win);
        while st.beats.front().is_some_and(|b| b.0 < lo) {
            st.beats.pop_front();
        }
        let inwin: Vec<(u64, f64, bool)> = st.beats.iter().filter(|b| b.0 < st.afib_end).copied().collect();
        let clean = !inwin.iter().any(|b| b.2);
        let (idx, wid): (Vec<u64>, Vec<f64>) = inwin.iter().map(|b| (b.0, b.1)).unzip();
        let i = st.afib_end as i64 - base;
        if let (Ok(a), true) = (afib_from_beats(&idx, &wid, srate), clean && i >= 0 && i <= n as i64) {
            afib.push((N::F(i as f64 / srate), N::I(a.is_afib as i64)));
        }
        st.afib_end += hop;
    }
    st.tail = vals[n - ov..].to_vec();
    Ok(Out::Tracks(vec![rpeak, qrsw, afib, sqi, art]))
}
