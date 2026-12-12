//! Beat types and noise intervals from openecg: the streaming QRS detector
//! (`openecg_core::QrsStream`, with its codec check) finds the beats and judges their quality,
//! and the codec_v7 network (`openecg_core::codec::classify_beats`) gives each beat its type.
//!
//! It replaces a per-candidate CNN (UniMSNet) with rule-based noise intervals that flagged
//! 42 to 49 % of clean ECG as noise (MIT-BIH DS2, INCART) and cost 6.8 ms CPU per second of ECG.
//! Measured by openecg on held-out data (beats within 150 ms, Se / PPV):
//!
//! | | MIT-BIH DS2 | INCART I09–I23 |
//! |---|---|---|
//! | N | 0.990 / 0.952 | 0.961 / 0.983 |
//! | V | 0.933 / 0.958 | 0.810 / 0.968 |
//!
//! Output, one text track BEAT_NOISE, as before:
//! - at each beat its type: `N` (sinus), `V` (PVC), `P` (paced), `F` (fusion), `U` (unknown, or
//!   a beat of low quality: SQI below 0.67 or an artefact by shape / baseline step).
//!   Supraventricular beats (S) are not told apart: the network's training labels merge them
//!   with sinus, and an RR rule was not reliable (MIT-BIH DS2 Se 0.10).
//! - `Noise_startK` / `Noise_endK` around noise: 1 s on both sides of a low-quality beat, and
//!   every gap of more than 3 s between good beats (a flat or lost lead gives no beat at all).
//!   K numbers the intervals of a session; an interval can begin in one window and end in a
//!   later one.
//!
//! Called every 8 s with the last 16 s (interval 16, overlap 8); the detector is kept between
//! calls like `ecg_qrs_detector`'s. Beats come 1.5 to 4 s after they happened, noise intervals
//! 7 s (they wait until no beat that would end a gap can come any more).

use crate::dsp::*;
use crate::out::*;
use openecg_core::codec::{classify_beats, BEAT_FUSION, BEAT_PACED, BEAT_PVC, BEAT_SINUS};
use openecg_core::{QrsStream, StreamParams, CODEC_SQI, SQI_THRESHOLD};

/// Seconds a noise decision waits: the detector's 4 s, and the 3 s a gap must exceed.
const DECIDE_LAG: f64 = 7.0;
const GAP: f64 = 3.0;
const PAD: f64 = 1.0;

#[derive(Default)]
pub struct State {
    qs: Option<QrsStream>,
    fs: f64,
    /// the last `overlap` seconds of the window before
    tail: Vec<f64>,
    /// (sample, good) of the beats not older than what is still to be decided, by the detector's count
    beats: Vec<(u64, bool)>,
    /// good beat before `decided` (a gap is measured from it)
    last_good: Option<u64>,
    /// samples before this are decided
    decided: u64,
    /// the open noise interval's number
    open: Option<u64>,
    count: u64,
}

fn params() -> StreamParams {
    StreamParams { codec_sqi: CODEC_SQI, ..Default::default() }
}

pub fn run(vals: &[f64], srate: f64, overlap: f64, st: &mut State) -> Res<Out> {
    let n = vals.len();
    let mut track: Trk = vec![];
    if n == 0 || !(srate > 0.0) {
        *st = State::default();
        return Ok(Out::Tracks(vec![track]));
    }
    let p = params();
    let ov = ((overlap * srate).round().max(0.0) as usize).min(n);
    let same = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x == y || (x.is_nan() && y.is_nan()));
    let first = st.qs.is_none();
    let goes_on = !first && st.fs == srate && ov > 0 && ov < n && same(&st.tail, &vals[..ov]);
    let lag = (DECIDE_LAG * srate).round() as u64;
    if !goes_on {
        // a new start: an interval left open ends where the last window ended
        let mut end = vec![];
        if let Some(k) = st.open {
            end.push((N::F(0.0), N::S(format!("Noise_end{k}"))));
        }
        let count = st.count;
        *st = State { qs: Some(QrsStream::new(srate, p)?), fs: srate, count, ..Default::default() };
        // what the windows before decided: up to `lag` before their end
        st.decided = if first { 0 } else { (ov as u64).saturating_sub(lag) };
        track.extend(end);
    }
    let Some(qs) = st.qs.as_mut() else { return Err("no detector".into()) };
    let beats = qs.push(if goes_on { &vals[ov..] } else { vals });
    let seen = qs.samples_seen();
    let base = seen as i64 - n as i64;
    let from = if goes_on || first { 0 } else { ov as i64 - (p.lookahead_s * srate).round() as i64 };

    // beat types: the codec over the stretch that holds this call's beats
    let new: Vec<(usize, bool)> = beats
        .iter()
        .filter_map(|b| {
            let i = b.index as i64 - base;
            let good = !(b.sqi < SQI_THRESHOLD) && !b.is_artifact();
            (i >= from.max(0) && i < n as i64).then_some((i as usize, good))
        })
        .collect();
    for b in &beats {
        st.beats.push((b.index, !(b.sqi < SQI_THRESHOLD) && !b.is_artifact()));
    }
    if !new.is_empty() {
        let m = srate as usize; // 1 s on both sides: 8 s of beats fit one 10.24-s codec window
        let lo = new[0].0.saturating_sub(m);
        let hi = (new[new.len() - 1].0 + m).min(n);
        let x = interp_undefined(&vals[lo..hi]);
        let at: Vec<usize> = new.iter().map(|b| b.0 - lo).collect();
        let kinds = if x.iter().all(|v| v.is_finite()) { classify_beats(&x, srate, &at, 1.0).ok() } else { None };
        for (k, &(i, good)) in new.iter().enumerate() {
            let label = match kinds.as_ref().and_then(|c| c[k].kind()) {
                _ if !good => "U",
                Some(BEAT_SINUS) => "N",
                Some(BEAT_PVC) => "V",
                Some(BEAT_PACED) => "P",
                Some(BEAT_FUSION) => "F",
                _ => "U",
            };
            track.push((N::F(i as f64 / srate), N::S(label.into())));
        }
    }

    // noise, decided up to `lag` before the end: no beat of that stretch can come any more,
    // nor one that would end a gap begun in it
    let upto = seen.saturating_sub(lag);
    if upto > st.decided {
        st.beats.sort_by_key(|b| b.0);
        let (pad, gap) = ((PAD * srate).round() as u64, (GAP * srate).round() as u64);
        let good: Vec<u64> = st.beats.iter().filter(|b| b.1).map(|b| b.0).collect();
        let bad: Vec<u64> = st.beats.iter().filter(|b| !b.1).map(|b| b.0).collect();
        let noisy = |t: u64| -> bool {
            if bad.iter().any(|&b| t + pad >= b && t <= b + pad) {
                return true;
            }
            let next = good.iter().find(|&&g| g > t).copied();
            let prev = good.iter().rev().find(|&&g| g <= t).copied().or(st.last_good);
            match (prev, next) {
                (Some(a), Some(b)) => b - a > gap,
                (Some(a), None) => seen - a > gap + (p.max_delay_s * srate).round() as u64, // none can still close it
                (None, _) => false, // nothing to measure from (the start)
            }
        };
        let mut t = st.decided;
        while t < upto {
            let on = noisy(t);
            if on != st.open.is_some() {
                let dt = (t as i64 - base) as f64 / srate;
                if on {
                    st.count += 1;
                    st.open = Some(st.count);
                    track.push((N::F(dt.max(0.0)), N::S(format!("Noise_start{}", st.count))));
                } else if let Some(k) = st.open.take() {
                    track.push((N::F(dt.max(0.0)), N::S(format!("Noise_end{k}"))));
                }
            }
            t += 1;
        }
        st.last_good = good.iter().rev().find(|&&g| g < upto).copied().or(st.last_good);
        st.decided = upto;
        // keep the beats a later decision can need
        let keep_from = upto.saturating_sub(pad + gap);
        st.beats.retain(|b| b.0 >= keep_from);
    }
    track.sort_by(|a, b| match (&a.0, &b.0) {
        (N::F(x), N::F(y)) => x.total_cmp(y),
        _ => std::cmp::Ordering::Equal,
    });
    st.tail = vals[n - ov..].to_vec();
    Ok(Out::Tracks(vec![track]))
}
