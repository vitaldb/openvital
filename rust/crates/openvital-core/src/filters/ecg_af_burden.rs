//! Atrial fibrillation as episodes and burden, from openecg's codec_v7 network.
//!
//! Each call adds a 30-s epoch (the window's last 30 s; the minute before it gives the AF
//! offset a place to go). Its beats come from openecg's detector with the codec check (as
//! `ecg_qrs_detector`). Each of its three 10-s parts whose beats are all clean (no artefact,
//! SQI at least 0.67) and number at least 5 is AF when codec_v7's rhythm head labels more
//! than half its samples AF. An epoch is AF when at least two parts are, not AF when at least
//! two are not, and undecided (noise, too few clean parts) otherwise: an undecided epoch
//! counts neither way. On the MIT-BIH AF database (first 2 h of 23 records, 30-s epochs;
//! the database is among those openecg trained the rhythm head on) Se 96.8 %, Sp 98.2 %,
//! PPV 93.7 %, 10 % undecided; openecg's RR rules in its place gave Se 76 %, Sp 95 %. On
//! the Long-Term AF database, which openecg did not train on (first hour of 40 records, 128 Hz),
//! Se 95.0 %, Sp 95.0 %, PPV 93.1 %, 9.6 % undecided; burden per record within 4.4 points on
//! average (r = 0.94).
//!
//! - AF: 1 / 0 per decided epoch, at its end.
//! - AF_BURDEN: % of the decided time that was AF, from the start of the bed.
//! - AF_HR: the ventricular rate (median of the RR intervals) of an AF epoch.
//! - AF_EVENT: "AF onset" at the start of the first AF epoch after sinus, "AF offset" at the
//!   end of the last AF epoch once two decided epochs in a row (1 min) are not AF.

use crate::dsp::{median, Res};
use crate::out::*;
use openecg_core::{Beat, QrsStream, StreamParams, CODEC_SQI, SQI_THRESHOLD};

#[derive(Default)]
pub struct State {
    decided_s: f64,
    af_s: f64,
    in_af: bool,
    /// decided non-AF epochs since the last AF epoch
    sinus_run: u32,
    /// end of the last AF epoch, s before the end of the current window
    last_af_end_ago: f64,
}

/// The beats of a window from a fresh detector with the codec check.
pub fn window_beats(vals: &[f64], srate: f64) -> Res<Vec<Beat>> {
    let p = StreamParams { codec_sqi: CODEC_SQI, ..Default::default() };
    let mut qs = QrsStream::new(srate, p)?;
    let mut b = qs.push(vals);
    b.extend(qs.flush());
    b.sort_by_key(|b| b.index);
    b.dedup_by_key(|b| b.index);
    Ok(b)
}

pub fn clean(b: &Beat) -> bool {
    !b.is_artifact() && b.sqi >= SQI_THRESHOLD
}

/// Share of the samples of a 10-s part that codec_v7's rhythm head labels AF.
fn codec_af(part: &[f64], srate: f64) -> Res<f64> {
    use openecg_core::codec::{Codec, CODEC_FS, MAX_SAMPLES, RHYTHM_AF};
    let x = if (srate - CODEC_FS).abs() < 1e-9 { part.to_vec() } else { crate::dsp::resample_hz(part, srate, CODEC_FS) };
    let x = &x[..x.len().min(MAX_SAMPLES)];
    let lab = Codec::v7()?.logits(x)?.rhythm_labels();
    Ok(lab.iter().filter(|l| **l as usize == RHYTHM_AF).count() as f64 / lab.len().max(1) as f64)
}

pub fn run(vals: &[f64], srate: f64, interval: f64, overlap: f64, st: &mut State) -> Res<Out> {
    let hop = interval - overlap;
    let empty = || Ok(Out::Tracks(vec![vec![], vec![], vec![], vec![]]));
    if vals.iter().filter(|v| v.is_finite()).count() < (10.0 * srate) as usize {
        st.last_af_end_ago += hop;
        return empty();
    }
    let beats = window_beats(vals, srate)?;
    let len_s = vals.len() as f64 / srate;
    // judge the 10-s parts of the new part of the window
    let (mut yes, mut no) = (0, 0);
    let mut t = overlap;
    while t + 10.0 <= len_s + 1e-9 {
        let part: Vec<&Beat> = beats.iter().filter(|b| (t..t + 10.0).contains(&(b.index as f64 / srate))).collect();
        if part.len() >= 5 && part.iter().all(|b| clean(b)) {
            let i0 = (t * srate) as usize;
            let i1 = (((t + 10.0) * srate) as usize).min(vals.len());
            if let Ok(f) = codec_af(&vals[i0..i1], srate) {
                if f > 0.5 { yes += 1 } else { no += 1 }
            }
        }
        t += 10.0;
    }
    let dt = N::F(interval);
    let (mut af, mut burden, mut hr, mut ev): (Trk, Trk, Trk, Trk) = (vec![], vec![], vec![], vec![]);
    let decided = if yes >= 2 { Some(true) } else if no >= 2 { Some(false) } else { None };
    st.last_af_end_ago += hop;
    match decided {
        Some(true) => {
            st.decided_s += hop;
            st.af_s += hop;
            if !st.in_af {
                ev.push((N::F(overlap), N::S("AF onset".into())));
                st.in_af = true;
            }
            st.sinus_run = 0;
            st.last_af_end_ago = 0.0;
            let rr: Vec<f64> = beats.windows(2).filter(|w| clean(&w[0]) && clean(&w[1])).map(|w| (w[1].index - w[0].index) as f64 / srate).collect();
            if !rr.is_empty() {
                hr.push((dt.clone(), N::F(60.0 / median(&rr))));
            }
        }
        Some(false) => {
            st.decided_s += hop;
            st.sinus_run += 1;
            if st.in_af && st.sinus_run >= 2 {
                // the episode ended where its last AF epoch did; that may be a window before
                let at = interval - st.last_af_end_ago;
                ev.push((N::F(at.max(0.0)), N::S("AF offset".into())));
                st.in_af = false;
            }
        }
        None => {}
    }
    if let Some(a) = decided {
        af.push((dt.clone(), N::I(a as i64)));
    }
    if st.decided_s > 0.0 {
        burden.push((dt, N::F(100.0 * st.af_s / st.decided_s)));
    }
    Ok(Out::Tracks(vec![af, burden, hr, ev]))
}
