//! Hypotension burden: the area under a MAP of 65 mmHg (or the `threshold` option), the time
//! below it and the time-weighted average, from the start of the bed's stream.
//!
//! Each call adds its new minute (the window less the overlap, which only gives the artefact
//! checks the seconds before it). The minute's MAP is
//! - from the arterial wave: the mean of its clean beats (`art_beats`: no flush, blood sample,
//!   disconnected or damped line, single jumping beat), when they cover half the minute;
//! - otherwise from the last non-invasive MAP (20-200 mmHg) if it is at most 15 min old;
//! - otherwise none: the minute is not monitored and counts neither way.
//! AUC (mmHg x min) adds (threshold - MAP) for each monitored minute below it; TWA is AUC
//! divided by the monitored minutes.

use super::art_beats::{clean_beats, weighted};
use crate::dsp::Res;
use crate::out::*;

pub const NIBP_MAX_AGE_S: f64 = 900.0;

#[derive(Default)]
pub struct State {
    auc: f64,
    below_min: f64,
    monitored_min: f64,
    /// the last non-invasive MAP and its age (s) at the end of the last window
    nibp: Option<(f64, f64)>,
}

/// `art`: the arterial wave of the window, if any; `nibp`: (dt, MAP) of the window.
pub fn run(art: Option<(&[f64], f64)>, nibp: &[(f64, f64)], interval: f64, overlap: f64, threshold: f64, st: &mut State) -> Res<Out> {
    let hop = interval - overlap;
    if !(hop > 0.0) {
        return Err("interval must be longer than overlap".into());
    }
    // the last non-invasive MAP of the new part of the window, else the one before, aged
    let new_nibp = nibp.iter().filter(|(dt, v)| *dt >= overlap && (20.0..=200.0).contains(v)).last();
    st.nibp = match new_nibp {
        Some((dt, v)) => Some((*v, interval - dt)),
        None => st.nibp.map(|(v, age)| (v, age + hop)),
    };
    let art_map = art.and_then(|(x, sr)| {
        let (secs, map) = weighted(&clean_beats(x, sr, overlap), |b| b.map);
        (secs >= 0.5 * hop).then_some(map)
    });
    let map = art_map.or(st.nibp.filter(|(_, age)| *age <= NIBP_MAX_AGE_S).map(|(v, _)| v));
    let dt = N::F(interval);
    let Some(map) = map else {
        return Ok(Out::Tracks(vec![vec![], vec![], vec![], vec![]]));
    };
    let minutes = hop / 60.0;
    st.monitored_min += minutes;
    if map < threshold {
        st.auc += (threshold - map) * minutes;
        st.below_min += minutes;
    }
    let one = |v: f64| vec![(dt.clone(), N::F(v))];
    Ok(Out::Tracks(vec![one(map), one(st.auc), one(st.auc / st.monitored_min), one(st.below_min)]))
}

#[cfg(test)]
mod tests {
    use super::super::art_beats::tests::art;
    use super::*;

    fn vals(o: &Out) -> Vec<Option<f64>> {
        let Out::Tracks(t) = o else { panic!() };
        t.iter().map(|tr| tr.first().map(|(_, v)| if let N::F(f) = v { *f } else { f64::NAN })).collect()
    }

    #[test]
    fn minutes_below_add_up() {
        let mut st = State::default();
        // 3 minutes at MAP 80, 2 at 55: AUC 2 x 10 = 20, 2 min below, TWA 20 / 5 = 4
        for m in 0..5 {
            let level = if m < 3 { 80.0 } else { 55.0 };
            let x = art(70.0, 100.0, |_| level, 40.0);
            let v = vals(&run(Some((&x, 100.0)), &[], 70.0, 10.0, 65.0, &mut st).unwrap());
            assert!((v[0].unwrap() - level).abs() < 3.0, "MAP {:?}", v[0]);
        }
        let v = vals(&run(Some((&art(70.0, 100.0, |_| 80.0, 40.0), 100.0)), &[], 70.0, 10.0, 65.0, &mut st).unwrap());
        assert!((v[1].unwrap() - 20.0).abs() < 3.0 && v[3] == Some(2.0), "{v:?}");
        assert!((v[2].unwrap() - 20.0 / 6.0).abs() < 0.6, "{v:?}");
    }

    #[test]
    fn a_disconnected_line_is_not_hypotension() {
        let mut st = State::default();
        // the line reads 0 for a minute: no MAP, nothing added
        let v = vals(&run(Some((&vec![0.0; 7000], 100.0)), &[], 70.0, 10.0, 65.0, &mut st).unwrap());
        assert_eq!(v, [None, None, None, None]);
        assert_eq!(st.monitored_min, 0.0);
    }

    #[test]
    fn non_invasive_map_fills_in_for_15_min() {
        let mut st = State::default();
        let v = vals(&run(None, &[(30.0, 60.0)], 70.0, 10.0, 65.0, &mut st).unwrap());
        assert_eq!(v[0], Some(60.0));
        for _ in 0..13 {
            run(None, &[], 70.0, 10.0, 65.0, &mut st).unwrap();
        }
        // 14 minutes later: still used; one more: too old
        assert_eq!(vals(&run(None, &[], 70.0, 10.0, 65.0, &mut st).unwrap())[0], Some(60.0));
        assert_eq!(vals(&run(None, &[], 70.0, 10.0, 65.0, &mut st).unwrap())[0], None);
        // an implausible reading is not used
        assert_eq!(vals(&run(None, &[(30.0, 5.0)], 70.0, 10.0, 65.0, &mut State::default()).unwrap())[0], None);
    }
}
