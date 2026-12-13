//! Easy DAO2 index (EDI): pulse pressure x heart rate x hemoglobin x SpO2 / body surface area,
//! a stand-in for the arterial oxygen delivery index (Eun, Lee and Lee, Korean J Anesthesiol
//! 2026;79:525, doi:10.4097/kja.251034). Low EDI (below the 5th percentile: 13.4 x 10^5 in
//! surgical patients, 12.0 x 10^5 in the ICU) was associated with 7-day mortality.
//!
//! Each call takes the last 5 minutes (the study used 5-min medians) and gives one value for
//! its end, so a value every minute:
//! - pulse pressure: the median of the clean beats of the arterial wave (`art_beats`) when they
//!   cover half the window, else the last non-invasive reading (pulse pressure >= 10 mmHg) if
//!   at most 15 min old;
//! - heart rate: the median of the HR track (30-250 /min), else that of the clean beats;
//! - SpO2: the median of the SpO2 track (50-100 %);
//! - hemoglobin: the last value of an Hb track (3-25 g/dL), else the `hb` option (g/dL);
//! - body surface area: Mosteller, from the `height` (cm) and `weight` (kg) options.
//! Without SpO2, hemoglobin or body size there is no value. T_LOW adds the minutes whose EDI
//! is below the `threshold` option.

use super::abp_auc65::NIBP_MAX_AGE_S;
use super::art_beats::clean_beats;
use crate::dsp::{median, Res};
use crate::out::*;

#[derive(Default)]
pub struct State {
    /// the last non-invasive pulse pressure and its age (s) at the end of the last window
    nibp_pp: Option<(f64, f64)>,
    hb: Option<f64>,
    low_min: f64,
}

pub struct Inputs<'a> {
    pub art: Option<(&'a [f64], f64)>,
    pub nibp_sbp: &'a [(f64, f64)],
    pub nibp_dbp: &'a [(f64, f64)],
    pub hr: &'a [(f64, f64)],
    pub spo2: &'a [(f64, f64)],
    pub hb: &'a [(f64, f64)],
}

pub struct Options {
    pub hb: Option<f64>,
    pub height: Option<f64>,
    pub weight: Option<f64>,
    pub threshold: f64,
}

pub const THRESHOLD: f64 = 13.4e5;

fn med_in(v: &[(f64, f64)], lo: f64, hi: f64) -> Option<f64> {
    let x: Vec<f64> = v.iter().map(|e| e.1).filter(|v| (lo..=hi).contains(v)).collect();
    (!x.is_empty()).then(|| median(&x))
}

pub fn run(inp: &Inputs, opt: &Options, interval: f64, overlap: f64, st: &mut State) -> Res<Out> {
    let hop = interval - overlap;
    if !(hop > 0.0) {
        return Err("interval must be longer than overlap".into());
    }
    // non-invasive pressure: the last pair of the new part of the window, else the one before, aged
    let last_new = |v: &[(f64, f64)]| v.iter().filter(|e| e.0 >= overlap).last().copied();
    st.nibp_pp = match (last_new(inp.nibp_sbp), last_new(inp.nibp_dbp)) {
        (Some((dt, s)), Some((_, d))) if s - d >= 10.0 && (10.0..=300.0).contains(&s) && (10.0..=200.0).contains(&d) => Some((s - d, interval - dt)),
        _ => st.nibp_pp.map(|(pp, age)| (pp, age + hop)),
    };
    if let Some(h) = inp.hb.iter().map(|e| e.1).filter(|v| (3.0..=25.0).contains(v)).last() {
        st.hb = Some(h);
    }

    let beats = inp.art.map(|(x, sr)| clean_beats(x, sr, 0.0)).unwrap_or_default();
    let covered: f64 = beats.iter().map(|b| b.dur).sum();
    let art_ok = covered >= 0.5 * interval;
    let pp = if art_ok {
        Some(median(&beats.iter().map(|b| b.pp()).collect::<Vec<_>>()))
    } else {
        st.nibp_pp.filter(|(_, age)| *age <= NIBP_MAX_AGE_S).map(|(pp, _)| pp)
    };
    let hr = med_in(inp.hr, 30.0, 250.0).or_else(|| art_ok.then(|| median(&beats.iter().map(|b| b.hr()).collect::<Vec<_>>())));
    let spo2 = med_in(inp.spo2, 50.0, 100.0);
    let hb = st.hb.or(opt.hb.filter(|h| (3.0..=25.0).contains(h)));
    let bsa = match (opt.height, opt.weight) {
        (Some(h), Some(w)) if h > 30.0 && w > 1.0 => Some((h * w / 3600.0).sqrt()),
        _ => None,
    };
    let (Some(pp), Some(hr), Some(spo2), Some(hb), Some(bsa)) = (pp, hr, spo2, hb, bsa) else {
        return Ok(Out::Tracks(vec![vec![], vec![]]));
    };
    let edi = pp * hr * hb * spo2 / bsa;
    if edi < opt.threshold {
        st.low_min += hop / 60.0;
    }
    let dt = N::F(interval);
    Ok(Out::Tracks(vec![vec![(dt.clone(), N::F(edi))], vec![(dt, N::F(st.low_min))]]))
}

#[cfg(test)]
mod tests {
    use super::super::art_beats::tests::art;
    use super::*;

    fn get(o: &Out) -> (Option<f64>, Option<f64>) {
        let Out::Tracks(t) = o else { panic!() };
        let f = |k: usize| t[k].first().map(|(_, v)| if let N::F(f) = v { *f } else { f64::NAN });
        (f(0), f(1))
    }

    const OPT: Options = Options { hb: Some(12.0), height: Some(170.0), weight: Some(65.0), threshold: THRESHOLD };

    #[test]
    fn edi_from_the_wave() {
        let x = art(300.0, 100.0, |_| 80.0, 40.0);
        let spo2: Vec<(f64, f64)> = (0..300).map(|t| (t as f64, 98.0)).collect();
        let inp = Inputs { art: Some((&x, 100.0)), nibp_sbp: &[], nibp_dbp: &[], hr: &[], spo2: &spo2, hb: &[] };
        let (edi, low) = get(&run(&inp, &OPT, 300.0, 240.0, &mut State::default()).unwrap());
        // 40 x 75 x 12 x 98 / 1.756 = 2.01e6
        let want = 40.0 * 75.0 * 12.0 * 98.0 / (170.0f64 * 65.0 / 3600.0).sqrt();
        assert!((edi.unwrap() / want - 1.0).abs() < 0.08, "EDI {edi:?}, want {want}");
        assert_eq!(low, Some(0.0));
    }

    #[test]
    fn low_pulse_pressure_counts_and_nothing_without_hb() {
        let mut st = State::default();
        let spo2 = [(10.0, 95.0)];
        // non-invasive 90/70 (pulse pressure 20), HR 60, Hb 9 from a track: 20 x 60 x 9 x 95 / 1.756 = 5.8e5
        let inp = Inputs { art: None, nibp_sbp: &[(250.0, 90.0)], nibp_dbp: &[(250.0, 70.0)], hr: &[(5.0, 60.0)], spo2: &spo2, hb: &[(1.0, 9.0)] };
        let (edi, low) = get(&run(&inp, &OPT, 300.0, 240.0, &mut st).unwrap());
        assert!(edi.unwrap() < THRESHOLD && low == Some(1.0), "{edi:?} {low:?}");
        let no_hb = Options { hb: None, ..OPT };
        let inp = Inputs { hb: &[], ..inp };
        assert_eq!(get(&run(&inp, &no_hb, 300.0, 240.0, &mut State::default()).unwrap()), (None, None));
    }
}
