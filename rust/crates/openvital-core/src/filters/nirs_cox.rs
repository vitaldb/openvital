//! Cerebral oximetry index: correlation of blood pressure and cerebral oximetry
//! (port of `nirs_cox.py`).

use crate::dsp::*;
use crate::out::*;

/// `mbp`, `sco`: (dt, val) samples; `dt_last`: the interval in whole seconds.
pub fn run(mbp: &[(f64, f64)], sco: &[(f64, f64)], dt_last: i64, interval: &N) -> Res<Out> {
    let (mut mbp_avg, mut sco_avg): (Vec<f64>, Vec<f64>) = (vec![], vec![]);
    let (mut mbp_trk, mut sco_trk): (Trk, Trk) = (vec![], vec![]);
    let mut from = 0;
    while from < dt_last {
        let to = (from + 10).min(dt_last);
        let inside = |dt: f64| (from as f64) <= dt && dt < to as f64;
        let scos: Vec<f64> = sco.iter().filter(|e| 20.0 < e.1 && inside(e.0)).map(|e| e.1).collect();
        let mbps: Vec<f64> = mbp.iter().filter(|e| 20.0 < e.1 && e.1 < 200.0 && inside(e.0)).map(|e| e.1).collect();
        from += 10;
        if mbps.is_empty() || scos.is_empty() {
            continue;
        }
        sco_avg.push(mean(&scos));
        mbp_avg.push(mean(&mbps));
        mbp_trk.push((N::I(to), N::F(mean(&mbps))));
        sco_trk.push((N::I(to), N::F(mean(&scos))));
    }
    if mbp_avg.is_empty() {
        return Ok(Out::Null);
    }
    let ptp = |a: &[f64]| a.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - a.iter().cloned().fold(f64::INFINITY, f64::min);
    if mbp_avg.len() < 3 || ptp(&mbp_avg) == 0.0 || ptp(&sco_avg) == 0.0 {
        // a correlation needs several points and a pressure that varies
        return Ok(Out::Tracks(vec![Out::one(interval, mean(&mbp_avg)), vec![], vec![], mbp_trk, sco_trk]));
    }
    let r = corrcoef(&mbp_avg, &sco_avg);
    let cox = lstsq(&[mbp_avg.clone(), vec![1.0; mbp_avg.len()]], &sco_avg)[0];
    Ok(Out::Tracks(vec![Out::one(interval, mean(&mbp_avg)), Out::one(interval, cox), Out::one(interval, r), mbp_trk, sco_trk]))
}
