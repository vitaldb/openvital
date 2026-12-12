//! Intratidal compliance by the gliding-SLICE method (port of `resp_compliance.py`).

use crate::dsp::*;
use crate::out::*;

/// `vol` (mL), `flow` (L/min) and `awp` (cmH2O) sampled at the same rate.
pub fn run(vol: &[f64], flow: &[f64], awp: &[f64]) -> Res<Out> {
    let v = interp_undefined(vol);
    let f: Vec<f64> = interp_undefined(flow).iter().map(|x| x / 60.0).collect(); // L/min -> L/s
    let p = interp_undefined(awp);
    if v.is_empty() {
        return Err("max() arg is an empty sequence".into());
    }
    if f.len() != v.len() || p.len() != v.len() {
        return Err("boolean index did not match indexed array".into());
    }
    let vmax = v.iter().fold(v[0], |m, x| if *x > m { *x } else { m });
    let vmin = v.iter().fold(v[0], |m, x| if *x < m { *x } else { m });
    let v95 = vmax - (vmax - vmin) * 0.1;
    let v5 = vmin + (vmax - vmin) * 0.1;
    let nstep = 31;
    let vstep = (v95 - v5) / nstep as f64;
    let mut trks: Vec<Trk> = vec![vec![], vec![], vec![], vec![]];
    for i in 0..nstep {
        let vfrom = v5 + vstep * i as f64;
        let idx: Vec<usize> = (0..v.len()).filter(|&k| vfrom < v[k] && v[k] <= vfrom + vstep).collect();
        if idx.len() < 3 {
            continue;
        }
        let pick = |a: &[f64]| idx.iter().map(|&k| a[k]).collect::<Vec<f64>>();
        let x = lstsq(&[pick(&v), pick(&f), vec![1.0; idx.len()]], &pick(&p));
        if x[0] == 0.0 {
            continue;
        }
        let dt = i as f64 * 0.02;
        for (k, val) in [vfrom, 1.0 / x[0], x[1], x[2]].into_iter().enumerate() {
            trks[k].push((N::F(dt), N::F(val)));
        }
    }
    Ok(Out::Tracks(trks))
}
