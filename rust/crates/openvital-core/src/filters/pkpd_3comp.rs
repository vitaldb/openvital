//! Three-compartment PK/PD model with an effect site (port of `pkpd_3comp.py`).

use crate::dsp::Res;
use crate::out::*;

/// Drug amounts and the last pump volume: Python module globals, one per bed here.
#[derive(Default, Clone, Debug)]
pub struct State {
    pub a1: f64,
    pub a2: f64,
    pub a3: f64,
    pub a4: f64,
    pub vol: f64,
}

pub struct Options {
    pub model: String,
    pub age: f64,
    pub sex: String,
    pub ht: f64,
    pub wt: f64,
}

fn james(sex: &str, wt: f64, ht: f64) -> Res<f64> {
    match sex {
        "M" => Ok(1.1 * wt - 128.0 * (wt / ht).powi(2)),
        "F" => Ok(1.07 * wt - 148.0 * (wt / ht).powi(2)),
        _ => Err("unsupported operand: lean body mass needs sex 'M' or 'F'".into()),
    }
}

/// (v1, k10, k12, k13, k21, k31, ke0), rate constants per minute.
fn get_model(o: &Options) -> Res<[f64; 7]> {
    let (age, wt, ht) = (o.age, o.wt, o.ht);
    Ok(match o.model.as_str() {
        "Marsh" => [0.228 * wt, 0.119, 0.114, 0.0419, 0.055, 0.0033, 0.26],
        "Modified Marsh" => [0.228 * wt, 0.119, 0.114, 0.0419, 0.055, 0.0033, 1.2195],
        "Schnider" => {
            let lbm = james(&o.sex, wt, ht)?;
            let v1 = 4.27;
            let v2 = 18.9 - 0.391 * (age - 53.0);
            let v3 = 238.0;
            let cl1 = 1.89 + 0.0456 * (wt - 77.0) - 0.0681 * (lbm - 59.0) + 0.0264 * (ht - 177.0);
            let cl2 = 1.29 - 0.024 * (age - 53.0);
            let cl3 = 0.836;
            [v1, cl1 / v1, cl2 / v1, cl3 / v1, cl2 / v2, cl3 / v3, 0.456]
        }
        "Paedfusor" => {
            let (v1, k10) = if 1.0 <= age && age < 13.0 {
                (0.4584 * wt, 0.1527 * wt.powf(-0.3))
            } else if age <= 13.0 {
                (0.4 * wt, 0.0678)
            } else if age <= 14.0 {
                (0.342 * wt, 0.0792)
            } else if age <= 15.0 {
                (0.284 * wt, 0.0954)
            } else if age <= 16.0 {
                (0.22857 * wt, 0.119)
            } else {
                return Err("unsupported operand: Paedfusor has no volume for age > 16".into());
            };
            [v1, k10, 0.114, 0.0419, 0.055, 0.0033, 0.91]
        }
        "Kataria" => {
            let v1 = 0.41 * wt;
            let v2 = 0.78 * wt + 3.1 * age - 15.5;
            let v3 = 6.9 * wt;
            let (cl1, cl2, cl3) = (0.035 * wt, 0.077 * wt, 0.026 * wt);
            [v1, cl1 / v1, cl2 / v1, cl3 / v1, cl2 / v2, cl3 / v3, 0.41]
        }
        "Kim" => {
            let v1 = 1.69;
            let v2 = 27.2 + 0.93 * (wt - 25.0);
            let cl1 = 0.89 * (wt / 23.6).powf(0.97);
            let cl2 = 1.3;
            [v1, cl1 / v1, cl2 / v1, 0.0, cl2 / v2, 0.0, 0.0]
        }
        "Minto" => {
            let lbm = james(&o.sex, wt, ht)?;
            let v1 = 5.1 - 0.0201 * (age - 40.0) + 0.072 * (lbm - 55.0);
            let v2 = 9.82 - 0.0811 * (age - 40.0) + 0.108 * (lbm - 55.0);
            let v3 = 5.42;
            let cl1 = 2.6 - 0.0162 * (age - 40.0) + 0.0191 * (lbm - 55.0);
            let cl2 = 2.05 - 0.0301 * (age - 40.0);
            let cl3 = 0.076 - 0.00113 * (age - 40.0);
            [v1, cl1 / v1, cl2 / v1, cl3 / v1, cl2 / v2, cl3 / v3, 0.595 - 0.007 * (age - 40.0)]
        }
        _ => [0.0; 7],
    })
}

/// `vol`, `conc`: (dt, val) samples of the pump volume and drug concentration.
pub fn run(vol: &[(f64, f64)], conc: &[(f64, f64)], interval: usize, opt: &Options, st: &mut State) -> Res<Out> {
    let conc = conc.iter().map(|c| c.1).find(|v| *v > 0.0).unwrap_or(0.0);
    if conc == 0.0 {
        return Ok(Out::Null);
    }
    let [v1, k10, k12, k13, k21, k31, k41] = get_model(opt)?;
    let (k10, k12, k13, k21, k31, k41) = (k10 / 60.0, k12 / 60.0, k13 / 60.0, k21 / 60.0, k31 / 60.0, k41 / 60.0);
    let v4 = v1 / 1000.0;
    if v1 == 0.0 {
        return Err("float division by zero".into());
    }
    let k14 = k41 * v4 / v1;

    // pump volume at every second, gaps carried forward
    let mut vols = vec![0.0; interval + 1];
    vols[0] = st.vol;
    for t in 0..interval {
        for &(dt, v) in vol {
            if (t as f64) < dt && dt <= (t + 1) as f64 {
                vols[t + 1] = v;
            }
        }
    }
    for t in 1..=interval {
        if vols[t] == 0.0 {
            vols[t] = vols[t - 1];
        }
    }
    st.vol = vols[interval];

    let (mut cp, mut ce): (Trk, Trk) = (vec![], vec![]);
    for t in 0..interval {
        // the infused volume only goes up: a drop is a reset of the pump counter (new syringe)
        let dvol = vols[t + 1] - vols[t];
        let dose = (if dvol < 0.0 { vols[t + 1] } else { dvol }) * conc;
        let a1 = st.a1 - st.a1 * (k10 + k12 + k13) + st.a2 * k21 + st.a3 * k31 + dose;
        let a2 = st.a2 + st.a1 * k12 - st.a2 * k21;
        let a3 = st.a3 + st.a1 * k13 - st.a3 * k31;
        let a4 = st.a4 + st.a1 * k14 - st.a4 * k41;
        (st.a1, st.a2, st.a3, st.a4) = (a1, a2, a3, a4);
        cp.push((N::I(t as i64 + 1), N::F(st.a1 / v1)));
        ce.push((N::I(t as i64 + 1), N::F(st.a4 / v4)));
    }
    Ok(Out::Tracks(vec![cp, ce]))
}
