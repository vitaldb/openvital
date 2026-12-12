//! Stroke volume from the arterial wave (port of `sv_dlapco.py`):
//! `Inception1DNet_NL_compact_dilated(nlayer=15, nfilter=32)` in evaluation mode.

use crate::dsp::*;
use crate::nn::*;
use crate::out::*;
use std::sync::OnceLock;

fn weights() -> &'static Weights {
    static W: OnceLock<Weights> = OnceLock::new();
    W.get_or_init(|| Weights::parse(include_bytes!("../../weights/sv_dlapco.ovw")))
}

/// conv -> batch norm -> relu
fn cbr(w: &Weights, conv: &str, bn: &str, x: &T, pad: usize, dilation: usize) -> Res<T> {
    Ok(w.bn(bn, w.conv(conv, x, pad, dilation)?)?.relu())
}

fn inception_dilated(w: &Weights, p: &str, x: &T) -> Res<T> {
    let y0 = cbr(w, &format!("{p}.path0.0"), &format!("{p}.path0.1"), x, 0, 1)?;
    let y1 = cbr(w, &format!("{p}.path1.0"), &format!("{p}.path1.1"), x, 0, 1)?;
    let y1 = cbr(w, &format!("{p}.path1.3"), &format!("{p}.path1.4"), &y1, 5, 5)?;
    let y2 = cbr(w, &format!("{p}.path2.0"), &format!("{p}.path2.1"), x, 0, 1)?;
    let y2 = cbr(w, &format!("{p}.path2.3"), &format!("{p}.path2.4"), &y2, 14, 7)?;
    let y3 = cbr(w, &format!("{p}.path3.1"), &format!("{p}.path3.2"), &x.maxpool(3, 1, 1, false), 0, 1)?;
    Ok(T::cat(&[y0, y1, y2, y3]))
}

/// Non-local block: attention between all positions, softmax over the first position index.
fn spatial_nl(w: &Weights, p: &str, x: &T) -> Res<T> {
    let t = w.conv(&format!("{p}.t"), x, 0, 1)?;
    let pp = w.conv(&format!("{p}.p"), x, 0, 1)?;
    let g = w.conv(&format!("{p}.g"), x, 0, 1)?;
    let (c, l) = (t.c, t.l);
    // att[i][j] = sum_c t[c][i] * p[c][j]
    let mut att = vec![0f32; l * l];
    for ch in 0..c {
        let (tr, pr) = (t.row(ch), pp.row(ch));
        for i in 0..l {
            let ti = tr[i];
            for j in 0..l {
                att[i * l + j] += ti * pr[j];
            }
        }
    }
    for j in 0..l {
        let m = (0..l).map(|i| att[i * l + j]).fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0f32;
        for i in 0..l {
            let e = (att[i * l + j] - m).exp();
            att[i * l + j] = e;
            s += e;
        }
        for i in 0..l {
            att[i * l + j] /= s;
        }
    }
    // y[c][i] = sum_j att[i][j] * g[c][j]
    let mut y = T::new(c, l);
    for ch in 0..c {
        let gr = g.row(ch);
        for i in 0..l {
            y.d[ch * l + i] = att[i * l..(i + 1) * l].iter().zip(gr).map(|(a, b)| a * b).sum();
        }
    }
    Ok(w.bn(&format!("{p}.bn"), w.conv(&format!("{p}.z"), &y, 0, 1)?)?.add(x))
}

/// Stroke volume (mL) from age, sex, weight, height and the wave in mmHg / 100 at 100 Hz.
pub fn predict(aswh: &[f32; 4], signal: &[f32]) -> Res<f32> {
    let w = weights();
    let a = relu_vec(w.linear("fnn.0", aswh)?);

    let mut x = w.bn("stem.1", w.conv("stem.0", &T::from_signal(signal), 1, 1)?)?;
    x = w.bn("stem.3", w.conv("stem.2", &x, 1, 1)?)?;
    let nlayer = 15;
    let mut j = 0;
    for i in 0..nlayer {
        if i + 3 > nlayer {
            x = spatial_nl(w, &format!("Inception.{j}"), &x)?;
            j += 1;
        }
        x = inception_dilated(w, &format!("Inception.{j}"), &x)?;
        j += 1;
        if i % 2 == 0 {
            x = x.avgpool2();
            j += 1;
        }
    }
    let mut feat = a;
    feat.extend(x.gap());
    let h = w.bn_vec("regressor.2", &relu_vec(w.linear("regressor.0", &feat)?))?;
    Ok(w.linear("regressor.4", &h)?[0])
}

pub struct Demog {
    pub age: f64,
    pub sex: f64,
    pub wt: f64,
    pub ht: f64,
}

impl Default for Demog {
    fn default() -> Self {
        Demog { age: 60.0, sex: 1.0, wt: 65.8, ht: 164.9 }
    }
}

pub fn run(vals: &[f64], srate: f64, interval: &N, demog: &Demog) -> Res<Out> {
    let sig = resample_hz(&interp_undefined(vals), srate, 100.0);
    if sig.len() < 2000 {
        return Ok(Out::Null);
    }
    let (lo, hi) = (sig.iter().cloned().fold(f64::INFINITY, f64::min), sig.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
    if hi - lo == 0.0 {
        return Ok(Out::Null); // a flat line has no beats
    }
    if sig.iter().any(|v| !v.is_finite()) {
        return Ok(Out::Tracks(vec![vec![], vec![]])); // nothing to interpolate from: no value
    }
    let hr = estimate_heart_freq(&sig, 100.0) * 60.0;
    let x: Vec<f32> = sig.iter().map(|v| (v / 100.0) as f32).collect();
    let aswh = [demog.age as f32, demog.sex as f32, demog.wt as f32, demog.ht as f32];
    let sv = predict(&aswh, &x)? as f64;
    Ok(Out::Tracks(vec![Out::one(interval, sv), Out::one(interval, sv * hr / 1000.0)]))
}
