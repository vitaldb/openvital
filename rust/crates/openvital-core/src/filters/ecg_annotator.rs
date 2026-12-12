//! P, QRS and T annotation after Chesnokov's wavelet annotator (port of `ecg_annotator.py`).

use crate::dsp::*;
use crate::out::*;

fn minimax(d: &[f64]) -> f64 {
    std(d) * (0.3936 + 0.1829 * (d.len() as f64).ln())
}

/// Hard thresholding in windows of `wsize` samples.
fn denoise(d: &mut [f64], wsize: usize) -> Res<()> {
    if wsize == 0 {
        return Err("range() arg 3 must not be zero".into());
    }
    for w in d.chunks_mut(wsize) {
        let th = minimax(w);
        for v in w.iter_mut() {
            if v.abs() <= th {
                *v = 0.0;
            }
        }
    }
    Ok(())
}

fn cwt(data: &[f64], srate: f64, freq: f64) -> Vec<f64> {
    cwt_gaus1(data, 0.16 * srate / freq)
}

/// The filter bank of `orthfilt([0.25, 0.5, 0.25])`.
fn inter1() -> Wavelet {
    let w = [0.25f64, 0.5, 0.25];
    let norm = w.iter().map(|v| v * v).sum::<f64>().sqrt();
    let lor: Vec<f64> = w.iter().map(|v| v / norm).collect();
    let lod: Vec<f64> = lor.iter().rev().cloned().collect();
    let n = lor.len();
    let hir: Vec<f64> = (0..n).map(|i| if i % 2 == 1 { -lor[n - 1 - i] } else { lor[n - 1 - i] }).collect();
    let hid: Vec<f64> = hir.iter().rev().cloned().collect();
    Wavelet::new(&lod, &hid, &lor, &hir)
}

/// Python list indexing (negative counts from the end).
fn at(d: &[f64], i: i64) -> Res<f64> {
    let n = d.len() as i64;
    let k = if i < 0 { i + n } else { i };
    if k < 0 || k >= n {
        return Err("index out of range".into());
    }
    Ok(d[k as usize])
}

/// `arr.find_nearest(a, value)` with numpy's binary search (a is not always sorted).
fn find_nearest(a: &[i64], value: f64) -> i64 {
    let (mut lo, mut hi) = (0usize, a.len());
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        if (a[mid] as f64) < value {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo > 0 && (lo == a.len() || (value - a[lo - 1] as f64).abs() < (value - a[lo] as f64).abs()) {
        a[lo - 1]
    } else {
        a[lo]
    }
}

#[derive(Default, Clone)]
struct Complex {
    q: i64,
    s: i64,
    r: Option<i64>,
    t: Option<(i64, i64, i64)>,
    p: Option<(i64, i64, i64)>,
}

/// The [(first, last)] wave and its zero crossing, or None when the wave is not accepted.
fn sign_change(c: &[f64], i1: i64, i2: i64) -> Res<bool> {
    let (a, b) = (at(c, i1)?, at(c, i2)?);
    Ok((a < 0.0 && 0.0 < b) || (a > 0.0 && 0.0 > b))
}

fn crossing(c: &[f64], i1: i64, i2: i64) -> Res<Option<i64>> {
    let sign = at(c, i1)? >= 0.0;
    for i in i1..i2 {
        if sign != (at(c, i)? >= 0.0) {
            return Ok(Some(i));
        }
    }
    Ok(None)
}

fn symmetry(first: i64, mid: i64, last: i64) -> Res<f64> {
    let (num, den) = if last - mid < mid - first { (last - mid, mid - first) } else { (mid - first, last - mid) };
    if den == 0 {
        return Err("division by zero".into());
    }
    Ok(num as f64 / den as f64)
}

pub fn run(vals: &[f64], srate: f64, overlap: f64) -> Res<Out> {
    let data = interp_undefined(vals);
    let min_hr = 40.0;
    let mut max_hr = 200.0;
    let (min_qrs, max_qrs, min_umv) = (0.04, 0.2, 0.2);
    let (min_pq, max_pq, min_qt, max_qt) = (0.07, 0.20, 0.21, 0.48);
    let (pfreq, tfreq) = (9.0, 2.5);
    let mut min_sq = (60.0 / max_hr) - max_qrs;
    if min_sq * srate <= 0.0 {
        min_sq = 0.1;
        max_hr = (60.0 / (max_qrs + min_sq) as f64).trunc();
    }

    // denoised ECG: the lowest approximation removed
    let depth = (srate / 0.8).log2().ceil() as i64 - 1;
    if depth < 0 {
        return Err("negative wavelet level".into());
    }
    let db2 = Wavelet::db2();
    let mut ad = wavedec(&data, &db2, depth as usize);
    ad[0].iter_mut().for_each(|v| *v = 0.0);
    let den = waverec(&ad, &db2)?;

    // QRS-augmented ECG: 13 Hz Gaussian wavelet, details thresholded, approximation removed
    let w1 = inter1();
    let sig = cwt(&data, srate, 13.0);
    let depth = (srate / 23.0).log2().ceil() as i64 - 2;
    if depth < 0 {
        return Err("negative wavelet level".into());
    }
    let depth = depth as usize;
    let mut ad = wavedec(&sig, &w1, depth);
    for level in 0..depth {
        let wsize = (2.0 * srate / 2f64.powi(level as i32 + 1)) as usize;
        denoise(&mut ad[depth - level], wsize)?;
    }
    ad[0].iter_mut().for_each(|v| *v = 0.0);
    let qrs = waverec(&ad, &w1)?;

    // runs of non-zero samples after a pause are QRS complexes
    let mut qslist: Vec<i64> = vec![];
    let mut vpclist: Vec<i64> = vec![];
    let maxq = (max_qrs * srate) as i64;
    let (mut prev_zero, mut ipos) = (0i64, 0i64);
    let n_qrs = qrs.len() as i64;
    while ipos < n_qrs - maxq {
        if at(&qrs, ipos)? == 0.0 {
            prev_zero += 1;
        } else {
            if prev_zero as f64 > min_sq * srate {
                let mut iend = ipos + maxq;
                while iend > ipos {
                    if at(&qrs, iend)? != 0.0 {
                        break;
                    }
                    iend -= 1;
                }
                let a = ((iend + 1).max(0) as usize).min(qrs.len());
                let b = ((iend + 1 + (min_sq * srate) as i64).max(0) as usize).min(qrs.len());
                let pause_broken = a < b && qrs[a..b].iter().any(|v| *v != 0.0);
                if ipos as f64 + min_qrs * srate > iend as f64 || pause_broken {
                    vpclist.push(ipos);
                } else {
                    qslist.push(ipos);
                    qslist.push(iend);
                }
                ipos = iend;
            }
            prev_zero = 0;
        }
        ipos += 1;
    }

    let mx = |from: i64, to: i64| max_idx(&den, from, to).map(|v| v as i64);
    let mn = |from: i64, to: i64| min_idx(&den, from, to).map(|v| v as i64);
    let d = |i: i64| at(&den, i);
    let mut comps: Vec<Complex> = vec![];
    for n in 0..qslist.len() / 2 {
        let (start, end) = (qslist[2 * n], qslist[2 * n + 1]);
        let mut qidx = -1;
        let mut ridx = mx(start, end)?;
        if d(ridx)? < min_umv {
            ridx = -1;
        }
        let mut sidx = mn(start, end)?;
        if -d(sidx)? < min_umv {
            sidx = -1;
        }
        if ridx != -1 && sidx != -1 {
            if sidx < ridx {
                if d(ridx)? > -d(sidx)? {
                    qidx = sidx;
                    sidx = mn(ridx, end + 1)?;
                    if sidx == ridx || sidx == end || (d(end)? - d(sidx)?).abs() < 0.05 {
                        sidx = -1;
                    }
                }
            } else {
                qidx = mn(start, ridx + 1)?;
                if qidx == ridx || qidx == start || (d(start)? - d(qidx)?).abs() < 0.05 {
                    qidx = -1;
                }
            }
        } else if sidx != -1 {
            ridx = mx(start, sidx + 1)?;
            if ridx == sidx || ridx == start || (d(start)? - d(ridx)?).abs() < 0.05 {
                ridx = -1;
            }
        } else if ridx != -1 {
            qidx = mn(start, ridx + 1)?;
            if qidx == ridx || qidx == start || (d(start)? - d(qidx)?).abs() < 0.05 {
                qidx = -1;
            }
            sidx = mn(ridx, end + 1)?;
            if sidx == ridx || sidx == end || (d(end)? - d(sidx)?).abs() < 0.05 {
                sidx = -1;
            }
        } else {
            vpclist.push(start);
            continue;
        }
        comps.push(Complex {
            q: if qidx != -1 { qidx } else { start },
            s: if sidx != -1 { sidx } else { end },
            r: (ridx != -1).then_some(ridx),
            ..Default::default()
        });
    }

    // T and P wave between consecutive complexes
    for n in 0..comps.len().saturating_sub(1) {
        let (pree, nows, nowe) = (comps[n].q, comps[n].s, comps[n + 1].q);
        let rr = (nowe - pree) as f64 / srate;
        if rr == 0.0 {
            return Err("float division by zero".into());
        }
        if 60.0 / rr < min_hr || 60.0 / rr > max_hr - 20.0 {
            continue;
        }
        let block = |from: i64, size: i64| -> Res<Vec<f64>> { (0..size.max(0)).map(|i| at(&data, from + i)).collect() };

        let size = (((nowe - nows) as f64).min(srate * max_qt - (nows - pree) as f64)) as i64;
        let c = cwt(&block(nows, size)?, srate, tfreq);
        let mut t1 = min_idx(&c, 0, c.len() as i64)? as i64 + nows;
        let mut t2 = max_idx(&c, 0, c.len() as i64)? as i64 + nows;
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
        }
        let mut ist = sign_change(&c, t1 - nows, t2 - nows)?;
        if ist {
            ist = (t2 - t1) as f64 >= 0.09 * srate && min_qt * srate <= (t2 - pree) as f64 && (t2 - pree) as f64 <= max_qt * srate;
        }
        let mut tidx = 0;
        if ist {
            tidx = crossing(&c, t1 - nows, t2 - nows)?.map_or(0, |i| i + nows);
            if symmetry(t1, tidx, t2)? < 0.4 {
                ist = false;
            }
        }
        if ist {
            let tmin = min_idx(&data, t1, t2)? as i64;
            let tmax = max_idx(&data, t1, t2)? as i64;
            tidx = find_nearest(&[tidx, tmin, tmax], (t2 + t1) as f64 / 2.0);
            comps[n].t = Some((t1, tidx, t2));
        }

        // P wave
        let mut size = (((nowe - nows) as f64).min(srate * max_pq)) as i64;
        if ist {
            let lim = nowe - size - (0.04 * srate) as i64;
            if t2 > lim {
                size -= t2 - lim;
            }
        }
        let nskip = (nowe - nows) - size;
        if size as f64 <= 0.03 * srate {
            continue;
        }
        let base = nows + nskip;
        let c = cwt(&block(base, size)?, srate, pfreq);
        let mut p1 = min_idx(&c, 0, c.len() as i64)? as i64 + base;
        let mut p2 = max_idx(&c, 0, c.len() as i64)? as i64 + base;
        if p1 > p2 {
            std::mem::swap(&mut p1, &mut p2);
        }
        let mut isp = sign_change(&c, p1 - base, p2 - base)?;
        if isp {
            let w = (p2 - p1) as f64;
            isp = 0.03 * srate <= w && w <= 0.15 * srate && min_pq * srate <= (nowe - p1) as f64 && (nowe - p1) as f64 <= max_pq * srate;
        }
        if !isp {
            continue;
        }
        let pidx = crossing(&c, p1 - base, p2 - base)?.map_or(0, |i| i + base);
        if symmetry(p1, pidx, p2)? >= 0.4 {
            comps[n].p = Some((p1, pidx, p2));
        }
    }

    let mut ann: Trk = vec![];
    let mut push = |i: i64, label: &str| ann.push((N::F(i as f64 / srate), N::S(label.to_string())));
    for c in &comps {
        let big = |i: i64| -> Res<bool> { Ok(d(i)?.abs() > 0.5) };
        push(c.q, if big(c.q)? { "Q" } else { "q" });
        push(c.s, if big(c.s)? { "S" } else { "s" });
        if let Some(r) = c.r {
            push(r, if big(r)? { "R" } else { "r" });
        }
        if let Some((a, b, e)) = c.t {
            push(a, "(T");
            push(b, "T");
            push(e, "T)");
        }
        if let Some((a, b, e)) = c.p {
            push(a, "(P");
            push(b, "P");
            push(e, "P)");
        }
    }
    for v in vpclist {
        push(v, "A");
    }
    // The first `overlap` seconds are the end of the window before, which annotated them:
    // given again here the annotations were in the track twice (7 % at 30 s / 3 s).
    ann.retain(|(dt, _)| !matches!(dt, N::F(t) if *t < overlap));
    Ok(Out::Tracks(vec![ann]))
}
