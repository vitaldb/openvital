//! Signal helpers, ported one-to-one from `openvital/__init__.py` and `opendsp/iir.py`.
//! The order of floating-point operations follows the Python code so that results agree
//! to rounding error; where Python raises, these return `Err`.

use rustfft::{num_complex::Complex64, FftPlanner};
use std::f64::consts::PI;

pub type Res<T> = Result<T, String>;

// ---------------------------------------------------------------- basics

/// Linear interpolation over NaN samples; ends take the nearest valid value (np.interp).
pub fn interp_undefined(a: &[f64]) -> Vec<f64> {
    let valid: Vec<usize> = (0..a.len()).filter(|&i| !a[i].is_nan()).collect();
    if valid.is_empty() {
        return a.to_vec();
    }
    let mut out = a.to_vec();
    let (first, last) = (valid[0], valid[valid.len() - 1]);
    for v in out.iter_mut().take(first) {
        *v = a[first];
    }
    for v in out.iter_mut().skip(last + 1) {
        *v = a[last];
    }
    for w in valid.windows(2) {
        let (i0, i1) = (w[0], w[1]);
        if i1 > i0 + 1 {
            let slope = (a[i1] - a[i0]) / (i1 - i0) as f64;
            for i in i0 + 1..i1 {
                out[i] = slope * (i - i0) as f64 + a[i0];
            }
        }
    }
    out
}

/// `resample(data, dest_len)` with avg=False: linear upsampling, nearest downsampling.
pub fn resample(data: &[f64], dest_len: usize) -> Vec<f64> {
    let src_len = data.len();
    if dest_len == 0 {
        return vec![];
    }
    if src_len == 0 {
        return vec![0.0; dest_len];
    }
    if dest_len == 1 {
        return vec![data[0]];
    }
    if src_len == 1 {
        return vec![data[0]; dest_len];
    }
    if src_len == dest_len {
        return data.to_vec();
    }
    if src_len < dest_len {
        return (0..dest_len)
            .map(|x| {
                let srcx = x as f64 / (dest_len - 1) as f64 * (src_len - 1) as f64;
                let (x1, x2) = (srcx.floor(), srcx.ceil());
                let factor = srcx - x1;
                data[x1 as usize] * (1.0 - factor) + data[x2 as usize] * factor
            })
            .collect();
    }
    (0..dest_len)
        .map(|x| data[(x as f64 * src_len as f64 / dest_len as f64) as usize])
        .collect()
}

pub fn resample_hz(data: &[f64], srate_from: f64, srate_to: f64) -> Vec<f64> {
    let dest_len = (data.len() as f64 / srate_from * srate_to).ceil() as usize;
    resample(data, dest_len)
}

/// np.percentile with linear interpolation.
pub fn percentile(data: &[f64], q: f64) -> f64 {
    if data.is_empty() {
        return f64::NAN;
    }
    let mut s = data.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pos = q / 100.0 * (s.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(s.len() - 1);
    let g = pos - lo as f64;
    // numpy: lerp(a, b, t) = a + (b - a) * t, computed from the far end when t >= 0.5
    let d = s[hi] - s[lo];
    if g >= 0.5 {
        s[hi] - d * (1.0 - g)
    } else {
        s[lo] + d * g
    }
}

pub fn median(data: &[f64]) -> f64 {
    if data.is_empty() {
        return f64::NAN;
    }
    let mut s = data.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

/// np.sum of a contiguous 1-D array: numpy's pairwise summation, same association order.
pub fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut r = 0.0;
        for v in a {
            r += v;
        }
        r
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i + 8 <= n {
            for k in 0..8 {
                r[k] += a[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_sum(&a[..n2]) + np_sum(&a[n2..])
    }
}

pub fn mean(data: &[f64]) -> f64 {
    np_sum(data) / data.len() as f64
}

/// Population standard deviation (np.std).
pub fn std(data: &[f64]) -> f64 {
    let m = mean(data);
    let sq: Vec<f64> = data.iter().map(|v| (v - m) * (v - m)).collect();
    (np_sum(&sq) / data.len() as f64).sqrt()
}

/// np.corrcoef(a, b)[0, 1] (covariances over n - 1, result clipped to [-1, 1]).
pub fn corrcoef(a: &[f64], b: &[f64]) -> f64 {
    let (ma, mb) = (mean(a), mean(b));
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma) * (x - ma);
        sbb += (y - mb) * (y - mb);
    }
    let f = a.len() as f64 - 1.0;
    let r = sab / f / (saa / f).sqrt() / (sbb / f).sqrt();
    if r.is_nan() { r } else { r.clamp(-1.0, 1.0) }
}

/// First index of the maximum in data[from..to] (bounds clipped), as an absolute index.
pub fn max_idx(data: &[f64], from: i64, to: i64) -> Res<usize> {
    let f = from.max(0) as usize;
    let t = (to.max(0) as usize).min(data.len());
    if f >= t {
        return Err("max_idx: empty range".into());
    }
    let mut best = f;
    for i in f + 1..t {
        if data[i] > data[best] {
            best = i;
        }
    }
    Ok(best)
}

pub fn min_idx(data: &[f64], from: i64, to: i64) -> Res<usize> {
    let f = from.max(0) as usize;
    let t = (to.max(0) as usize).min(data.len());
    if f >= t {
        return Err("min_idx: empty range".into());
    }
    let mut best = f;
    for i in f + 1..t {
        if data[i] < data[best] {
            best = i;
        }
    }
    Ok(best)
}

/// Indices where a[i] >= both neighbours (ends compare with their single neighbour).
pub fn argrelmax(a: &[f64]) -> Vec<usize> {
    let n = a.len();
    if n < 2 {
        return vec![];
    }
    (0..n)
        .filter(|&i| (i == 0 || a[i] >= a[i - 1]) && (i == n - 1 || a[i] >= a[i + 1]))
        .collect()
}

/// `_detect_maxima(data, tr)`: local maxima, optionally only those above the tr-th percentile.
pub fn detect_maxima(data: &[f64], tr: Option<f64>) -> Vec<usize> {
    match tr {
        None => argrelmax(data),
        Some(q) => {
            let t = percentile(data, q);
            argrelmax(data).into_iter().filter(|&i| data[i] > t).collect()
        }
    }
}

/// np.searchsorted(a, v) (side='left') on a sorted index list.
fn searchsorted(a: &[usize], v: f64) -> usize {
    a.partition_point(|&x| (x as f64) < v)
}

pub fn find_nearest(a: &[usize], value: usize) -> Res<usize> {
    let idx = searchsorted(a, value as f64);
    let v = value as f64;
    if idx > 0 && (idx == a.len() || (v - a[idx - 1] as f64).abs() < (v - a[idx] as f64).abs()) {
        Ok(a[idx - 1])
    } else if idx < a.len() {
        Ok(a[idx])
    } else {
        Err("find_nearest: empty array".into())
    }
}

// ---------------------------------------------------------------- IIR (opendsp.iir)

/// np.poly: coefficients of the monic polynomial with the given roots.
fn poly(roots: &[Complex64]) -> Vec<Complex64> {
    let mut a = vec![Complex64::new(1.0, 0.0)];
    for r in roots {
        let mut next = vec![Complex64::new(0.0, 0.0); a.len() + 1];
        for (i, c) in a.iter().enumerate() {
            next[i] += c;
            next[i + 1] -= c * r;
        }
        a = next;
    }
    a
}

/// Butterworth band-pass, `butter(order, [lo, hi], btype='band')`, Wn relative to Nyquist.
pub fn butter_band(order: usize, lo: f64, hi: f64) -> Res<(Vec<f64>, Vec<f64>)> {
    if !(0.0 < lo && lo < hi && hi < 1.0) {
        return Err(format!("Wn must satisfy 0 < low < high < 1; got [{lo}, {hi}]"));
    }
    let wo_lo = 2.0 * (PI * lo / 2.0).tan();
    let wo_hi = 2.0 * (PI * hi / 2.0).tan();
    let wo = (wo_lo * wo_hi).sqrt();
    let bw = wo_hi - wo_lo;
    let n = order;
    let proto: Vec<Complex64> = (1..=n)
        .map(|k| Complex64::new(0.0, PI * (2 * k - 1 + n) as f64 / (2 * n) as f64).exp())
        .collect();
    // low-pass -> band-pass
    let mut p = Vec::with_capacity(2 * n);
    let d: Vec<Complex64> = proto.iter().map(|r| r * (bw / 2.0)).collect();
    let disc: Vec<Complex64> = d.iter().map(|d| (d * d - wo * wo).sqrt()).collect();
    for i in 0..n {
        p.push(d[i] + disc[i]);
    }
    for i in 0..n {
        p.push(d[i] - disc[i]);
    }
    let z = vec![Complex64::new(0.0, 0.0); n];
    let k = bw.powi(n as i32);
    // bilinear, fs = 1
    let fs2 = 2.0;
    let mut z_d: Vec<Complex64> = z.iter().map(|z| (fs2 + z) / (fs2 - z)).collect();
    let p_d: Vec<Complex64> = p.iter().map(|p| (fs2 + p) / (fs2 - p)).collect();
    for _ in 0..p.len() - z.len() {
        z_d.push(Complex64::new(-1.0, 0.0));
    }
    let num = z.iter().fold(Complex64::new(1.0, 0.0), |acc, z| acc * (fs2 - z));
    let den = p.iter().fold(Complex64::new(1.0, 0.0), |acc, p| acc * (fs2 - p));
    let k_d = k * (num / den).re;
    let b: Vec<f64> = poly(&z_d).iter().map(|c| k_d * c.re).collect();
    let a: Vec<f64> = poly(&p_d).iter().map(|c| c.re).collect();
    Ok((b, a))
}

/// Direct-form II transposed; returns (y, final state).
pub fn lfilter(b: &[f64], a: &[f64], x: &[f64], zi: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut z = zi.to_vec();
    let m = z.len();
    let mut y = Vec::with_capacity(x.len());
    for &xi in x {
        let yi = b[0] * xi + if m > 0 { z[0] } else { 0.0 };
        for k in 0..m.saturating_sub(1) {
            z[k] = b[k + 1] * xi - a[k + 1] * yi + z[k + 1];
        }
        if m > 0 {
            z[m - 1] = b[m] * xi - a[m] * yi;
        }
        y.push(yi);
    }
    (y, z)
}

/// Solve A x = b by Gaussian elimination with partial pivoting (small dense systems).
pub fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Res<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let piv = (c..n).max_by(|&i, &j| a[i][c].abs().partial_cmp(&a[j][c].abs()).unwrap()).unwrap();
        if a[piv][c] == 0.0 {
            return Err("singular matrix".into());
        }
        a.swap(c, piv);
        b.swap(c, piv);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            if f != 0.0 {
                for k in c..n {
                    a[r][k] -= f * a[c][k];
                }
                b[r] -= f * b[c];
            }
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let mut s = b[r];
        for k in r + 1..n {
            s -= a[r][k] * x[k];
        }
        x[r] = s / a[r][r];
    }
    Ok(x)
}

pub fn lfilter_zi(b: &[f64], a: &[f64]) -> Res<Vec<f64>> {
    let m = a.len() - 1;
    if m == 0 {
        return Ok(vec![]);
    }
    if m == 2 && b.len() == 3 && a[0] == 1.0 {
        // Second order: the steady state in closed form. With gain k for a constant input,
        // zi = [b1 + b2 - (a1 + a2) k, b2 - a2 k]. Where the numerator sums to exactly 0
        // (band-pass and high-pass sections) this makes the response to a constant input
        // exactly zero; a general linear solve leaves rounding noise there, and beat
        // detection on a gap-filled (constant) stretch would then depend on that noise.
        let k = (b[0] + b[1] + b[2]) / (1.0 + a[1] + a[2]);
        return Ok(vec![b[1] + b[2] - (a[1] + a[2]) * k, b[2] - a[2] * k]);
    }
    // (I - A) with A[i][0] = -a[i+1], A[i][i+1] = 1
    let mut mat = vec![vec![0.0; m]; m];
    for i in 0..m {
        mat[i][i] += 1.0;
        mat[i][0] -= -a[i + 1];
        if i + 1 < m {
            mat[i][i + 1] -= 1.0;
        }
    }
    let rhs: Vec<f64> = (0..m).map(|i| b[i + 1] - a[i + 1] * b[0]).collect();
    solve(mat, rhs)
}

pub fn filtfilt(b: &[f64], a: &[f64], x: &[f64]) -> Res<Vec<f64>> {
    filtfilt_pad(b, a, x, 3 * a.len().max(b.len()))
}

/// `filtfilt(b, a, x, padlen=...)`.
pub fn filtfilt_pad(b: &[f64], a: &[f64], x: &[f64], padlen: usize) -> Res<Vec<f64>> {
    let n = x.len();
    if n == 0 {
        return Err("index 0 is out of bounds for axis 0 with size 0".into());
    }
    let mut padlen = padlen;
    if n <= padlen {
        padlen = n - 1;
    }
    let mut ext = Vec::with_capacity(n + 2 * padlen);
    for i in (1..=padlen).rev() {
        ext.push(2.0 * x[0] - x[i]);
    }
    ext.extend_from_slice(x);
    for i in 1..=padlen {
        ext.push(2.0 * x[n - 1] - x[n - 1 - i]);
    }
    let zi = lfilter_zi(b, a)?;
    let z0: Vec<f64> = zi.iter().map(|v| v * ext[0]).collect();
    let (mut y, _) = lfilter(b, a, &ext, &z0);
    y.reverse();
    let z1: Vec<f64> = zi.iter().map(|v| v * y[0]).collect();
    let (mut y2, _) = lfilter(b, a, &y, &z1);
    y2.reverse();
    Ok(y2[padlen..padlen + n].to_vec())
}

/// Butterworth band-pass as second-order sections `[b0, b1, b2, 1, a1, a2]`.
///
/// The (b, a) form above is what the Python library filters with, and it is not usable for
/// narrow low bands: for 0.1-0.5 Hz at 100 Hz the rounded 10th-order denominator has a pole
/// at |z| = 1.03 and the output diverges. Sections keep every pole pair exact to rounding.
pub fn butter_band_sos(order: usize, lo: f64, hi: f64) -> Res<Vec<[f64; 6]>> {
    if !(0.0 < lo && lo < hi && hi < 1.0) {
        return Err(format!("Wn must satisfy 0 < low < high < 1; got [{lo}, {hi}]"));
    }
    let wo_lo = 2.0 * (PI * lo / 2.0).tan();
    let wo_hi = 2.0 * (PI * hi / 2.0).tan();
    let wo = (wo_lo * wo_hi).sqrt();
    let bw = wo_hi - wo_lo;
    let n = order;
    let mut p: Vec<Complex64> = Vec::with_capacity(2 * n);
    for k in 1..=n {
        let d = Complex64::new(0.0, PI * (2 * k - 1 + n) as f64 / (2 * n) as f64).exp() * (bw / 2.0);
        let disc = (d * d - wo * wo).sqrt();
        p.push(d + disc);
        p.push(d - disc);
    }
    let fs2 = 2.0;
    let den = p.iter().fold(Complex64::new(1.0, 0.0), |acc, p| acc * (fs2 - p));
    let gain = bw.powi(n as i32) * (fs2.powi(n as i32) / den).re;
    let pd: Vec<Complex64> = p.iter().map(|p| (fs2 + p) / (fs2 - p)).collect();
    // one section per conjugate pair; real poles are paired among themselves
    let mut secs: Vec<(f64, f64)> = vec![]; // (a1, a2)
    let mut reals: Vec<f64> = vec![];
    for q in &pd {
        if q.im.abs() <= 1e-12 * q.norm().max(1.0) {
            reals.push(q.re);
        } else if q.im > 0.0 {
            secs.push((-2.0 * q.re, q.norm_sqr()));
        }
    }
    reals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    for w in reals.chunks(2) {
        if w.len() != 2 {
            return Err("butter_band_sos: unpaired real pole".into());
        }
        secs.push((-(w[0] + w[1]), w[0] * w[1]));
    }
    if secs.len() != n {
        return Err("butter_band_sos: pole pairing failed".into());
    }
    secs.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap()); // pole radius ascending
    Ok(secs
        .iter()
        .enumerate()
        .map(|(i, &(a1, a2))| {
            let g = if i == 0 { gain } else { 1.0 };
            [g, 0.0, -g, 1.0, a1, a2] // zeros at +1 and -1
        })
        .collect())
}

/// Zero-phase filtering with sections (scipy.signal.sosfiltfilt: odd padding, steady-state start).
pub fn sosfiltfilt(sos: &[[f64; 6]], x: &[f64]) -> Res<Vec<f64>> {
    let n = x.len();
    if n == 0 {
        return Err("index 0 is out of bounds for axis 0 with size 0".into());
    }
    let mut padlen = 3 * (2 * sos.len() + 1);
    if n <= padlen {
        padlen = n - 1;
    }
    let mut ext = Vec::with_capacity(n + 2 * padlen);
    for i in (1..=padlen).rev() {
        ext.push(2.0 * x[0] - x[i]);
    }
    ext.extend_from_slice(x);
    for i in 1..=padlen {
        ext.push(2.0 * x[n - 1] - x[n - 1 - i]);
    }
    let mut zis: Vec<Vec<f64>> = Vec::with_capacity(sos.len());
    let mut scale = 1.0;
    for s in sos {
        let zi = lfilter_zi(&s[..3], &s[3..])?;
        zis.push(zi.iter().map(|v| v * scale).collect());
        scale *= (s[0] + s[1] + s[2]) / (s[3] + s[4] + s[5]);
    }
    let pass = |sig: Vec<f64>| -> Vec<f64> {
        let x0 = sig[0];
        let mut y = sig;
        for (s, zi) in sos.iter().zip(&zis) {
            let z: Vec<f64> = zi.iter().map(|v| v * x0).collect();
            y = lfilter(&s[..3], &s[3..], &y, &z).0;
        }
        y
    };
    let mut y = pass(ext);
    y.reverse();
    let mut y = pass(y);
    y.reverse();
    Ok(y[padlen..padlen + n].to_vec())
}

/// Order-5 Butterworth band-pass, zero phase, in second-order sections.
pub fn band_pass(data: &[f64], srate: f64, fl: f64, fh: f64) -> Res<Vec<f64>> {
    let (fl, fh) = if fl > fh { (fh, fl) } else { (fl, fh) };
    let nyq = 0.5 * srate;
    sosfiltfilt(&butter_band_sos(5, fl / nyq, fh / nyq)?, data)
}

/// The Python library's band-pass in (b, a) form - kept for comparison only (see above).
pub fn band_pass_ba(data: &[f64], srate: f64, fl: f64, fh: f64) -> Res<Vec<f64>> {
    let (fl, fh) = if fl > fh { (fh, fl) } else { (fl, fh) };
    let nyq = 0.5 * srate;
    let (b, a) = butter_band(5, fl / nyq, fh / nyq)?;
    filtfilt(&b, &a, data)
}

// ---------------------------------------------------------------- beats and breathing

pub fn estimate_heart_freq(data: &[f64], srate: f64) -> f64 {
    let (fl, fh) = (30.0 / 60.0, 200.0 / 60.0);
    let n = data.len();
    if n == 0 {
        return 0.0;
    }
    let mut buf: Vec<Complex64> = data.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    FftPlanner::new().plan_fft_forward(n).process(&mut buf);
    let p: Vec<f64> = buf.iter().map(|c| c.norm().powi(2)).collect();
    let (mut maxf, mut maxval) = (0.0, 0.0);
    for w in 0..n {
        let f = w as f64 * srate / n as f64;
        if fl <= f && f <= fh {
            let mut h = 0.0;
            for k in 1..12 {
                h += (2.0 * p[w]).min(p[(k * w) % n]);
            }
            if h > maxval {
                maxval = h;
                maxf = f;
            }
        }
    }
    maxf
}

/// Pressure / pleth beat detection -> (minlist, maxlist); maxlist has one more entry.
pub fn detect_peaks(data: &[f64], srate: f64) -> Res<(Vec<usize>, Vec<usize>)> {
    let raw = data;
    let raw_srate = srate;
    let data = resample_hz(data, srate, 100.0);
    let srate = 100.0;
    let fh = 200.0 / 60.0;
    let fl = 30.0 / 60.0;

    let y1 = band_pass(&data, srate, 0.5 * fl, 3.0 * fh)?;
    let mut hf = estimate_heart_freq(&y1, srate);
    if hf == 0.0 {
        hf = 75.0 / 60.0;
    }
    let y2 = band_pass(&data, srate, 0.5 * fl, 2.5 * hf)?;
    let d2: Vec<f64> = y2.windows(2).map(|w| w[1] - w[0]).collect();
    if d2.is_empty() {
        return Err("index -1 is out of bounds for axis 0 with size 0".into()); // np.percentile of nothing
    }
    let p2 = detect_maxima(&d2, Some(90.0));
    let y3 = band_pass(&data, srate, 0.5 * fl, 10.0 * hf)?;
    let p3 = detect_maxima(&y3, Some(60.0));

    // first p3 after each p2 (the last p3 when none follows, as the Python loop leaves it)
    let mut p4: Vec<usize> = vec![];
    let mut last_p3 = 0usize;
    for &i2 in &p2 {
        let i3 = match p3.iter().find(|&&v| v > i2) {
            Some(&v) => v,
            None => p3.last().copied().unwrap_or(0),
        };
        if i3 != 0 && last_p3 != i3 {
            p4.push(i3);
            last_p3 = i3;
        }
    }

    let m = detect_maxima(&data, Some(0.0));
    let mut pc: Vec<usize> = vec![];
    let mut last: Option<usize> = None;
    for &i4 in &p4 {
        let cand = find_nearest(&m, i4)?;
        if Some(cand) != last {
            pc.push(cand);
            last = Some(cand);
        }
    }

    let ht = 1.0 / hf;

    // false negatives: fill gaps longer than 1.75 beats with the highest maximum inside
    let mut i: i64 = -1;
    while i < pc.len() as i64 {
        let mut idx_from = if i < 0 { 0.0 } else { pc[i as usize] as f64 };
        let mut idx_to = if i >= pc.len() as i64 - 1 { (data.len() - 1) as f64 } else { pc[(i + 1) as usize] as f64 };
        if idx_to - idx_from < 1.75 * ht * srate {
            i += 1;
            continue;
        }
        idx_from += 0.2 * ht * srate;
        idx_to -= 0.2 * ht * srate;
        let mut idx_max: Option<usize> = None;
        let mut val_max = 0.0;
        for &cand in &m[searchsorted(&m, idx_from)..] {
            if cand as f64 >= idx_to {
                break;
            }
            if idx_max.is_none() || val_max < data[cand] {
                val_max = data[cand];
                idx_max = Some(cand);
            }
        }
        if let Some(im) = idx_max {
            pc.insert((i + 1) as usize, im);
            i -= 1;
        }
        i += 1;
    }

    // false positives: beats closer than 0.75 beat
    let mut i: i64 = 0;
    while i < pc.len() as i64 - 1 {
        let iu = i as usize;
        let (idx1, idx2) = (pc[iu] as f64, pc[iu + 1] as f64);
        if idx2 - idx1 < 0.75 * ht * srate {
            let mut idx_del = iu + 1;
            if 1 < i && i < pc.len() as i64 - 2 {
                let (prev, next) = (pc[iu - 1] as f64, pc[iu + 2] as f64);
                let d1 = (next + prev - 2.0 * idx1).abs();
                let d2 = (next + prev - 2.0 * idx2).abs();
                idx_del = if d1 > d2 { iu } else { iu + 1 };
            } else if i == 0 {
                idx_del = iu;
            } else if i == pc.len() as i64 - 2 {
                idx_del = iu + 1;
            }
            pc.remove(idx_del);
            i -= 1;
        }
        i += 1;
    }

    pc.dedup();

    let ratio = (raw_srate / srate).ceil() as i64;
    let mut maxlist = Vec::with_capacity(pc.len());
    for &mi in &pc {
        let idx = (mi as f64 * raw_srate / srate) as i64;
        maxlist.push(max_idx(raw, idx - ratio - 1, idx + ratio + 1)?);
    }
    let mut minlist = Vec::with_capacity(maxlist.len().saturating_sub(1));
    for w in maxlist.windows(2) {
        minlist.push(min_idx(raw, w[0] as i64, w[1] as i64)?);
    }
    Ok((minlist, maxlist))
}

/// count-adv respiratory rate (per minute) from a respiratory-modulated series.
pub fn estimate_resp_rate(data: &[f64], srate: f64) -> Res<f64> {
    let filted = band_pass(data, srate, 0.1, 0.5)?;
    let maxlist = detect_maxima(&filted, None);
    let mut extrema = maxlist.clone();
    for w in maxlist.windows(2) {
        extrema.push(min_idx(data, w[0] as i64 + 1, w[1] as i64)?);
    }
    extrema.sort();
    while extrema.len() >= 4 {
        let diffs: Vec<f64> = extrema.windows(2).map(|w| (filted[w[0]] - filted[w[1]]).abs()).collect();
        let th = 0.1 * percentile(&diffs, 75.0);
        let mut minidx = 0;
        for (i, d) in diffs.iter().enumerate() {
            if *d < diffs[minidx] {
                minidx = i;
            }
        }
        if diffs[minidx] >= th {
            break;
        }
        extrema.remove(minidx);
        extrema.remove(minidx);
    }
    if extrema.len() < 3 {
        return Ok(13.0);
    }
    let d: Vec<f64> = extrema.windows(2).map(|w| (w[1] - w[0]) as f64).collect();
    let resp_len = mean(&d) * 2.0;
    Ok(60.0 * srate / resp_len)
}

// ---------------------------------------------------------------- cubic spline (not-a-knot)

/// scipy.interpolate.CubicSpline(x, y)(xq) with the default not-a-knot ends and extrapolation.
pub fn cubic_spline(x: &[f64], y: &[f64], xq: &[f64]) -> Res<Vec<f64>> {
    let n = x.len();
    if n < 2 {
        return Err("`x` must contain at least 2 elements.".into());
    }
    if x.windows(2).any(|w| w[1] <= w[0]) {
        return Err("`x` must be strictly increasing sequence.".into());
    }
    let dx: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    let slope: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / dx[i]).collect();
    let s: Vec<f64> = if n == 2 {
        vec![slope[0], slope[0]]
    } else if n == 3 {
        let a = vec![
            vec![1.0, 1.0, 0.0],
            vec![dx[1], 2.0 * (dx[0] + dx[1]), dx[0]],
            vec![0.0, 1.0, 1.0],
        ];
        let b = vec![2.0 * slope[0], 3.0 * (dx[0] * slope[1] + dx[1] * slope[0]), 2.0 * slope[1]];
        solve(a, b)?
    } else {
        let mut a = vec![vec![0.0; n]; n];
        let mut b = vec![0.0; n];
        for i in 1..n - 1 {
            a[i][i - 1] = dx[i];
            a[i][i] = 2.0 * (dx[i - 1] + dx[i]);
            a[i][i + 1] = dx[i - 1];
            b[i] = 3.0 * (dx[i] * slope[i - 1] + dx[i - 1] * slope[i]);
        }
        a[0][0] = dx[1];
        a[0][1] = x[2] - x[0];
        let d = x[2] - x[0];
        b[0] = ((dx[0] + 2.0 * d) * dx[1] * slope[0] + dx[0] * dx[0] * slope[1]) / d;
        a[n - 1][n - 1] = dx[n - 3];
        a[n - 1][n - 2] = x[n - 1] - x[n - 3];
        let d = x[n - 1] - x[n - 3];
        b[n - 1] = (dx[n - 2] * dx[n - 2] * slope[n - 3] + (2.0 * d + dx[n - 2]) * dx[n - 3] * slope[n - 2]) / d;
        solve(a, b)?
    };
    let mut out = Vec::with_capacity(xq.len());
    for &q in xq {
        let mut i = x.partition_point(|&v| v <= q);
        i = i.saturating_sub(1).min(n - 2);
        let t = (s[i] + s[i + 1] - 2.0 * slope[i]) / dx[i];
        let c0 = t / dx[i];
        let c1 = (slope[i] - s[i]) / dx[i] - t;
        let h = q - x[i];
        out.push(((c0 * h + c1) * h + s[i]) * h + y[i]);
    }
    Ok(out)
}

// ---------------------------------------------------------------- helpers of the stage-2 filters

/// Butterworth high-pass `butter(order, wn, btype='high')` in (b, a) form (low orders only).
pub fn butter_high(order: usize, wn: f64) -> Res<(Vec<f64>, Vec<f64>)> {
    if !(0.0 < wn && wn < 1.0) {
        return Err(format!("Wn must be in (0, 1); got {wn}"));
    }
    let wo = 2.0 * (PI * wn / 2.0).tan();
    let n = order;
    let one = Complex64::new(1.0, 0.0);
    let proto: Vec<Complex64> = (1..=n)
        .map(|k| Complex64::new(0.0, PI * (2 * k - 1 + n) as f64 / (2 * n) as f64).exp())
        .collect();
    let k_hp = (one / proto.iter().fold(one, |acc, p| acc * (-p))).re;
    let p: Vec<Complex64> = proto.iter().map(|p| Complex64::new(wo, 0.0) / p).collect();
    let fs2 = 2.0;
    let z_d = vec![one; n]; // (2 + 0) / (2 - 0)
    let p_d: Vec<Complex64> = p.iter().map(|p| (fs2 + p) / (fs2 - p)).collect();
    let num = (0..n).fold(one, |acc, _| acc * fs2);
    let den = p.iter().fold(one, |acc, p| acc * (fs2 - p));
    let k_d = k_hp * (num / den).re;
    let b: Vec<f64> = poly(&z_d).iter().map(|c| k_d * c.re).collect();
    let a: Vec<f64> = poly(&p_d).iter().map(|c| c.re).collect();
    Ok((b, a))
}

/// np.gradient of a 1-D array with unit spacing.
pub fn gradient(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n < 2 {
        return vec![0.0; n];
    }
    let mut g = Vec::with_capacity(n);
    g.push(x[1] - x[0]);
    for i in 1..n - 1 {
        g.push((x[i + 1] - x[i - 1]) / 2.0);
    }
    g.push(x[n - 1] - x[n - 2]);
    g
}

/// np.convolve(a, v, mode='same').
pub fn convolve_same(a: &[f64], v: &[f64]) -> Vec<f64> {
    let (a, v) = if v.len() > a.len() { (v, a) } else { (a, v) };
    let (n1, n) = (a.len(), v.len());
    if n == 0 {
        return vec![];
    }
    let off = (n - 1) / 2;
    (0..n1)
        .map(|i| {
            let t = i + off; // index into the full convolution
            let jlo = (t + 1).saturating_sub(n1);
            let jhi = t.min(n - 1);
            let mut s = 0.0;
            for j in jlo..=jhi {
                s += a[t - j] * v[j];
            }
            s
        })
        .collect()
}

/// Centered boxcar smoothing, `np.convolve(x, ones(k) / k, 'same')`.
pub fn boxcar_smooth(x: &[f64], k: usize) -> Vec<f64> {
    if k <= 1 {
        return x.to_vec();
    }
    convolve_same(x, &vec![1.0 / k as f64; k])
}

/// opendsp `find_peaks(x, prominence=(None, None))`: (local maxima, prominences).
pub fn find_peaks_prom(x: &[f64]) -> (Vec<usize>, Vec<f64>) {
    let n = x.len();
    let mut peaks = vec![];
    if n >= 3 {
        let mut i = 1;
        while i < n - 1 {
            if x[i] > x[i - 1] {
                let mut j = i;
                while j < n - 1 && x[j] == x[j + 1] {
                    j += 1;
                }
                if j < n - 1 && x[j] > x[j + 1] {
                    peaks.push(i);
                }
                i = j + 1;
            } else {
                i += 1;
            }
        }
    }
    let proms = peaks
        .iter()
        .map(|&p| {
            let h = x[p];
            let (mut i, mut lmin) = (p, h);
            while i > 0 {
                i -= 1;
                if x[i] > h {
                    break;
                }
                if x[i] < lmin {
                    lmin = x[i];
                }
            }
            let (mut i, mut rmin) = (p, h);
            while i < n - 1 {
                i += 1;
                if x[i] > h {
                    break;
                }
                if x[i] < rmin {
                    rmin = x[i];
                }
            }
            h - lmin.max(rmin)
        })
        .collect();
    (peaks, proms)
}

/// Index of the first maximum (np.argmax); 0 for an empty slice.
pub fn argmax(x: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..x.len() {
        if x[i] > x[best] {
            best = i;
        }
    }
    best
}

/// np.hamming(m).
pub fn hamming(m: usize) -> Vec<f64> {
    if m == 1 {
        return vec![1.0];
    }
    (0..m)
        .map(|i| 0.54 + 0.46 * (PI * (2.0 * i as f64 + 1.0 - m as f64) / (m as f64 - 1.0)).cos())
        .collect()
}

/// np.blackman(m).
pub fn blackman(m: usize) -> Vec<f64> {
    if m == 1 {
        return vec![1.0];
    }
    (0..m)
        .map(|i| {
            let n = 2.0 * i as f64 + 1.0 - m as f64;
            0.42 + 0.5 * (PI * n / (m as f64 - 1.0)).cos() + 0.08 * (2.0 * PI * n / (m as f64 - 1.0)).cos()
        })
        .collect()
}

/// |FFT(x)| of a real series (np.abs(np.fft.fft(x))).
pub fn fft_abs(x: &[f64]) -> Vec<f64> {
    if x.is_empty() {
        return vec![];
    }
    let mut buf: Vec<Complex64> = x.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    FftPlanner::new().plan_fft_forward(x.len()).process(&mut buf);
    buf.iter().map(|c| c.norm()).collect()
}

/// scipy.stats.norm.cdf(x, mu, sd).
pub fn norm_cdf(x: f64, mu: f64, sd: f64) -> f64 {
    let a = (x - mu) / sd;
    if a.is_nan() {
        return f64::NAN;
    }
    let x = a * std::f64::consts::FRAC_1_SQRT_2;
    let z = x.abs();
    if z < std::f64::consts::FRAC_1_SQRT_2 {
        0.5 + 0.5 * libm::erf(x)
    } else {
        let y = 0.5 * libm::erfc(z);
        if x > 0.0 { 1.0 - y } else { y }
    }
}

/// np.linalg.lstsq(A, b)[0] with A given by its columns: minimum-norm least squares through
/// a one-sided Jacobi SVD; singular values below eps * max(m, n) * largest count as zero.
pub fn lstsq(cols: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = cols.len();
    let m = b.len();
    let mut u: Vec<Vec<f64>> = cols.to_vec();
    let mut v = vec![vec![0.0; n]; n];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    for _ in 0..60 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let (alpha, beta, gamma) = (dot(&u[p], &u[p]), dot(&u[q], &u[q]), dot(&u[p], &u[q]));
                if gamma == 0.0 || gamma.abs() <= 1e-15 * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for k in 0..m {
                    let (up, uq) = (u[p][k], u[q][k]);
                    u[p][k] = c * up - s * uq;
                    u[q][k] = s * up + c * uq;
                }
                for k in 0..n {
                    let (vp, vq) = (v[k][p], v[k][q]);
                    v[k][p] = c * vp - s * vq;
                    v[k][q] = s * vp + c * vq;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let sig: Vec<f64> = u.iter().map(|c| dot(c, c).sqrt()).collect();
    let smax = sig.iter().cloned().fold(0.0, f64::max);
    let cut = f64::EPSILON * m.max(n) as f64 * smax;
    let mut x = vec![0.0; n];
    for j in 0..n {
        if sig[j] > cut {
            let w = dot(&u[j], b) / (sig[j] * sig[j]);
            for k in 0..n {
                x[k] += v[k][j] * w;
            }
        }
    }
    x
}

/// Python's round(): half to even.
pub fn pyround(x: f64) -> f64 {
    x.round_ties_even()
}

// ---------------------------------------------------------------- helpers of the later ports

/// Butterworth low-pass `butter(order, wn)` in (b, a) form (low orders only).
pub fn butter_low(order: usize, wn: f64) -> Res<(Vec<f64>, Vec<f64>)> {
    if !(0.0 < wn && wn < 1.0) {
        return Err(format!("Wn must be in (0, 1); got {wn}"));
    }
    let wo = 2.0 * (PI * wn / 2.0).tan();
    let n = order;
    let one = Complex64::new(1.0, 0.0);
    let p: Vec<Complex64> = (1..=n)
        .map(|k| Complex64::new(0.0, PI * (2 * k - 1 + n) as f64 / (2 * n) as f64).exp() * wo)
        .collect();
    let k_lp = wo.powi(n as i32);
    let fs2 = 2.0;
    let z_d = vec![-one; n];
    let p_d: Vec<Complex64> = p.iter().map(|p| (fs2 + p) / (fs2 - p)).collect();
    let den = p.iter().fold(one, |acc, p| acc * (fs2 - p));
    let k_d = k_lp * (one / den).re;
    let b: Vec<f64> = poly(&z_d).iter().map(|c| k_d * c.re).collect();
    let a: Vec<f64> = poly(&p_d).iter().map(|c| c.re).collect();
    Ok((b, a))
}

/// `scipy.signal.find_peaks(x, distance=distance)`: strict local maxima (the middle of a
/// plateau), then the lower of two peaks closer than `distance` is dropped, highest first.
pub fn find_peaks_distance(x: &[f64], distance: usize) -> Vec<usize> {
    select_by_distance(x, local_maxima(x), distance)
}

/// `scipy.signal.find_peaks(x, height=height, distance=distance)` with one height per sample.
pub fn find_peaks_height_distance(x: &[f64], height: &[f64], distance: usize) -> Vec<usize> {
    let peaks = local_maxima(x).into_iter().filter(|&p| x[p] >= height[p]).collect();
    select_by_distance(x, peaks, distance)
}

/// Strict local maxima of `x`, a plateau by its middle (scipy's `_local_maxima_1d`).
fn local_maxima(x: &[f64]) -> Vec<usize> {
    let n = x.len();
    let mut peaks = vec![];
    if n >= 3 {
        let i_max = n - 1;
        let mut i = 1;
        while i < i_max {
            if x[i - 1] < x[i] {
                let mut ahead = i + 1;
                while ahead < i_max && x[ahead] == x[i] {
                    ahead += 1;
                }
                if x[ahead] < x[i] {
                    peaks.push((i + ahead - 1) / 2);
                    i = ahead;
                }
            }
            i += 1;
        }
    }
    peaks
}

/// Of two peaks closer than `distance`, the lower is dropped, highest first.
fn select_by_distance(x: &[f64], peaks: Vec<usize>, distance: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..peaks.len()).collect();
    order.sort_by(|&a, &b| x[peaks[a]].partial_cmp(&x[peaks[b]]).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep = vec![true; peaks.len()];
    for &j in order.iter().rev() {
        if !keep[j] {
            continue;
        }
        let mut k = j;
        while k > 0 && peaks[j] - peaks[k - 1] < distance {
            k -= 1;
            keep[k] = false;
        }
        let mut k = j + 1;
        while k < peaks.len() && peaks[k] - peaks[j] < distance {
            keep[k] = false;
            k += 1;
        }
    }
    peaks.into_iter().zip(keep).filter(|(_, k)| *k).map(|(p, _)| p).collect()
}

/// np.convolve(a, v, mode='full').
pub fn convolve_full(a: &[f64], v: &[f64]) -> Vec<f64> {
    if a.is_empty() || v.is_empty() {
        return vec![];
    }
    let mut out = vec![0.0; a.len() + v.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in v.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    out
}

/// np.convolve(a, v, mode='valid') for len(a) >= len(v).
pub fn convolve_valid(a: &[f64], v: &[f64]) -> Vec<f64> {
    if v.is_empty() || a.len() < v.len() {
        return vec![];
    }
    let m = v.len();
    (0..a.len() - m + 1).map(|i| (0..m).map(|j| a[i + m - 1 - j] * v[j]).sum()).collect()
}

/// np.pad(x, pad, mode='symmetric') (edge sample repeated; reflections repeat for long pads).
pub fn pad_symmetric(x: &[f64], pad: usize) -> Vec<f64> {
    let n = x.len() as i64;
    if n == 0 {
        return vec![];
    }
    (-(pad as i64)..n + pad as i64)
        .map(|i| {
            let m = i.rem_euclid(2 * n);
            x[(if m < n { m } else { 2 * n - 1 - m }) as usize]
        })
        .collect()
}

/// A wavelet filter bank (lo_d, hi_d, lo_r, hi_r); odd lengths are zero-padded to even.
pub struct Wavelet {
    pub lo_d: Vec<f64>,
    pub hi_d: Vec<f64>,
    pub lo_r: Vec<f64>,
    pub hi_r: Vec<f64>,
}

impl Wavelet {
    pub fn new(lo_d: &[f64], hi_d: &[f64], lo_r: &[f64], hi_r: &[f64]) -> Wavelet {
        let fix = |f: &[f64]| {
            let mut v = f.to_vec();
            if v.len() % 2 == 1 {
                v.push(0.0);
            }
            v
        };
        Wavelet { lo_d: fix(lo_d), hi_d: fix(hi_d), lo_r: fix(lo_r), hi_r: fix(hi_r) }
    }

    pub fn db2() -> Wavelet {
        Wavelet::new(
            &[-0.12940952255126037, 0.22414386804201340, 0.83651630373780790, 0.48296291314453416],
            &[-0.48296291314453416, 0.83651630373780790, -0.22414386804201340, -0.12940952255126037],
            &[0.48296291314453416, 0.83651630373780790, 0.22414386804201340, -0.12940952255126037],
            &[-0.12940952255126037, -0.22414386804201340, 0.83651630373780790, -0.48296291314453416],
        )
    }
}

/// Multilevel DWT (opendsp.wavedec, pywt mode 'symmetric'): [cA_n, cD_n, ..., cD_1].
pub fn wavedec(data: &[f64], w: &Wavelet, level: usize) -> Vec<Vec<f64>> {
    let mut a = data.to_vec();
    let mut details = vec![];
    for _ in 0..level {
        let ext = pad_symmetric(&a, w.lo_d.len() - 1);
        let ca: Vec<f64> = convolve_valid(&ext, &w.lo_d).into_iter().skip(1).step_by(2).collect();
        let cd: Vec<f64> = convolve_valid(&ext, &w.hi_d).into_iter().skip(1).step_by(2).collect();
        a = ca;
        details.push(cd);
    }
    let mut out = vec![a];
    out.extend(details.into_iter().rev());
    out
}

/// Inverse of `wavedec` (opendsp.waverec).
pub fn waverec(coeffs: &[Vec<f64>], w: &Wavelet) -> Res<Vec<f64>> {
    let mut a = coeffs[0].clone();
    for cd in &coeffs[1..] {
        let n = a.len().min(cd.len());
        let up = |c: &[f64]| {
            let mut u = vec![0.0; 2 * n];
            for (i, v) in c[..n].iter().enumerate() {
                u[2 * i + 1] = *v;
            }
            u
        };
        let (ra, rd) = (convolve_full(&up(&a), &w.lo_r), convolve_full(&up(cd), &w.hi_r));
        let drop = w.lo_r.len() - 1;
        if n == 0 || ra.len() < drop + 2 * n - 2 {
            return Err("waverec: too few coefficients".into());
        }
        a = (drop..drop + 2 * n - 2).map(|i| ra[i] + rd[i]).collect();
    }
    Ok(a)
}

/// Gaussian first-derivative CWT at one scale (opendsp.cwt(data, [scale], 'gaus1')[0]).
pub fn cwt_gaus1(data: &[f64], scale: f64) -> Vec<f64> {
    let n = data.len();
    let mut l = ((10.0 * scale) as i64).max(16);
    if l % 2 == 0 {
        l += 1;
    }
    if l > n as i64 {
        l = if n % 2 == 1 { n as i64 } else { n as i64 - 1 };
    }
    if l < 3 {
        return vec![0.0; n];
    }
    let l = l as usize;
    // psi reversed
    let rev: Vec<f64> = (0..l)
        .rev()
        .map(|i| {
            let t = (i as f64 - (l / 2) as f64) / scale;
            -2.0 * t * (-t * t).exp()
        })
        .collect();
    let s = scale.sqrt();
    convolve_same(data, &rev).into_iter().map(|v| v / s).collect()
}

/// Cubic-spline removal of ECG baseline wander (openvital.remove_wander_spline).
pub fn remove_wander_spline(data: &[f64], srate: f64) -> Res<Vec<f64>> {
    let n = data.len() as i64;
    let at = |i: i64| -> Res<f64> {
        // Python indexing: negative indices count from the end
        let k = if i < 0 { i + n } else { i };
        if k < 0 || k >= n {
            return Err("index out of range".into());
        }
        Ok(data[k as usize])
    };
    let downslope = convolve_same(data, &[-1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0]);
    let r_list = crate::qrs::detect_qrs(data, srate)?;
    let rsize = (0.060 * srate) as usize;
    let jsize = (0.066 * srate) as i64;
    let mut knots: Vec<i64> = vec![];
    for &ridx in &r_list {
        let end = (ridx + rsize).min(downslope.len());
        if ridx >= end {
            return Err("max() arg is an empty sequence".into());
        }
        let th = 0.6 * downslope[ridx..end].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        for j in ridx..ridx + rsize {
            if j >= downslope.len() {
                return Err("index out of range".into());
            }
            if downslope[j] >= th {
                knots.push(j as i64 - jsize);
                break;
            }
        }
    }
    let mut baseline = vec![0.0; data.len()];
    if knots.len() >= 4 {
        for i in 1..knots.len() - 2 {
            let (x1, x2) = (knots[i], knots[i + 1]);
            let (y1, y2) = (at(x1)?, at(x2)?);
            let d1 = (at(x2)? - at(knots[i - 1])?) / (x2 - knots[i - 1]) as f64;
            let d2 = (at(knots[i + 2])? - at(x1)?) / (knots[i + 2] - x1) as f64;
            let dx = (x2 - x1) as f64;
            let a = -2.0 * (y2 - y1) / (dx * dx * dx) + (d2 + d1) / (dx * dx);
            let b = 3.0 * (y2 - y1) / (dx * dx) - (d2 + 2.0 * d1) / dx;
            for x in x1..x2 {
                let xa = (x - x1) as f64;
                let k = if x < 0 { x + n } else { x };
                if k < 0 || k >= n {
                    return Err("list assignment index out of range".into());
                }
                baseline[k as usize] = a * (xa * xa * xa) + b * (xa * xa) + d1 * xa + y1;
            }
        }
    }
    Ok(data.iter().zip(&baseline).map(|(d, b)| d - b).collect())
}

/// np.fft.fft of a real series.
pub fn fft(x: &[f64]) -> Vec<Complex64> {
    let mut buf: Vec<Complex64> = x.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    if !buf.is_empty() {
        FftPlanner::new().plan_fft_forward(x.len()).process(&mut buf);
    }
    buf
}

/// `scipy.ndimage.gaussian_filter1d(x, sigma, mode='nearest')` (truncate 4).
pub fn gaussian_filter1d(x: &[f64], sigma: f64) -> Vec<f64> {
    let r = (4.0 * sigma + 0.5) as i64;
    let mut w: Vec<f64> = (-r..=r).map(|i| (-0.5 * (i * i) as f64 / (sigma * sigma)).exp()).collect();
    let sum: f64 = w.iter().sum();
    w.iter_mut().for_each(|v| *v /= sum);
    let n = x.len() as i64;
    (0..n)
        .map(|i| (-r..=r).zip(&w).map(|(k, wk)| wk * x[(i + k).clamp(0, n - 1) as usize]).sum())
        .collect()
}

/// `scipy.ndimage.median_filter(x, size, mode='nearest')`, odd `size`.
pub fn median_filter_nearest(x: &[f64], size: usize) -> Vec<f64> {
    let r = (size / 2) as i64;
    let n = x.len() as i64;
    (0..n)
        .map(|i| median(&(-r..=r).map(|k| x[(i + k).clamp(0, n - 1) as usize]).collect::<Vec<f64>>()))
        .collect()
}
