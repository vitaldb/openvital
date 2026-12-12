//! Inference for the model filters: the few 1-D layers their networks use, in float32
//! like the frameworks they were trained in. No dependency; weights are embedded in the
//! binary (`weights/*.ovw`, written by `parity/export_weights.py`).

use crate::dsp::Res;
use std::collections::HashMap;

/// A (channels, length) signal, row-major.
#[derive(Clone, Debug)]
pub struct T {
    pub c: usize,
    pub l: usize,
    pub d: Vec<f32>,
}

impl T {
    pub fn new(c: usize, l: usize) -> T {
        T { c, l, d: vec![0.0; c * l] }
    }

    pub fn from_signal(x: &[f32]) -> T {
        T { c: 1, l: x.len(), d: x.to_vec() }
    }

    pub fn row(&self, c: usize) -> &[f32] {
        &self.d[c * self.l..(c + 1) * self.l]
    }

    pub fn relu(mut self) -> T {
        for v in &mut self.d {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        self
    }

    /// self += other (same shape).
    pub fn add(mut self, o: &T) -> T {
        for (a, b) in self.d.iter_mut().zip(&o.d) {
            *a += b;
        }
        self
    }

    /// Channel-wise concatenation (torch.cat(..., 1)).
    pub fn cat(parts: &[T]) -> T {
        let l = parts[0].l;
        let mut d = Vec::with_capacity(parts.iter().map(|p| p.d.len()).sum());
        for p in parts {
            d.extend_from_slice(&p.d);
        }
        T { c: d.len() / l.max(1), l, d }
    }

    /// Mean over the length of every channel (global average pooling).
    pub fn gap(&self) -> Vec<f32> {
        (0..self.c).map(|c| self.row(c).iter().sum::<f32>() / self.l as f32).collect()
    }

    /// Max pooling; `pad` positions on both sides count as -inf (torch), and with `ceil`
    /// a last, partly filled window is kept (keras padding='same').
    pub fn maxpool(&self, k: usize, stride: usize, pad: usize, ceil: bool) -> T {
        let span = self.l + 2 * pad;
        let lo = if span < k {
            if ceil && self.l > 0 { 1 } else { 0 }
        } else if ceil {
            (span - k).div_ceil(stride) + 1
        } else {
            (span - k) / stride + 1
        };
        let mut o = T::new(self.c, lo);
        for c in 0..self.c {
            let x = self.row(c);
            for t in 0..lo {
                let a = (t * stride).saturating_sub(pad);
                let b = (t * stride + k).saturating_sub(pad).min(self.l);
                let mut m = f32::NEG_INFINITY;
                for &v in &x[a..b] {
                    if v > m {
                        m = v;
                    }
                }
                o.d[c * lo + t] = m;
            }
        }
        o
    }

    /// AvgPool1d(2).
    pub fn avgpool2(&self) -> T {
        let lo = self.l / 2;
        let mut o = T::new(self.c, lo);
        for c in 0..self.c {
            let x = self.row(c);
            for t in 0..lo {
                o.d[c * lo + t] = (x[2 * t] + x[2 * t + 1]) / 2.0;
            }
        }
        o
    }
}

/// IEEE 754 half precision to f32.
fn half(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let bits = match e {
        0 if m == 0 => s << 31,
        0 => {
            // subnormal: shift the mantissa up to its leading one
            let sh = m.leading_zeros() - 21;
            (s << 31) | ((113 - sh) << 23) | ((m << sh) & 0x3ff) << 13
        }
        31 => (s << 31) | 0x7f80_0000 | (m << 13),
        _ => (s << 31) | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// The tensors of one model, by name.
pub struct Weights(HashMap<String, (Vec<usize>, Vec<f32>)>);

impl Weights {
    pub fn parse(bytes: &[u8]) -> Weights {
        let u32at = |p: usize| u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
        // OVW1: every tensor float32. OVW2: a byte after each tensor's shape says how it is
        // stored: 0 float32, 1 float16, 2 int8 with one float32 scale per first-axis slice
        // (an output channel); all become float32 here, the arithmetic is the same.
        let v2 = &bytes[..4] == b"OVW2";
        assert!(v2 || &bytes[..4] == b"OVW1", "weight file");
        let n = u32at(4);
        let mut p = 8;
        let mut map = HashMap::new();
        for _ in 0..n {
            let nl = u16::from_le_bytes(bytes[p..p + 2].try_into().unwrap()) as usize;
            let name = String::from_utf8(bytes[p + 2..p + 2 + nl].to_vec()).unwrap();
            p += 2 + nl;
            let nd = bytes[p] as usize;
            p += 1;
            let dims: Vec<usize> = (0..nd).map(|i| u32at(p + 4 * i)).collect();
            p += 4 * nd;
            let cnt: usize = dims.iter().product();
            let kind = if v2 { bytes[p] } else { 0 };
            p += v2 as usize;
            let vals: Vec<f32> = match kind {
                0 => {
                    let v = (0..cnt).map(|i| f32::from_le_bytes(bytes[p + 4 * i..p + 4 * i + 4].try_into().unwrap())).collect();
                    p += 4 * cnt;
                    v
                }
                1 => {
                    let v = (0..cnt).map(|i| half(u16::from_le_bytes([bytes[p + 2 * i], bytes[p + 2 * i + 1]]))).collect();
                    p += 2 * cnt;
                    v
                }
                2 => {
                    let rows = dims.first().copied().unwrap_or(1).max(1);
                    let per = cnt / rows;
                    let scale: Vec<f32> = (0..rows).map(|i| f32::from_le_bytes(bytes[p + 4 * i..p + 4 * i + 4].try_into().unwrap())).collect();
                    p += 4 * rows;
                    let v = (0..cnt).map(|i| bytes[p + i] as i8 as f32 * scale[(i / per.max(1)).min(rows - 1)]).collect();
                    p += cnt;
                    v
                }
                k => panic!("weight file: storage {k}"),
            };
            map.insert(name, (dims, vals));
        }
        Weights(map)
    }

    fn get(&self, name: &str) -> Res<&(Vec<usize>, Vec<f32>)> {
        self.0.get(name).ok_or_else(|| format!("weight '{name}' is missing"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }

    /// Conv1d `<name>.weight` (out, in, kernel) and `<name>.bias` (absent: no bias).
    /// `pad` zeros on both sides.
    pub fn conv(&self, name: &str, x: &T, pad: usize, dilation: usize) -> Res<T> {
        let (dims, w) = self.get(&format!("{name}.weight"))?;
        let (co, ci, k) = (dims[0], dims[1], dims[2]);
        if ci != x.c {
            return Err(format!("{name}: {} input channels, expected {ci}", x.c));
        }
        let span = dilation * (k - 1) + 1;
        if x.l + 2 * pad < span {
            return Err(format!("{name}: input of {} samples is shorter than the kernel", x.l));
        }
        let lo = x.l + 2 * pad - span + 1;
        let mut o = T::new(co, lo);
        if let Ok((_, b)) = self.get(&format!("{name}.bias")) {
            for c in 0..co {
                o.d[c * lo..(c + 1) * lo].fill(b[c]);
            }
        }
        for c in 0..co {
            let out = &mut o.d[c * lo..(c + 1) * lo];
            for i in 0..ci {
                let xin = x.row(i);
                for j in 0..k {
                    let wv = w[(c * ci + i) * k + j];
                    // out[t] += wv * x[t + j * dilation - pad]
                    let off = j * dilation;
                    let t0 = pad.saturating_sub(off);
                    let t1 = (x.l + pad).saturating_sub(off).min(lo);
                    if t0 >= t1 {
                        continue;
                    }
                    let xs = &xin[t0 + off - pad..t1 + off - pad];
                    for (a, b) in out[t0..t1].iter_mut().zip(xs) {
                        *a += wv * b;
                    }
                }
            }
        }
        Ok(o)
    }

    /// Conv1d with 'same' padding for an odd kernel.
    pub fn conv_same(&self, name: &str, x: &T) -> Res<T> {
        let k = self.get(&format!("{name}.weight"))?.0[2];
        self.conv(name, x, k / 2, 1)
    }

    /// Linear `<name>.weight` (out, in), `<name>.bias`.
    pub fn linear(&self, name: &str, x: &[f32]) -> Res<Vec<f32>> {
        let (dims, w) = self.get(&format!("{name}.weight"))?;
        let (b, (no, ni)) = (&self.get(&format!("{name}.bias"))?.1, (dims[0], dims[1]));
        if ni != x.len() {
            return Err(format!("{name}: {} inputs, expected {ni}", x.len()));
        }
        Ok((0..no).map(|o| b[o] + w[o * ni..(o + 1) * ni].iter().zip(x).map(|(a, b)| a * b).sum::<f32>()).collect())
    }

    /// BatchNorm1d in evaluation mode (running statistics, eps 1e-5).
    pub fn bn(&self, name: &str, mut x: T) -> Res<T> {
        let g = &self.get(&format!("{name}.weight"))?.1;
        let b = &self.get(&format!("{name}.bias"))?.1;
        let m = &self.get(&format!("{name}.running_mean"))?.1;
        let v = &self.get(&format!("{name}.running_var"))?.1;
        let l = x.l;
        for c in 0..x.c {
            let s = (v[c] + 1e-5).sqrt();
            for a in &mut x.d[c * l..(c + 1) * l] {
                *a = (*a - m[c]) / s * g[c] + b[c];
            }
        }
        Ok(x)
    }

    pub fn bn_vec(&self, name: &str, x: &[f32]) -> Res<Vec<f32>> {
        Ok(self.bn(name, T { c: x.len(), l: 1, d: x.to_vec() })?.d)
    }

    /// BatchNorm1d in training mode: every channel normalised by its own mean and
    /// (biased) variance over the input.
    pub fn bn_batch(&self, name: &str, mut x: T) -> Res<T> {
        let g = &self.get(&format!("{name}.weight"))?.1;
        let b = &self.get(&format!("{name}.bias"))?.1;
        let l = x.l;
        for c in 0..x.c {
            let row = &mut x.d[c * l..(c + 1) * l];
            let m = row.iter().sum::<f32>() / l as f32;
            let v = row.iter().map(|a| (a - m) * (a - m)).sum::<f32>() / l as f32;
            let s = (v + 1e-5).sqrt();
            for a in row.iter_mut() {
                *a = (*a - m) / s * g[c] + b[c];
            }
        }
        Ok(x)
    }
}

pub fn relu_vec(mut x: Vec<f32>) -> Vec<f32> {
    for v in &mut x {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
    x
}

/// Index of the largest value (first on ties), as np.argmax.
pub fn argmax32(x: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..x.len() {
        if x[i] > x[best] {
            best = i;
        }
    }
    best
}
