//! Surgical Pleth Index (port of `pleth_spi.py`).

use crate::dsp::*;
use crate::out::*;

/// Running histogram of one bed's values. Python keeps two of these as module globals.
#[derive(Clone, Debug)]
pub struct Histogram {
    minval: f64,
    maxval: f64,
    bins: Vec<i64>,
    total: i64,
}

impl Histogram {
    pub fn new(minval: f64, maxval: f64, resolution: usize) -> Self {
        Histogram { minval, maxval, bins: vec![0; resolution], total: 0 }
    }

    fn getbin(&self, v: f64) -> Res<i64> {
        if v < self.minval {
            return Ok(0);
        }
        if v > self.maxval {
            return Ok(self.bins.len() as i64 - 1);
        }
        if v.is_nan() {
            return Err("cannot convert float NaN to integer".into());
        }
        let bin = ((v - self.minval) / (self.maxval - self.minval) * self.bins.len() as f64) as i64;
        Ok(bin.min(self.bins.len() as i64 - 1))
    }

    fn learn(&mut self, v: f64) -> Res<()> {
        let bin = self.getbin(v)? as usize;
        *self.bins.get_mut(bin).ok_or("list index out of range")? += 1;
        self.total += 1;
        Ok(())
    }

    fn percentile(&self, v: f64) -> Res<f64> {
        if self.total == 0 {
            return Ok(0.0);
        }
        let bin = self.getbin(v)? as usize;
        if bin > self.bins.len() {
            return Err("list index out of range".into());
        }
        let cnt: i64 = self.bins[..bin].iter().sum();
        Ok(cnt as f64 / self.total as f64 * 100.0)
    }
}

#[derive(Clone, Debug)]
pub struct State {
    pub ppga: Histogram,
    pub hbi: Histogram,
}

impl Default for State {
    fn default() -> Self {
        State { ppga: Histogram::new(0.0, 100.0, 1000), hbi: Histogram::new(240.0, 2000.0, 1000) }
    }
}

pub fn run(vals: &[f64], srate: f64, st: &mut State) -> Res<Out> {
    let data = interp_undefined(vals);
    let (minlist, maxlist) = detect_peaks(&data, srate)?;
    let beat: Trk = maxlist.iter().map(|&i| (N::F(i as f64 / srate), N::I(1))).collect();
    let mut trks: Vec<Trk> = vec![beat, vec![], vec![], vec![], vec![], vec![]];
    for i in 0..maxlist.len().saturating_sub(1) {
        let dt = maxlist[i + 1] as f64 / srate;
        let hbi = (maxlist[i + 1] as f64 - maxlist[i] as f64) / srate * 1000.0;
        let ppga = data[maxlist[i + 1]] - data[minlist[i]];
        let hbi_perc = st.hbi.percentile(hbi)? * 0.7 + norm_cdf(hbi, 700.0, 100.0) * 30.0;
        let ppga_perc = st.ppga.percentile(ppga)? * 0.7 + norm_cdf(ppga, 1.0, 0.2) * 30.0;
        let spi = 100.0 - (0.7 * ppga_perc + 0.3 * hbi_perc);
        for (k, v) in [ppga, hbi, ppga_perc, hbi_perc, spi].into_iter().enumerate() {
            trks[k + 1].push((N::F(dt), N::F(v)));
        }
        st.hbi.learn(hbi)?;
        st.ppga.learn(ppga)?;
    }
    Ok(Out::Tracks(trks))
}
