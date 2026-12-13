//! Beats of an arterial pressure wave with the artefacts left out: what `abp_auc65` and `edi`
//! read their pressures from.
//!
//! A beat runs from one diastolic trough to the next (`dsp::detect_peaks`). It is clean when
//! - its values are those of a pressure (the criteria of the hypotension and EDI studies):
//!   MAP 20-200, systolic 10-300, diastolic 10-200 mmHg, pulse pressure at least 10 mmHg,
//!   and a rate of 30-200 /min;
//! - it is not near a flush or a blood sample: no sample above 250 mmHg and no flat stretch
//!   (2 s within 2 mmHg: a closed stopcock, a disconnected or zeroed line) within 10 s;
//! - its MAP is within 40 % of the median of the 10 beats around it (a single beat that
//!   jumps is motion or a tap on the line, not the circulation).
//! A stretch without samples (no wave) has no beats at all.

use crate::dsp::*;

#[derive(Debug, Clone, Copy)]
pub struct Beat {
    /// start (the trough before it) and length, s from the start of the wave
    pub t: f64,
    pub dur: f64,
    pub sbp: f64,
    pub dbp: f64,
    pub map: f64,
}

impl Beat {
    pub fn pp(&self) -> f64 {
        self.sbp - self.dbp
    }
    pub fn hr(&self) -> f64 {
        60.0 / self.dur
    }
}

const GUARD_S: f64 = 10.0;
const FLUSH_MMHG: f64 = 250.0;
const FLAT_S: f64 = 2.0;
const FLAT_MMHG: f64 = 2.0;

/// The clean beats of `vals` (mmHg, NaN for no sample) that start at or after `from` s.
pub fn clean_beats(vals: &[f64], srate: f64, from: f64) -> Vec<Beat> {
    if !(srate > 0.0) || vals.is_empty() {
        return vec![];
    }
    // times (s) near which nothing is clean: flushes / samples and flat stretches
    let mut bad: Vec<f64> = vec![];
    for (i, v) in vals.iter().enumerate() {
        if *v > FLUSH_MMHG {
            bad.push(i as f64 / srate);
        }
    }
    let w = (FLAT_S * srate).round().max(2.0) as usize;
    let mut i = 0;
    while i + w <= vals.len() {
        let seg = &vals[i..i + w];
        if seg.iter().all(|v| v.is_finite()) {
            let (lo, hi) = seg.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
            if hi - lo < FLAT_MMHG {
                bad.push((i + w / 2) as f64 / srate);
            }
        }
        i += w / 2;
    }
    bad.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let near_bad = |a: f64, b: f64| {
        let k = bad.partition_point(|&t| t < a - GUARD_S);
        k < bad.len() && bad[k] <= b + GUARD_S
    };

    // beats of each stretch of samples long enough to find them in
    let mut beats: Vec<Beat> = vec![];
    let mut s = 0;
    while s < vals.len() {
        if !vals[s].is_finite() {
            s += 1;
            continue;
        }
        let mut e = s;
        while e < vals.len() && vals[e].is_finite() {
            e += 1;
        }
        if (e - s) as f64 >= 6.0 * srate {
            beats.extend(stretch_beats(&vals[s..e], srate, s));
        }
        s = e;
    }

    let ok = |b: &Beat| {
        (20.0..=200.0).contains(&b.map)
            && (10.0..=300.0).contains(&b.sbp)
            && (10.0..=200.0).contains(&b.dbp)
            && b.pp() >= 10.0
            && (0.3..=2.0).contains(&b.dur)
    };
    let plausible: Vec<Beat> = beats.into_iter().filter(|b| ok(b) && !near_bad(b.t, b.t + b.dur)).collect();
    let maps: Vec<f64> = plausible.iter().map(|b| b.map).collect();
    plausible
        .iter()
        .enumerate()
        .filter(|(k, b)| {
            let lo = k.saturating_sub(5);
            let hi = (k + 6).min(maps.len());
            let around: Vec<f64> = maps[lo..hi].iter().enumerate().filter(|(j, _)| lo + j != *k).map(|(_, m)| *m).collect();
            b.t >= from && (around.len() < 4 || (b.map - median(&around)).abs() <= 0.4 * median(&around))
        })
        .map(|(_, b)| *b)
        .collect()
}

/// Beats of one stretch without missing samples; `off` is its first sample in the wave.
/// A beat starts at its onset: the lowest point in the 0.3 s before a systolic upstroke, an
/// upstroke being a peak of the slope above 40 % of the 98th percentile of the slopes of its
/// 10 s (the smaller slope after the dicrotic notch stays below it), 0.3 s at least apart.
fn stretch_beats(x: &[f64], srate: f64, off: usize) -> Vec<Beat> {
    let n = x.len();
    let Ok((b, a)) = butter_low(3, (12.0 / (srate / 2.0)).min(0.9)) else { return vec![] };
    let Ok(xs) = filtfilt(&b, &a, x) else { return vec![] };
    let d: Vec<f64> = (0..n).map(|i| if i == 0 { 0.0 } else { xs[i] - xs[i - 1] }).collect();
    let blk = ((10.0 * srate) as usize).max(1);
    let nb = n.div_ceil(blk);
    let p: Vec<f64> = (0..nb).map(|i| percentile(&d[i * blk..((i + 1) * blk).min(n)], 98.0)).collect();
    let p = median_filter_nearest(&p, 3);
    let thr: Vec<f64> = (0..n).map(|i| (0.4 * p[i / blk]).max(1e-3)).collect();
    let ups = find_peaks_height_distance(&d, &thr, (0.3 * srate) as usize);
    let back = (0.3 * srate) as usize;
    let onsets: Vec<usize> = ups
        .iter()
        .map(|&u| {
            let lo = u.saturating_sub(back);
            (lo..=u).fold(lo, |m, i| if xs[i] < xs[m] { i } else { m })
        })
        .collect();
    let mut out = Vec::with_capacity(onsets.len());
    for w in onsets.windows(2) {
        let (a, b) = (w[0], w[1]);
        if b <= a + 1 {
            continue;
        }
        let seg = &x[a..b];
        let sbp = seg.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let dbp = x[a].min(x[b]);
        out.push(Beat { t: (off + a) as f64 / srate, dur: (b - a) as f64 / srate, sbp, dbp, map: mean(seg) });
    }
    out
}

/// Seconds of the beats and their length-weighted mean of `f`.
pub fn weighted(beats: &[Beat], f: impl Fn(&Beat) -> f64) -> (f64, f64) {
    let secs: f64 = beats.iter().map(|b| b.dur).sum();
    let m = if secs > 0.0 { beats.iter().map(|b| f(b) * b.dur).sum::<f64>() / secs } else { f64::NAN };
    (secs, m)
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// An arterial wave: `map` mean, pulse pressure `pp`, 75 /min.
    pub fn art(secs: f64, srate: f64, map: impl Fn(f64) -> f64, pp: f64) -> Vec<f64> {
        (0..(secs * srate) as usize)
            .map(|i| {
                let t = i as f64 / srate;
                let ph = (t * 1.25).fract();
                // a fast upstroke and a slow fall, mean 0 over a beat
                let shape = if ph < 0.15 { (ph / 0.15 * std::f64::consts::FRAC_PI_2).sin() } else { 1.0 - (ph - 0.15) / 0.85 };
                map(t) + pp * (shape - 0.5205)
            })
            .collect()
    }

    #[test]
    fn clean_wave_gives_its_pressures() {
        let x = art(60.0, 100.0, |_| 80.0, 40.0);
        let b = clean_beats(&x, 100.0, 0.0);
        assert!(b.len() > 65, "{} beats", b.len());
        let (secs, map) = weighted(&b, |b| b.map);
        assert!(secs > 50.0 && (map - 80.0).abs() < 3.0, "{secs} s, MAP {map}");
        assert!(b.iter().all(|b| (b.pp() - 40.0).abs() < 4.0 && (b.hr() - 75.0).abs() < 3.0));
    }

    #[test]
    fn sample_and_flush_are_left_out() {
        let mut x = art(60.0, 100.0, |_| 80.0, 40.0);
        // 20-28 s: stopcock closed (flat near 5 mmHg), then a flush at 300 mmHg
        for (i, v) in x.iter_mut().enumerate() {
            let t = i as f64 / 100.0;
            if (20.0..28.0).contains(&t) {
                *v = 5.0;
            } else if (28.0..30.0).contains(&t) {
                *v = 300.0;
            }
        }
        let b = clean_beats(&x, 100.0, 0.0);
        assert!(b.iter().all(|b| b.t + b.dur < 10.5 || b.t > 39.5), "{:?}", b.iter().map(|b| b.t).collect::<Vec<_>>());
        assert!(b.iter().all(|b| b.map > 70.0));
    }

    #[test]
    fn damped_or_disconnected_is_left_out() {
        // pulse pressure 5 mmHg: damped; no wave at all: nothing
        assert!(clean_beats(&art(60.0, 100.0, |_| 50.0, 5.0), 100.0, 0.0).is_empty());
        assert!(clean_beats(&vec![f64::NAN; 6000], 100.0, 0.0).is_empty());
    }
}
