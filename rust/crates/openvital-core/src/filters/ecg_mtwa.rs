//! Microvolt T-wave alternans by the spectral method (port of `ecg_mtwa.py`).

use crate::dsp::*;
use crate::out::*;
use crate::qrs::detect_qrs;

pub fn run(vals: &[f64], srate_in: f64, overlap: f64) -> Res<Out> {
    let data = interp_undefined(vals);
    let ecg_500 = if srate_in != 500.0 { resample(&data, (data.len() as f64 / srate_in * 500.0).ceil() as usize) } else { data };
    let srate = 500.0;
    let ecg_filt = remove_wander_spline(&band_pass(&ecg_500, srate, 0.01, 100.0)?, srate)?;

    // R peaks after the overlap
    let r_list: Vec<usize> = detect_qrs(&ecg_filt, srate)?.into_iter().filter(|&r| overlap <= r as f64 / srate).collect();
    let rpeaks: Trk = r_list.iter().map(|&r| (N::F(r as f64 / srate), N::I(1))).collect();

    let (segbeats, segsteps) = (128usize, 32usize);
    let idx_r = (0.25 * srate) as usize; // 125
    let beat_len = (0.6 * srate) as usize; // 300
    let pq_width = (0.008 * srate) as usize; // 4
    let (mut twav, mut twar): (Trk, Trk) = (vec![], vec![]);
    let mut avg_out = vec![0.0; ecg_500.len()];

    let mut seg_start = 0;
    while seg_start + segbeats < r_list.len() {
        let seg = &r_list[seg_start..seg_start + segbeats];
        seg_start += segsteps;

        // heart rate (bpm) may not vary by more than 20 within the segment
        let hrs: Vec<f64> = seg.windows(2).map(|w| 60.0 * srate / (w[1] - w[0]) as f64).collect();
        let (hmin, hmax) = (hrs.iter().cloned().fold(f64::INFINITY, f64::min), hrs.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
        if hmax - hmin > 20.0 {
            continue;
        }

        // -250 to +350 ms around every R peak
        let mut beats: Vec<Vec<f64>> = Vec::with_capacity(segbeats);
        for &r in seg {
            if r < idx_r || r - idx_r + beat_len > ecg_filt.len() {
                return Err("beat window outside the signal".into());
            }
            beats.push(ecg_filt[r - idx_r..r - idx_r + beat_len].to_vec());
        }
        let average = |beats: &[Vec<f64>]| -> Vec<f64> {
            // np.mean(axis=0): a plain running sum over the beats
            (0..beat_len).map(|j| beats.iter().fold(0.0, |acc, b| acc + b[j]) / beats.len() as f64).collect()
        };
        let mut avg_beat = average(&beats);

        // baseline: the quietest stretch before the R peak; QRS limits at 5 % of the R height
        let idx_start = idx_r - (0.15 * srate) as usize;
        let idx_end = idx_r + (0.1 * srate) as usize;
        let mut idx_base = min_idx(&avg_beat, idx_start as i64, idx_r as i64)?;
        let mut min_std = 999999.0;
        let w = (0.03 * srate) as usize;
        for j in idx_base - w..idx_base + w {
            let s = std(&avg_beat[j.saturating_sub(pq_width)..(j + pq_width).min(beat_len)]);
            if s < min_std {
                idx_base = j;
                min_std = s;
            }
        }
        let min_left = mean(&avg_beat[idx_base - pq_width..idx_base + pq_width]);
        let min_right = avg_beat[idx_r..idx_end].iter().cloned().fold(f64::INFINITY, f64::min);
        let th_left = min_left + 0.05 * (avg_beat[idx_r] - min_left);
        let th_right = min_right + 0.05 * (avg_beat[idx_r] - min_right);
        let span = (0.1 * srate) as usize;
        let mut qrs_start = idx_r - (0.05 * srate) as usize;
        let mut qrs_end = idx_r + (0.05 * srate) as usize;
        for j in (idx_r - span + 1..=idx_r).rev() {
            if avg_beat[j] < th_left {
                qrs_start = j;
                break;
            }
        }
        for j in idx_r..idx_r + span {
            if avg_beat[j] < th_right {
                qrs_end = j;
                break;
            }
        }

        // align every beat to the average by the lag of the best QRS correlation
        let ow = (0.01 * srate) as i64; // 5
        let template = &avg_beat[qrs_start..qrs_end.max(qrs_start)];
        let mut shifted: Vec<Vec<f64>> = Vec::with_capacity(segbeats);
        for beat in &beats {
            let (mut best, mut maxce) = (-ow, -999999.0);
            for off in -ow..=ow {
                let a = (qrs_start as i64 + off) as usize;
                let b = ((qrs_end as i64 + off) as usize).max(a);
                let ce = corrcoef(template, &beat[a..b]);
                if maxce < ce {
                    best = off;
                    maxce = ce;
                }
            }
            let mut nb = vec![0.0; beat_len];
            if best < 0 {
                let k = (-best) as usize;
                nb[k..].copy_from_slice(&beat[..beat_len - k]);
            } else {
                let k = best as usize;
                nb[..beat_len - k].copy_from_slice(&beat[k..]);
            }
            shifted.push(nb);
        }
        let mut beats = shifted;
        avg_beat = average(&beats);

        // ectopic beats are replaced by the average; too many: skip the segment
        let mut nreplaced = 0;
        for b in beats.iter_mut() {
            if corrcoef(&avg_beat, b) < 0.95 {
                nreplaced += 1;
                *b = avg_beat.clone();
            }
        }
        if nreplaced as f64 > 0.1 * segbeats as f64 {
            continue;
        }
        for b in beats.iter_mut() {
            let level = b[idx_r];
            b.iter_mut().for_each(|v| *v -= level);
        }

        // power spectrum (mV^2) of the beat series at every sample after the R peak,
        // averaged over 100-250 ms; alternans is the power at 0.5 cycles/beat
        let (st_start, st_end) = ((0.1 * srate) as usize, (0.25 * srate) as usize);
        let mut avg_spect = vec![0.0; segbeats];
        let mut rows: Vec<Vec<f64>> = Vec::with_capacity(st_end - st_start);
        for k in st_start..st_end {
            let series: Vec<f64> = beats.iter().map(|b| b[idx_r + k]).collect();
            rows.push(fft(&series).iter().map(|c| c.norm().powi(2) / (segbeats * segbeats) as f64).collect());
        }
        for (f, a) in avg_spect.iter_mut().enumerate() {
            *a = rows.iter().fold(0.0, |acc, r| acc + r[f]) / rows.len() as f64;
        }
        let avg_alt = avg_spect[segbeats / 2];
        let noise = &avg_spect[(0.44 * segbeats as f64) as usize..(0.49 * segbeats as f64) as usize];
        let (noise_avg, noise_std) = (mean(noise), std(noise));

        let last = seg[segbeats - 1];
        for (j, v) in avg_beat.iter().enumerate() {
            if avg_out.len() > last + j {
                avg_out[last + j] = *v;
            }
        }
        let dt = N::F(last as f64 / srate);
        let mut ratio = 0.0;
        if avg_alt > noise_avg {
            twav.push((dt.clone(), N::F(1000.0 * (avg_alt - noise_avg).sqrt())));
            ratio = if noise_std > 0.0 { (avg_alt - noise_avg) / noise_std } else { 0.0 };
        }
        twar.push((dt, if ratio == 0.0 { N::I(0) } else { N::F(ratio) }));
    }

    Ok(Out::Mixed(vec![
        Track::Wave { srate: N::I(500), vals: ecg_filt },
        Track::Wave { srate: N::I(500), vals: avg_out },
        Track::Recs(rpeaks),
        Track::Recs(twav),
        Track::Recs(twar),
    ]))
}
