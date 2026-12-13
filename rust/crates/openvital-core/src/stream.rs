//! Filters on a bed's packet stream: Vital Recorder packets in, the filters' outputs as packets out.
//!
//! `BedStream` is one bed. It is given the bed's packets as they arrive (track info and records,
//! e.g. the payload of VRN frames) and returns the packets to add to the same stream: the track
//! info of the filters' outputs and their records. No JSON, no windowing by the caller, and the
//! state a filter carries from call to call lives here, with the bed.
//!
//! Time is the stream's: a filter runs on [start, start + interval) once records later than its
//! end (+ `lag`) have been seen, then moves on by interval - overlap. The first window starts at
//! the first record. Windows are cut and input tracks are found as Vital Recorder does
//! (DISPLAY::get_filt_input / put_filt_output; rs/vrgui/src/filt.rs).

use crate::api::{self, Session};
use crate::dsp::Res;
use crate::vital::{self, Trk};
use serde_json::{json, Map, Value};
use std::collections::VecDeque;

pub struct Config {
    /// Track id of the first output of the first filter; each filter has 16 ids.
    pub tid_base: u16,
    /// Device the output tracks belong to. 0 = none; else a DEV packet named `dev_name` is
    /// sent before the first track.
    pub did: u32,
    pub dev_name: String,
    /// Seconds a window waits after its end for records that arrive late or out of order.
    pub lag: f64,
}

impl Default for Config {
    fn default() -> Self {
        Config { tid_base: 60001, did: 0, dev_name: "openvital".into(), lag: 1.0 }
    }
}

struct Io {
    typ: u8,
    name: String,
    unit: String,
    min: f32,
    max: f32,
    /// an input the filter can do without ("optional": true in filters.json)
    optional: bool,
}

struct Filt {
    modname: String,
    interval: f64,
    overlap: f64,
    inputs: Vec<Io>,
    outputs: Vec<Io>,
    session: Session,
    /// the request's "options" (e.g. abp_ppv's method)
    options: Value,
    start: f64,
    /// what the last window said
    msg: String,
}

enum Data {
    Wav(VecDeque<(f64, Vec<f32>)>),
    Num(VecDeque<(f64, f64)>),
    Str(VecDeque<(f64, String)>),
}

struct Track {
    trk: Trk,
    data: Data,
}

/// Can a BedStream run `modname`? (also with the old `filters.` prefix)
pub fn is_filter(modname: &str) -> bool {
    api::builtin(modname).is_some()
}

pub struct BedStream {
    cfg: Config,
    filts: Vec<Filt>,
    /// in the order the tracks appeared
    tracks: Vec<Track>,
    first: f64,
    now: f64,
    keep: f64,
    dev_sent: bool,
}

fn rec_type(kind: &str) -> Option<u8> {
    match kind {
        "wav" => Some(vital::TYPE_WAV),
        "num" => Some(vital::TYPE_NUM),
        "str" => Some(vital::TYPE_STR),
        _ => None,
    }
}

/// How well a track fits an input name: 0 the name itself, 1 a name like it, 2 its monitor type.
fn fit(t: &Trk, want: &str) -> Option<u8> {
    let has = |s: &str| t.name.contains(s);
    if t.name == want {
        return Some(0);
    }
    let like = match want {
        "EEG" => has("EEG"),
        "ECG" => has("ECG"),
        "ART" | "ABP" => has("ART") || has("ABP"),
        "ART_MBP" | "ABP_MBP" => (has("ART") || has("ABP")) && has("MBP"),
        "NIBP_MBP" => has("NIBP") && (has("MBP") || has("MEAN")),
        "NIBP_SBP" => has("NIBP") && (has("SBP") || has("SYS")),
        "NIBP_DBP" => has("NIBP") && (has("DBP") || has("DIA")),
        "SPO2" => has("SPO2") || has("PLETH_SAT") || has("SAT_O2"),
        "HR" => t.name == "PR" || t.name.ends_with("_HR") && !has("PLETH") || t.name.ends_with("/HR"),
        "HB" => t.name == "HGB" || t.name.ends_with("/HB") || t.name.ends_with("_HB") || has("HGB") || has("SPHB"),
        _ => false,
    };
    if like {
        return Some(1);
    }
    let mons: &[u8] = match want {
        "ECG" => &[vital::MON_ECG_WAV],
        "EEG" => &[vital::MON_EEG_WAV],
        "ART" | "ABP" => &[vital::MON_IABP_WAV],
        "ART_MBP" | "ABP_MBP" => &[vital::MON_IABP_MBP],
        "NIBP_MBP" => &[vital::MON_NIBP_MBP],
        "NIBP_SBP" => &[vital::MON_NIBP_SBP],
        "NIBP_DBP" => &[vital::MON_NIBP_DBP],
        "SPO2" => &[vital::MON_PLETH_SPO2],
        "HR" => &[vital::MON_ECG_HR, vital::MON_PLETH_HR],
        w if w.contains("SCO2") => &[vital::MON_STO2_R, vital::MON_STO2_L],
        _ => &[],
    };
    (t.mon_type != 0 && mons.contains(&t.mon_type)).then_some(2)
}

impl BedStream {
    /// A bed with the given built-in filters (module names, e.g. "sv_dlapco").
    pub fn new(modnames: &[&str], cfg: Config) -> Res<Self> {
        let filters: Vec<(&str, Value)> = modnames.iter().map(|m| (*m, json!({}))).collect();
        Self::with_options(&filters, cfg)
    }

    /// As `new`, with each filter's options (a JSON object, as the HTTP request's "options").
    pub fn with_options(filters: &[(&str, Value)], cfg: Config) -> Res<Self> {
        let list: Vec<Value> = serde_json::from_str(api::FILTER_LIST).map_err(|e| e.to_string())?;
        let ios = |o: &Value, k: &str| -> Vec<Io> {
            let it = o[k].as_array().into_iter().flatten();
            it.filter_map(|p| {
                Some(Io {
                    typ: rec_type(p["type"].as_str()?)?,
                    name: p["name"].as_str().unwrap_or("").to_string(),
                    unit: p["unit"].as_str().unwrap_or("").to_string(),
                    min: p["min"].as_f64().unwrap_or(0.0) as f32,
                    max: p["max"].as_f64().unwrap_or(0.0) as f32,
                    optional: p["optional"].as_bool().unwrap_or(false),
                })
            })
            .take(16)
            .collect()
        };
        let mut filts = Vec::new();
        for (m, options) in filters {
            let m = &api::builtin(m).ok_or_else(|| format!("no built-in filter named '{m}'"))?;
            if !options.is_object() {
                return Err(format!("filter '{m}': options must be an object"));
            }
            let o = list.iter().find(|o| o["modname"] == *m).ok_or_else(|| format!("no built-in filter named '{m}'"))?;
            let (interval, overlap) = (o["interval"].as_f64().unwrap_or(10.0), o["overlap"].as_f64().unwrap_or(0.0));
            if !(interval > 0.0) || overlap >= interval {
                return Err(format!("filter '{m}': interval {interval}, overlap {overlap}"));
            }
            let session = api::new_session(m).ok_or_else(|| format!("no built-in filter named '{m}'"))?;
            filts.push(Filt { modname: m.to_string(), interval, overlap, inputs: ios(o, "inputs"), outputs: ios(o, "outputs"), session, options: options.clone(), start: 0.0, msg: String::new() });
        }
        let keep = filts.iter().map(|f| f.interval).fold(0.0, f64::max) + 15.0 + cfg.lag;
        Ok(BedStream { cfg, filts, tracks: Vec::new(), first: 0.0, now: 0.0, keep, dev_sent: false })
    }

    /// (filter, what its last window said), for a status page.
    pub fn messages(&self) -> Vec<(&str, &str)> {
        self.filts.iter().map(|f| (f.modname.as_str(), f.msg.as_str())).collect()
    }

    fn wanted(&self, t: &Trk) -> bool {
        let name = t.name.to_uppercase();
        let t = Trk { name, ..t.clone() };
        self.filts.iter().flat_map(|f| &f.inputs).any(|i| i.typ == t.rec_type && fit(&t, &i.name.to_uppercase()).is_some())
    }

    /// The stream starts again (a time far from the last one): nothing of before is used.
    fn restart(&mut self) {
        for t in &mut self.tracks {
            match &mut t.data {
                Data::Wav(q) => q.clear(),
                Data::Num(q) => q.clear(),
                Data::Str(q) => q.clear(),
            }
        }
        for f in &mut self.filts {
            f.start = 0.0;
            if let Some(s) = api::new_session(&f.modname) {
                f.session = s;
            }
        }
        self.first = 0.0;
        self.now = 0.0;
    }

    /// Takes packets of the bed (any number, as they arrived) and returns the packets to add
    /// to its stream, empty when no filter had a window to compute. Packets that are not
    /// track info or records, and tracks no filter reads, are skipped.
    pub fn push(&mut self, packets: &[u8]) -> Res<Vec<u8>> {
        for (typ, body) in vital::split(packets)? {
            match typ {
                vital::PKT_TRK => {
                    let Some(trk) = vital::parse_trk(body) else { continue };
                    if !self.wanted(&trk) {
                        self.tracks.retain(|t| t.trk.tid != trk.tid); // the id now names a track nobody reads
                        continue;
                    }
                    let data = || match trk.rec_type {
                        vital::TYPE_WAV => Data::Wav(VecDeque::new()),
                        vital::TYPE_NUM => Data::Num(VecDeque::new()),
                        _ => Data::Str(VecDeque::new()),
                    };
                    match self.tracks.iter_mut().find(|t| t.trk.tid == trk.tid) {
                        // the same id with another kind of data: what was kept does not fit it
                        Some(t) if t.trk.rec_type != trk.rec_type || t.trk.srate != trk.srate => *t = Track { data: data(), trk },
                        Some(t) => t.trk = trk,
                        None => self.tracks.push(Track { data: data(), trk }),
                    }
                }
                vital::PKT_REC => {
                    let Some(rec) = vital::parse_rec(body) else { continue };
                    if self.now > 0.0 && (rec.dt - self.now).abs() > 3600.0 {
                        self.restart();
                    }
                    let mut end = rec.dt;
                    if let Some(t) = self.tracks.iter_mut().find(|t| t.trk.tid == rec.tid) {
                        match &mut t.data {
                            Data::Wav(q) => {
                                let v = vital::samples(&t.trk, rec.data);
                                end += v.len() as f64 / t.trk.srate as f64;
                                let at = q.partition_point(|r| r.0 <= rec.dt);
                                q.insert(at, (rec.dt, v));
                            }
                            Data::Num(q) => {
                                let at = q.partition_point(|r| r.0 <= rec.dt);
                                q.insert(at, (rec.dt, vital::num_value(&t.trk, rec.data)));
                            }
                            Data::Str(q) => {
                                let at = q.partition_point(|r| r.0 <= rec.dt);
                                q.insert(at, (rec.dt, vital::str_value(rec.data)));
                            }
                        }
                    }
                    if self.first == 0.0 {
                        self.first = rec.dt;
                    }
                    self.now = self.now.max(end);
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        for k in 0..self.filts.len() {
            if self.first == 0.0 {
                break;
            }
            if self.filts[k].start == 0.0 {
                self.filts[k].start = self.first;
            }
            // windows that end before the oldest record there is (the stream began with a
            // record much older than the rest) have nothing to read and are not run
            let oldest = self.tracks.iter().filter_map(|t| match &t.data {
                Data::Wav(q) => q.front().map(|r| r.0),
                Data::Num(q) => q.front().map(|r| r.0),
                Data::Str(q) => q.front().map(|r| r.0),
            });
            let oldest = oldest.fold(f64::INFINITY, f64::min);
            if oldest.is_finite() && self.filts[k].start + self.filts[k].interval < oldest {
                self.filts[k].start = oldest;
            }
            while self.now >= self.filts[k].start + self.filts[k].interval + self.cfg.lag && self.ready(k, self.filts[k].start + self.filts[k].interval) {
                let (t0, t1) = (self.filts[k].start, self.filts[k].start + self.filts[k].interval);
                self.filts[k].start = t1 - self.filts[k].overlap;
                self.window(k, t0, t1, &mut out);
            }
        }
        // what no window can reach any more
        let floor = self.filts.iter().map(|f| f.start).fold(self.now, f64::min) - 10.0;
        let floor = floor.max(self.now - self.keep - 10.0);
        for t in &mut self.tracks {
            match &mut t.data {
                Data::Wav(q) => {
                    let n = q.partition_point(|r| r.0 + r.1.len() as f64 / t.trk.srate as f64 <= floor);
                    q.drain(..n);
                }
                Data::Num(q) => {
                    let n = q.partition_point(|r| r.0 < floor);
                    q.drain(..n);
                }
                Data::Str(q) => {
                    let n = q.partition_point(|r| r.0 < floor);
                    q.drain(..n);
                }
            }
        }
        Ok(out)
    }

    /// Have the waves filter `k` reads come as far as `t1`? A device's wave can be seconds
    /// behind the bed's other tracks: a window run before it is there ends in missing samples,
    /// and a filter that goes on from call to call (ecg_qrs_detector) then finds its overlap
    /// changed at the next call and starts again every time. A wave that stays away is waited
    /// for `WAVE_WAIT` seconds.
    fn ready(&self, k: usize, t1: f64) -> bool {
        const WAVE_WAIT: f64 = 10.0;
        if self.now >= t1 + WAVE_WAIT {
            return true;
        }
        self.filts[k].inputs.iter().filter(|i| i.typ == vital::TYPE_WAV).all(|inp| {
            let want = inp.name.to_uppercase();
            let found = self.tracks.iter().filter(|t| t.trk.rec_type == inp.typ).filter_map(|t| fit(&Trk { name: t.trk.name.to_uppercase(), ..t.trk.clone() }, &want).map(|r| (r, t))).min_by_key(|(r, _)| *r);
            match found {
                // half a sample short is there
                Some((_, Track { trk, data: Data::Wav(q) })) => q.back().is_some_and(|r| r.0 + (r.1.len() as f64 + 0.5) / trk.srate as f64 >= t1),
                _ => true, // no such track: the window says so
            }
        })
    }

    /// One window of filter `k`: its inputs, the call, its outputs appended to `out`.
    fn window(&mut self, k: usize, t0: f64, t1: f64, out: &mut Vec<u8>) {
        let Some(inputs) = self.inputs(k, t0, t1) else {
            self.filts[k].msg = "No input tracks".into();
            return;
        };
        let f = &mut self.filts[k];
        let post = json!({ "interval": f.interval, "overlap": f.overlap, "invokeid": 0, "inputs": inputs, "options": f.options });
        let (modname, session) = (&f.modname, &mut f.session);
        let ret = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| api::invoke(modname, session, &post)));
        let text = match ret {
            Ok(Ok(t)) => t,
            Ok(Err(e)) => {
                f.msg = format!("The filter failed: {e}");
                return;
            }
            Err(_) => {
                f.msg = "The filter failed.".into();
                if let Some(s) = api::new_session(&f.modname) {
                    f.session = s; // its state may be half written
                }
                return;
            }
        };
        let Ok(Value::Array(vals)) = serde_json::from_str::<Value>(&text) else {
            f.msg = "No return value".into();
            return;
        };
        f.msg = "Done".into();
        if self.cfg.did != 0 && !self.dev_sent {
            vital::put_dev(out, self.cfg.did, "openvital", &self.cfg.dev_name);
            self.dev_sent = true;
        }
        let f = &self.filts[k];
        let mut recs = Vec::new();
        for (i, (o, val)) in f.outputs.iter().zip(vals.iter()).enumerate() {
            let before = recs.len();
            let tid = self.cfg.tid_base.wrapping_add((k * 16 + i) as u16);
            let mut trk = Trk {
                tid,
                rec_type: o.typ,
                fmt: vital::FMT_FLOAT,
                name: o.name.clone(),
                unit: o.unit.clone(),
                min_disp: o.min,
                max_disp: o.max,
                color: 0xff99_d9ea,
                srate: 0.0,
                gain: 1.0,
                offset: 0.0,
                mon_type: vital::mon_filt(k + 1, i + 1),
                did: self.cfg.did,
            };
            if o.typ == vital::TYPE_WAV {
                // the first `overlap` seconds were given by the window before
                let (Some(sr), Some(data)) = (val.get("srate").and_then(Value::as_f64).filter(|s| *s > 0.0), val.get("vals").and_then(Value::as_array)) else { continue };
                trk.srate = sr as f32;
                let skip = (f.overlap * sr).round() as usize;
                let len = (((t1 - t0) * sr).round() as usize).min(data.len()).saturating_sub(skip);
                if len == 0 {
                    continue;
                }
                let mut b = Vec::with_capacity(4 + len * 4);
                b.extend_from_slice(&(len as u32).to_le_bytes());
                for x in &data[skip..skip + len] {
                    b.extend_from_slice(&x.as_f64().map_or(f32::NAN, |v| v as f32).to_le_bytes());
                }
                vital::put_rec(&mut recs, t0 + skip as f64 / sr, tid, &b);
            } else {
                let Some(arr) = val.as_array() else { continue };
                for e in arr.iter().filter(|e| e.is_object()) {
                    let dt = t0 + e.get("dt").and_then(Value::as_f64).unwrap_or(0.0);
                    if dt < t0 - 0.001 || dt > t1 + 0.001 {
                        continue;
                    }
                    if o.typ == vital::TYPE_NUM {
                        let v = e.get("val").and_then(Value::as_f64).unwrap_or(0.0) as f32;
                        if v.is_finite() {
                            vital::put_rec(&mut recs, dt, tid, &v.to_le_bytes());
                        }
                    } else if let Some(s) = e.get("val").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                        let mut b = Vec::with_capacity(8 + s.len());
                        b.extend_from_slice(&0u32.to_le_bytes());
                        b.extend_from_slice(&(s.len() as u32).to_le_bytes());
                        b.extend_from_slice(s.as_bytes());
                        vital::put_rec(&mut recs, dt, tid, &b);
                    }
                }
            }
            // a track's info goes with its records: none for a window that gave it nothing
            if recs.len() > before {
                trk.encode_into(out);
            }
        }
        out.extend_from_slice(&recs);
    }

    /// The tracks filter `k` names between `t0` and `t1` as the filter's request. None = a track
    /// that is not optional is missing, or every track is.
    fn inputs(&self, k: usize, t0: f64, t1: f64) -> Option<Value> {
        let mut map = Map::new();
        let mut any_found = false;
        for inp in &self.filts[k].inputs {
            let want = inp.name.to_uppercase();
            // the name itself, then a name like it, then the kind of the track; the earliest track of the best fit
            let best = self
                .tracks
                .iter()
                .filter(|t| t.trk.rec_type == inp.typ)
                .filter_map(|t| fit(&Trk { name: t.trk.name.to_uppercase(), ..t.trk.clone() }, &want).map(|r| (r, t)))
                .min_by_key(|(r, _)| *r);
            let Some((_, found)) = best else {
                if !inp.optional {
                    return None;
                }
                // an optional input that is not there: an empty track of its kind
                let empty = if inp.typ == vital::TYPE_WAV { json!({ "srate": 1, "vals": [] }) } else { json!([]) };
                map.insert(inp.name.clone(), empty);
                continue;
            };
            any_found = true;
            let val = match &found.data {
                Data::Wav(q) => {
                    let sr = found.trk.srate as f64;
                    let n = ((t1 - t0) * sr).round() as usize;
                    let mut data = vec![f32::NAN; n];
                    let mut any = false;
                    for (dt, v) in q.iter().filter(|r| r.0 >= t0 - 10.0 && r.0 < t1) {
                        let first = ((dt - t0) * sr).round() as i64;
                        for (i, x) in v.iter().enumerate() {
                            let j = first + i as i64;
                            if j >= 0 && (j as usize) < n {
                                data[j as usize] = *x;
                                any = true;
                            }
                        }
                    }
                    // not an ECG and faster than 100 Hz: 100 Hz
                    let mut out_sr = sr;
                    if any && !found.trk.name.to_uppercase().starts_with("ECG") && sr > 100.0 {
                        out_sr = 100.0;
                        let m = ((t1 - t0) * out_sr).round() as usize;
                        let old = data;
                        data = (0..m)
                            .map(|j| {
                                let p = j as f64 * old.len() as f64 / m as f64;
                                let (i, fr) = (p.floor() as usize, (p - p.floor()) as f32);
                                let (a, b) = (old[i.min(old.len() - 1)], old[(i + 1).min(old.len() - 1)]);
                                if b.is_nan() || fr == 0.0 { a } else { a + (b - a) * fr }
                            })
                            .collect();
                    }
                    if any {
                        json!({ "srate": out_sr, "vals": data.iter().map(|x| x.is_finite().then_some(*x)).collect::<Vec<_>>() })
                    } else {
                        json!({ "srate": 1, "vals": [] })
                    }
                }
                Data::Num(q) => Value::Array(q.iter().filter(|r| r.0 >= t0 && r.0 < t1 && r.1.is_finite()).map(|r| json!({ "dt": r.0 - t0, "val": r.1 })).collect()),
                Data::Str(q) => Value::Array(q.iter().filter(|r| r.0 >= t0 && r.0 < t1 && !r.1.is_empty()).map(|r| json!({ "dt": r.0 - t0, "val": r.1 })).collect()),
            };
            map.insert(inp.name.clone(), val);
        }
        any_found.then_some(Value::Object(map))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An arterial wave: 72 beats/min, pulse pressure varying with 15 breaths/min.
    fn art(t: f64) -> f64 {
        let ph = (t * 1.2) % 1.0;
        let beat = (-((ph - 0.25) / 0.12).powi(2)).exp() + 0.35 * (-((ph - 0.6) / 0.15).powi(2)).exp();
        80.0 + 40.0 * (1.0 + 0.08 * (2.0 * std::f64::consts::PI * 0.25 * t).sin()) * beat
    }

    fn art_trk(tid: u16, name: &str) -> Trk {
        // 16-bit counts, 0.01 mmHg each, as a monitor sends them
        Trk { tid, rec_type: vital::TYPE_WAV, fmt: 5, name: name.into(), unit: "mmHg".into(), srate: 100.0, gain: 0.01, offset: 0.0, mon_type: vital::MON_IABP_WAV, did: 1, ..Default::default() }
    }

    /// One second of the wave from time `t` as a REC packet.
    fn art_rec(out: &mut Vec<u8>, tid: u16, t0: f64, sec: usize) {
        let mut b = (100u32).to_le_bytes().to_vec();
        for i in 0..100 {
            b.extend_from_slice(&((art(sec as f64 + i as f64 / 100.0) * 100.0).round() as i16).to_le_bytes());
        }
        vital::put_rec(out, t0 + sec as f64, tid, &b);
    }

    fn decode(out: &[u8]) -> (Vec<Trk>, Vec<(f64, u16, f32)>) {
        let (mut trks, mut recs) = (Vec::new(), Vec::new());
        for (typ, body) in vital::split(out).unwrap() {
            if typ == vital::PKT_TRK {
                trks.push(vital::parse_trk(body).unwrap());
            } else if typ == vital::PKT_REC {
                let r = vital::parse_rec(body).unwrap();
                recs.push((r.dt, r.tid, f32::from_le_bytes(r.data[..4].try_into().unwrap())));
            }
        }
        (trks, recs)
    }

    #[test]
    fn ppv_on_a_stream() {
        let t0 = 1_800_000_000.0;
        let mut bed = BedStream::new(&["abp_ppv"], Config::default()).unwrap();
        let mut frame = Vec::new();
        art_trk(7, "ART").encode_into(&mut frame);
        // a track nobody reads, and a packet of another type: skipped
        Trk { tid: 8, rec_type: vital::TYPE_NUM, fmt: 1, name: "HR".into(), ..Default::default() }.encode_into(&mut frame);
        vital::put_dev(&mut frame, 1, "Intellivue", "Intellivue");
        let mut got = Vec::new();
        for sec in 0..62 {
            art_rec(&mut frame, 7, t0, sec);
            vital::put_rec(&mut frame, t0 + sec as f64, 8, &72f32.to_le_bytes());
            let out = bed.push(&frame).unwrap();
            frame.clear();
            if !out.is_empty() {
                got.push((sec, decode(&out)));
            }
        }
        // interval 40, overlap 32, lag 1: windows end at 40, 48, 56 s and are computed one second later
        assert_eq!(got.iter().map(|g| g.0).collect::<Vec<_>>(), [40, 48, 56]);
        // the default method (Philips type) gives PPV only
        for (_, (trks, recs)) in &got {
            assert_eq!(trks.iter().map(|t| (t.tid, t.name.as_str(), t.mon_type)).collect::<Vec<_>>(), [(60001, "PPV", 52)]);
            assert_eq!(recs.len(), 1);
        }
        // the first window is what the filter gives for the same samples asked directly
        let vals: Vec<Option<f32>> = (0..4000).map(|i| Some((((art(i as f64 / 100.0) * 100.0).round() as i16) as f64 * 0.01) as f32)).collect();
        let post = json!({ "interval": 40.0, "overlap": 32.0, "invokeid": 0, "inputs": { "ART": { "srate": 100.0, "vals": vals } }, "options": {} });
        let mut sess = api::new_session("abp_ppv").unwrap();
        let direct: Value = serde_json::from_str(&api::invoke("abp_ppv", &mut sess, &post).unwrap()).unwrap();
        let (_, recs) = &got[0].1;
        assert_eq!(recs[0], (t0 + 40.0, 60001, direct[0][0]["val"].as_f64().unwrap() as f32));
        assert!(recs[0].2 > 10.0 && recs[0].2 < 22.0, "PPV {}", recs[0].2); // amplitude +-8 % is about 16 %
        assert_eq!(bed.messages(), [("abp_ppv", "Done")]);
        // the default is "Philips type": PPV only, an integer, near the same 16 %
        let v = direct[0][0]["val"].as_f64().unwrap();
        assert!(v == v.round(), "Philips type PPV {v}");
        assert_eq!(direct[0][0]["dt"].as_f64(), Some(40.0));
        assert!(direct[1].as_array().unwrap().is_empty() && direct[2].as_array().unwrap().is_empty());
        // method "Aboy": PPV, SPV and the respiratory rate (15 /min)
        let mut post = post;
        post["options"] = json!({ "method": "Aboy" });
        let mut sess = api::new_session("abp_ppv").unwrap();
        let p: Value = serde_json::from_str(&api::invoke("abp_ppv", &mut sess, &post).unwrap()).unwrap();
        let v = p[0][0]["val"].as_f64().unwrap();
        assert!(v > 10.0 && v < 22.0, "Aboy PPV {v}");
        assert!((p[2][0]["val"].as_f64().unwrap() - 15.0).abs() < 2.0 && p[1][0]["val"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn input_by_kind_two_filters_and_restart() {
        let t0 = 1_800_000_000.0;
        let cfg = Config { did: 9, ..Default::default() };
        let mut bed = BedStream::new(&["abp_ppv", "sv_dlapco"], cfg).unwrap();
        let mut frame = Vec::new();
        // named IBP1: found by its monitor type
        art_trk(3, "IBP1").encode_into(&mut frame);
        let mut outs = Vec::new();
        for sec in 0..42 {
            art_rec(&mut frame, 3, t0, sec);
            outs.extend(bed.push(&frame).unwrap());
            frame.clear();
        }
        let pk = vital::split(&outs).unwrap();
        assert_eq!(pk.iter().filter(|p| p.0 == vital::PKT_DEV).count(), 1); // the device once
        let (trks, recs) = decode(&outs);
        // sv_dlapco (20 s, overlap 10): windows ending at 20, 30 and 40; abp_ppv (40 s): one at 40
        let names: Vec<&str> = trks.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["SV", "CO", "SV", "CO", "PPV", "SV", "CO"]);
        assert!(trks.iter().all(|t| t.did == 9));
        assert_eq!(trks[0].tid, 60001 + 16);
        let co: Vec<f32> = recs.iter().filter(|r| r.1 == 60001 + 17).map(|r| r.2).collect();
        assert!(co.len() == 3 && co.iter().all(|c| *c > 1.0 && *c < 12.0), "CO {:?}", co);
        // a day later: a new start, nothing of before is used and nothing fails
        let mut later = Vec::new();
        for sec in 0..22 {
            art_rec(&mut frame, 3, t0 + 86400.0, sec);
            later.extend(bed.push(&frame).unwrap());
            frame.clear();
        }
        let (_, recs) = decode(&later);
        assert!(recs.iter().all(|r| r.0 >= t0 + 86400.0) && recs.iter().any(|r| r.1 == 60001 + 16));
        // no arterial track at all: no output, and the filter says why
        let mut bed = BedStream::new(&["abp_ppv"], Config::default()).unwrap();
        let mut f = Vec::new();
        Trk { tid: 1, rec_type: vital::TYPE_NUM, fmt: 1, name: "HR".into(), ..Default::default() }.encode_into(&mut f);
        for sec in 0..45 {
            vital::put_rec(&mut f, t0 + sec as f64, 1, &72f32.to_le_bytes());
        }
        assert!(bed.push(&f).unwrap().is_empty());
        assert_eq!(bed.messages(), [("abp_ppv", "No input tracks")]);
        assert!(bed.push(&[1, 2, 3]).is_err()); // a broken frame is refused whole
    }
    #[test]
    fn optional_inputs() {
        // abp_auc65 reads ART or NIBP_MBP: with only a non-invasive MAP (Philips "NIBP_MEAN",
        // found by its name) of 60 at 30 s it gives MAP 60 and AUC 5 for the first minute
        let t0 = 1_800_000_000.0;
        let mut bed = BedStream::new(&["abp_auc65"], Config::default()).unwrap();
        let mut f = Vec::new();
        Trk { tid: 4, rec_type: vital::TYPE_NUM, fmt: 1, name: "NIBP_MEAN".into(), ..Default::default() }.encode_into(&mut f);
        let mut out = Vec::new();
        for sec in 0..90 {
            if sec == 30 {
                vital::put_rec(&mut f, t0 + sec as f64, 4, &60f32.to_le_bytes());
            }
            // a clock track nobody reads keeps time going
            Trk { tid: 5, rec_type: vital::TYPE_NUM, fmt: 1, name: "BT".into(), ..Default::default() }.encode_into(&mut f);
            vital::put_rec(&mut f, t0 + sec as f64, 5, &36f32.to_le_bytes());
            out.extend(bed.push(&f).unwrap());
            f.clear();
        }
        let (trks, recs) = decode(&out);
        let names: Vec<&str> = trks.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["MAP", "AUC65", "TWA65", "T65"], "{:?}", bed.messages());
        assert_eq!(recs.iter().map(|r| r.2).collect::<Vec<_>>(), [60.0, 5.0, 5.0, 1.0]);
        // neither track: no output, and the filter says why
        let mut bed = BedStream::new(&["abp_auc65"], Config::default()).unwrap();
        Trk { tid: 5, rec_type: vital::TYPE_NUM, fmt: 1, name: "BT".into(), ..Default::default() }.encode_into(&mut f);
        for sec in 0..90 {
            vital::put_rec(&mut f, t0 + sec as f64, 5, &36f32.to_le_bytes());
        }
        assert!(bed.push(&f).unwrap().is_empty());
        assert_eq!(bed.messages(), [("abp_auc65", "No input tracks")]);
    }

    /// vrnserver aborts on a panic, so no filter may panic whatever the monitors send: every
    /// filter on waves that are missing, flat, zero, absurd, noise or cut into pieces, at
    /// several sample rates. A panic is caught by `window` and shows as "The filter failed.".
    #[test]
    fn no_filter_panics() {
        let list: Vec<Value> = serde_json::from_str(api::FILTER_LIST).unwrap();
        let t0 = 1_800_000_000.0;
        let mut seed = 12345u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f64) / (1u64 << 31) as f64
        };
        let mut runs = 0;
        for o in &list {
            let m = o["modname"].as_str().unwrap();
            let interval = o["interval"].as_f64().unwrap();
            let secs = (interval * 2.0 + 5.0) as usize;
            for kind in 0..9 {
                for sr in [100.0f32, 62.5, 500.0, 1.0, 25.0] {
                    let mut bed = BedStream::new(&[m], Config::default()).unwrap();
                    let mut frame = Vec::new();
                    let inputs: Vec<(u16, u8)> = o["inputs"].as_array().unwrap().iter().enumerate().map(|(i, p)| {
                        let typ = rec_type(p["type"].as_str().unwrap()).unwrap();
                        Trk { tid: i as u16 + 1, rec_type: typ, fmt: 1, name: p["name"].as_str().unwrap().into(), srate: if typ == vital::TYPE_WAV { sr } else { 0.0 }, gain: 1.0, ..Default::default() }.encode_into(&mut frame);
                        (i as u16 + 1, typ)
                    }).collect();
                    for sec in 0..secs {
                        for (tid, typ) in &inputs {
                            // kind 8: a good wave with seconds missing
                            if kind == 8 && rnd() < 0.4 {
                                continue;
                            }
                            let mut val = |i: usize| -> f32 {
                                let t = sec as f64 + i as f64 / sr as f64;
                                match kind {
                                    0 => f32::NAN,
                                    1 => 0.0,
                                    2 => 313.0,
                                    3 => (rnd() * 2e6 - 1e6) as f32,
                                    4 => (rnd() - 0.5) as f32 * 1e-6,
                                    5 => if rnd() < 0.5 { f32::NAN } else { art(t) as f32 },
                                    6 => -(art(t) as f32),
                                    7 => if i % 2 == 0 { f32::INFINITY } else { f32::NEG_INFINITY },
                                    _ => art(t) as f32,
                                }
                            };
                            if *typ == vital::TYPE_WAV {
                                let n = (sr.round() as usize).max(1);
                                let mut b = (n as u32).to_le_bytes().to_vec();
                                for i in 0..n {
                                    b.extend_from_slice(&val(i).to_le_bytes());
                                }
                                vital::put_rec(&mut frame, t0 + sec as f64, *tid, &b);
                            } else if *typ == vital::TYPE_NUM {
                                vital::put_rec(&mut frame, t0 + sec as f64, *tid, &val(0).to_le_bytes());
                            } else {
                                let mut b = 0u32.to_le_bytes().to_vec();
                                b.extend_from_slice(&3u32.to_le_bytes());
                                b.extend_from_slice(b"abc");
                                vital::put_rec(&mut frame, t0 + sec as f64, *tid, &b);
                            }
                        }
                        let out = bed.push(&frame).unwrap();
                        frame.clear();
                        vital::split(&out).unwrap();
                        let msg = bed.messages()[0].1.to_string();
                        assert_ne!(msg, "The filter failed.", "{m}: kind {kind}, {sr} Hz, second {sec}");
                    }
                    runs += 1;
                }
            }
        }
        assert_eq!(runs, list.len() * 45);
    }

    /// An ECG: a narrow R wave 72 times a minute on a slow baseline.
    fn ecg(t: f64) -> f64 {
        let ph = (t * 1.2) % 1.0;
        1.0 * (-((ph - 0.5) / 0.012).powi(2)).exp() + 0.15 * (-((ph - 0.78) / 0.05).powi(2)).exp() + 0.05 * (2.0 * std::f64::consts::PI * 0.2 * t).sin()
    }

    fn ecg_rec(out: &mut Vec<u8>, tid: u16, t: f64, sr: usize) {
        let mut b = (sr as u32).to_le_bytes().to_vec();
        for i in 0..sr {
            b.extend_from_slice(&(ecg(t + i as f64 / sr as f64) as f32).to_le_bytes());
        }
        vital::put_rec(out, t, tid, &b);
    }

    #[test]
    fn qrs_detector_on_a_stream() {
        assert!(is_filter("ecg_qrs_detector") && !is_filter("mine"));
        let t0 = 1_800_000_000.0;
        let mut bed = BedStream::new(&["ecg_qrs_detector"], Config::default()).unwrap();
        let mut frame = Vec::new();
        Trk { tid: 2, rec_type: vital::TYPE_WAV, fmt: 1, name: "ECG_II".into(), srate: 250.0, gain: 1.0, ..Default::default() }.encode_into(&mut frame);
        let (mut beats, mut afib, mut late, mut lates) = (Vec::new(), Vec::new(), 0.0f64, Vec::new());
        let (mut sqis, mut arts): (Vec<f32>, Vec<f32>) = (Vec::new(), Vec::new());
        // 60 s, 30 s without the wave, 30 s more
        for sec in 0..120 {
            if !(60..90).contains(&sec) {
                ecg_rec(&mut frame, 2, t0 + sec as f64, 250);
            }
            // another track of the bed goes on: the stream's time does not stand still
            vital::put_rec(&mut frame, t0 + sec as f64, 9, &72f32.to_le_bytes());
            let out = bed.push(&frame).unwrap();
            frame.clear();
            for (dt, tid, v) in decode(&out).1 {
                match tid {
                    60001 => {
                        late = late.max(t0 + sec as f64 + 1.0 - dt);
                        lates.push(t0 + sec as f64 + 1.0 - dt);
                        beats.push(dt - t0);
                    }
                    60002 => assert!((40.0..=220.0).contains(&v), "width {v}"),
                    60003 => afib.push((dt - t0, v)),
                    // a clean ECG: good quality, no artifact (the first beats after a start
                    // have nothing to compare with yet)
                    60004 => sqis.push(v),
                    60005 => arts.push(v),
                    _ => {}
                }
            }
        }
        // every beat once: R waves at (0.5 + n) / 1.2 s
        let want: Vec<f64> = (0..144).map(|n| (0.5 + n as f64) / 1.2).filter(|t| *t < 60.0 || (*t >= 90.0 && *t < 115.0)).collect();
        let found = want.iter().filter(|w| beats.iter().filter(|b| (*b - **w).abs() < 0.05).count() == 1).count();
        assert!(found >= want.len() - 6, "{found} of {} beats; {:?}", want.len(), beats.iter().map(|b| (b * 100.0).round() / 100.0).collect::<Vec<_>>());
        // none twice and none made up: the last ones (after 115 s) may or may not be out yet
        let all = (0..144).map(|n| (0.5 + n as f64) / 1.2).filter(|t| *t < 60.0 || *t >= 90.0).collect::<Vec<_>>();
        assert!(beats.iter().all(|b| all.iter().any(|w| (b - w).abs() < 0.05)), "a beat that is no R wave");
        assert!(beats.windows(2).all(|w| w[1] - w[0] > 0.3), "a beat twice");
        assert!(beats.iter().all(|b| *b < 60.0 || *b >= 90.0), "a beat where there was no wave");
        assert!(beats.windows(2).all(|w| w[1] > w[0]), "beats out of order");
        // 1 s lag, the 4-s window's end, and the detector's 1.5 s lookahead and 1 s step;
        // the last beats before the wave went away wait 10 s more for it (BedStream::ready)
        assert!(late < 15.0, "a beat came {late} s after it happened");
        let usual = beats.iter().zip(&lates).filter(|(b, _)| **b < 55.0).map(|(_, l)| *l).fold(0.0, f64::max);
        assert!(usual < 6.0, "a beat came {usual} s after it happened");
        // a regular rhythm: decisions every 5 s, none says AFib
        assert!(afib.len() >= 10 && afib.iter().all(|a| a.1 == 0.0), "{:?}", afib);
        assert_eq!((sqis.len(), arts.len()), (beats.len(), beats.len()));
        assert!(sqis.iter().filter(|q| **q >= 0.67).count() >= beats.len() - 4, "SQI {:?}", sqis);
        assert!(arts.iter().filter(|a| **a == 1.0).count() <= 4, "ARTIFACT {:?}", arts);
        assert_eq!(bed.messages(), [("ecg_qrs_detector", "Done")]);
    }

    /// The ECG comes 2 s after the bed's other tracks, as a monitor's waves do: the detector
    /// goes on from call to call all the same (it decides AFib, which it cannot when it
    /// starts again every second) and gives every beat once.
    #[test]
    fn a_wave_that_comes_late() {
        let t0 = 1_800_000_000.0;
        let mut bed = BedStream::new(&["ecg_qrs_detector"], Config::default()).unwrap();
        let mut frame = Vec::new();
        Trk { tid: 2, rec_type: vital::TYPE_WAV, fmt: 1, name: "ECG_II".into(), srate: 250.0, gain: 1.0, ..Default::default() }.encode_into(&mut frame);
        let (mut beats, mut afib) = (Vec::new(), 0);
        for sec in 0..60 {
            if sec >= 2 {
                ecg_rec(&mut frame, 2, t0 + (sec - 2) as f64, 250);
            }
            vital::put_rec(&mut frame, t0 + sec as f64, 9, &72f32.to_le_bytes());
            for (dt, tid, _) in decode(&bed.push(&frame).unwrap()).1 {
                match tid {
                    60001 => beats.push(dt - t0),
                    60003 => afib += 1,
                    _ => {}
                }
            }
            frame.clear();
        }
        assert!(afib >= 8, "{afib} AFib decisions: the detector started again and again");
        assert!(beats.len() >= 60 && beats.windows(2).all(|w| w[1] - w[0] > 0.7 && w[1] - w[0] < 1.0), "{:?}", beats);
    }
}
