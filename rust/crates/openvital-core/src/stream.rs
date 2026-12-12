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
use openecg_core::{afib_from_beats, Beat, QrsStream, StreamParams};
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
}

struct Filt {
    modname: String,
    interval: f64,
    overlap: f64,
    inputs: Vec<Io>,
    outputs: Vec<Io>,
    session: Session,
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

/// Filters that read the stream sample by sample instead of in windows; only a BedStream
/// runs them (`api::invoke` knows windows only).
///
/// "ecg_qrs_stream": R peaks, QRS widths and the rule-based AFib decision of openecg's
/// streaming detector (openecg_core::QrsStream). A beat comes out 2 to 4 s after it happened
/// (ecg_qrs_detector: at the end of its 40-s window) and once.
pub const LIVE_FILTERS: [&str; 1] = ["ecg_qrs_stream"];

/// Can a BedStream run `modname`?
pub fn is_filter(modname: &str) -> bool {
    LIVE_FILTERS.contains(&modname) || api::new_session(modname).is_some()
}

/// A break in the wave longer than this starts the detector again; shorter ones are bridged.
const LIVE_GAP: f64 = 5.0;
const AFIB_WIN: f64 = 10.0;
const AFIB_HOP: f64 = 5.0;

struct Live {
    modname: String,
    qs: Option<QrsStream>,
    fs: f64,
    /// the wave it reads
    tid: u16,
    /// time of the detector's sample 0
    t_base: f64,
    /// samples up to this time were given; 0 = none yet, or the wave was away
    fed: f64,
    /// the end of the last record given: what is before it is not given again
    done: f64,
    /// (R peak, width) not older than an AFib window
    beats: VecDeque<(u64, f64)>,
    /// sample where the next AFib window ends
    afib_end: u64,
    msg: String,
}

impl Live {
    fn new(modname: &str) -> Live {
        Live { modname: modname.to_string(), qs: None, fs: 0.0, tid: 0, t_base: 0.0, fed: 0.0, done: 0.0, beats: VecDeque::new(), afib_end: 0, msg: String::new() }
    }

    /// The beats the detector gave and the AFib windows they complete, as (output, time, value).
    fn take(&mut self, beats: Vec<Beat>, seen: u64, recs: &mut Vec<(usize, f64, f32)>) {
        for b in beats {
            let t = self.t_base + b.index as f64 / self.fs;
            recs.push((0, t, 1.0));
            recs.push((1, t, b.width_ms as f32));
            self.beats.push_back((b.index, b.width_ms));
        }
        // a window is judged when every beat in it is final (the detector's lookahead and step)
        let (win, hop, wait) = ((AFIB_WIN * self.fs).round() as u64, ((AFIB_HOP * self.fs).round() as u64).max(1), (3.0 * self.fs).round() as u64);
        while seen >= self.afib_end + wait {
            let from = self.afib_end.saturating_sub(win);
            while self.beats.front().is_some_and(|b| b.0 < from) {
                self.beats.pop_front();
            }
            let (idx, wid): (Vec<u64>, Vec<f64>) = self.beats.iter().filter(|b| b.0 < self.afib_end).copied().unzip();
            if let Ok(a) = afib_from_beats(&idx, &wid, self.fs) {
                recs.push((2, self.t_base + (from + win / 2) as f64 / self.fs, a.is_afib as u8 as f32));
            }
            self.afib_end += hop;
        }
    }
}

pub struct BedStream {
    cfg: Config,
    filts: Vec<Filt>,
    lives: Vec<Live>,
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
        w if w.contains("SCO2") => &[vital::MON_STO2_R, vital::MON_STO2_L],
        _ => &[],
    };
    (t.mon_type != 0 && mons.contains(&t.mon_type)).then_some(2)
}

impl BedStream {
    /// A bed with the given built-in filters (module names, e.g. "sv_dlapco").
    pub fn new(modnames: &[&str], cfg: Config) -> Res<Self> {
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
                })
            })
            .take(16)
            .collect()
        };
        let mut filts = Vec::new();
        let mut lives = Vec::new();
        for m in modnames {
            if LIVE_FILTERS.contains(m) {
                lives.push(Live::new(m));
                continue;
            }
            let o = list.iter().find(|o| o["modname"] == *m).ok_or_else(|| format!("no built-in filter named '{m}'"))?;
            let (interval, overlap) = (o["interval"].as_f64().unwrap_or(10.0), o["overlap"].as_f64().unwrap_or(0.0));
            if !(interval > 0.0) || overlap >= interval {
                return Err(format!("filter '{m}': interval {interval}, overlap {overlap}"));
            }
            let session = api::new_session(m).ok_or_else(|| format!("no built-in filter named '{m}'"))?;
            filts.push(Filt { modname: m.to_string(), interval, overlap, inputs: ios(o, "inputs"), outputs: ios(o, "outputs"), session, start: 0.0, msg: String::new() });
        }
        let keep = filts.iter().map(|f| f.interval).fold(0.0, f64::max) + 15.0 + cfg.lag;
        Ok(BedStream { cfg, filts, lives, tracks: Vec::new(), first: 0.0, now: 0.0, keep, dev_sent: false })
    }

    /// (filter, what its last window said), for a status page.
    pub fn messages(&self) -> Vec<(&str, &str)> {
        let live = self.lives.iter().map(|l| (l.modname.as_str(), l.msg.as_str()));
        self.filts.iter().map(|f| (f.modname.as_str(), f.msg.as_str())).chain(live).collect()
    }

    fn wanted(&self, t: &Trk) -> bool {
        let name = t.name.to_uppercase();
        let t = Trk { name, ..t.clone() };
        if !self.lives.is_empty() && t.rec_type == vital::TYPE_WAV && fit(&t, "ECG").is_some() {
            return true;
        }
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
        for l in &mut self.lives {
            *l = Live::new(&l.modname);
        }
        self.first = 0.0;
        self.now = 0.0;
    }

    /// Gives live filter `j` the samples that are `lag` old and appends what it finds to `out`.
    fn feed(&mut self, j: usize, out: &mut Vec<u8>) {
        let horizon = self.now - self.cfg.lag;
        let BedStream { tracks, lives, .. } = self;
        let live = &mut lives[j];
        let found = tracks.iter().filter(|t| t.trk.rec_type == vital::TYPE_WAV).filter_map(|t| fit(&Trk { name: t.trk.name.to_uppercase(), ..t.trk.clone() }, "ECG").map(|r| (r, t))).min_by_key(|(r, _)| *r);
        let Some((_, track)) = found else {
            live.msg = "No input tracks".into();
            return;
        };
        let (sr, Data::Wav(q)) = (track.trk.srate as f64, &track.data) else { return };
        if live.qs.is_none() || live.fs != sr || live.tid != track.trk.tid {
            *live = Live { done: live.done, ..Live::new(&live.modname) };
            match QrsStream::new(sr, StreamParams::default()) {
                Ok(qs) => live.qs = Some(qs),
                Err(e) => {
                    live.msg = format!("The filter failed: {e}");
                    return;
                }
            }
            (live.fs, live.tid) = (sr, track.trk.tid);
        }
        let mut recs: Vec<(usize, f64, f32)> = Vec::new();
        for (dt, v) in q.iter() {
            let end = dt + v.len() as f64 / sr;
            if end > horizon {
                break; // the records are in the order of their time: the later ones wait too
            }
            if end <= live.done + 0.5 / sr {
                continue; // given before
            }
            live.done = end;
            let Some(qs) = live.qs.as_mut() else { return };
            let mut skip = 0;
            if live.fed == 0.0 || dt - live.fed > LIVE_GAP {
                // the first samples, or the wave was away: what is left of before, then a new start
                let (last, seen) = (qs.flush(), qs.samples_seen());
                live.take(last, seen, &mut recs);
                live.beats.clear();
                (live.t_base, live.afib_end) = (*dt, (AFIB_WIN * sr).round() as u64);
            } else {
                let gap = ((dt - live.fed) * sr).round() as i64;
                if gap > 0 {
                    let b = qs.push(&vec![f64::NAN; gap as usize]);
                    let seen = qs.samples_seen();
                    live.take(b, seen, &mut recs);
                }
                skip = (-gap).max(0) as usize; // a record that begins before the last one ended
            }
            if let (Some(qs), true) = (live.qs.as_mut(), skip < v.len()) {
                let x: Vec<f64> = v[skip..].iter().map(|s| *s as f64).collect();
                let b = qs.push(&x);
                let seen = qs.samples_seen();
                live.take(b, seen, &mut recs);
                live.fed = live.t_base + seen as f64 / sr;
            }
        }
        // the wave has been away for a while: the last beats do not wait for it to come back
        if live.fed > 0.0 && horizon - live.fed > LIVE_GAP {
            if let Some(qs) = live.qs.as_mut() {
                let (last, seen) = (qs.flush(), qs.samples_seen());
                live.take(last, seen, &mut recs);
            }
            live.beats.clear();
            live.fed = 0.0;
        }
        live.msg = "Done".into();
        if recs.is_empty() {
            return;
        }
        if self.cfg.did != 0 && !self.dev_sent {
            vital::put_dev(out, self.cfg.did, "openvital", &self.cfg.dev_name);
            self.dev_sent = true;
        }
        let slot = self.filts.len() + j;
        let tid = |i: usize| self.cfg.tid_base.wrapping_add((slot * 16 + i) as u16);
        for (i, (name, unit, min, max)) in [("RPEAK", "", 0.0, 2.0), ("QRSW", "ms", 40.0, 220.0), ("AFIB", "", 0.0, 1.0)].into_iter().enumerate() {
            let trk = Trk { tid: tid(i), rec_type: vital::TYPE_NUM, fmt: vital::FMT_FLOAT, name: name.into(), unit: unit.into(), min_disp: min, max_disp: max, color: 0xff99_d9ea, srate: 0.0, gain: 1.0, offset: 0.0, mon_type: vital::mon_filt(slot + 1, i + 1), did: self.cfg.did };
            trk.encode_into(out);
        }
        for (i, t, v) in recs {
            vital::put_rec(out, t, tid(i), &v.to_le_bytes());
        }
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
            while self.now >= self.filts[k].start + self.filts[k].interval + self.cfg.lag {
                let (t0, t1) = (self.filts[k].start, self.filts[k].start + self.filts[k].interval);
                self.filts[k].start = t1 - self.filts[k].overlap;
                self.window(k, t0, t1, &mut out);
            }
        }
        for j in 0..self.lives.len() {
            self.feed(j, &mut out);
        }
        // what no window can reach any more
        let floor = self.filts.iter().map(|f| f.start).fold(self.now, f64::min);
        let floor = self.lives.iter().filter(|l| l.fed > 0.0).map(|l| l.fed).fold(floor, f64::min) - 10.0;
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

    /// One window of filter `k`: its inputs, the call, its outputs appended to `out`.
    fn window(&mut self, k: usize, t0: f64, t1: f64, out: &mut Vec<u8>) {
        let Some(inputs) = self.inputs(k, t0, t1) else {
            self.filts[k].msg = "No input tracks".into();
            return;
        };
        let f = &mut self.filts[k];
        let post = json!({ "interval": f.interval, "overlap": f.overlap, "invokeid": 0, "inputs": inputs, "options": {} });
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
            trk.encode_into(out);
        }
        out.extend_from_slice(&recs);
    }

    /// The tracks filter `k` names between `t0` and `t1` as the filter's request. None = a track is missing.
    fn inputs(&self, k: usize, t0: f64, t1: f64) -> Option<Value> {
        let mut map = Map::new();
        for inp in &self.filts[k].inputs {
            let want = inp.name.to_uppercase();
            // the name itself, then a name like it, then the kind of the track; the earliest track of the best fit
            let found = self
                .tracks
                .iter()
                .filter(|t| t.trk.rec_type == inp.typ)
                .filter_map(|t| fit(&Trk { name: t.trk.name.to_uppercase(), ..t.trk.clone() }, &want).map(|r| (r, t)))
                .min_by_key(|(r, _)| *r)?
                .1;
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
        Some(Value::Object(map))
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
        // interval 30, overlap 20, lag 1: windows end at 30, 40, 50, 60 s and are computed one second later
        assert_eq!(got.iter().map(|g| g.0).collect::<Vec<_>>(), [30, 40, 50, 60]);
        for (_, (trks, recs)) in &got {
            assert_eq!(trks.iter().map(|t| (t.tid, t.name.as_str(), t.mon_type)).collect::<Vec<_>>(), [(60001, "PPV", 52), (60002, "SPV", 53), (60003, "ART_RR", 0)]);
            assert_eq!(recs.len(), 3);
        }
        // the first window is what the filter gives for the same samples asked directly
        let vals: Vec<Option<f32>> = (0..3000).map(|i| Some((((art(i as f64 / 100.0) * 100.0).round() as i16) as f64 * 0.01) as f32)).collect();
        let post = json!({ "interval": 30.0, "overlap": 20.0, "invokeid": 0, "inputs": { "ART": { "srate": 100.0, "vals": vals } }, "options": {} });
        let mut sess = api::new_session("abp_ppv").unwrap();
        let direct: Value = serde_json::from_str(&api::invoke("abp_ppv", &mut sess, &post).unwrap()).unwrap();
        let (_, recs) = &got[0].1;
        assert_eq!(recs[0], (t0 + 30.0, 60001, direct[0][0]["val"].as_f64().unwrap() as f32));
        assert!(recs[0].2 > 10.0 && recs[0].2 < 22.0, "PPV {}", recs[0].2); // amplitude +-8 % is about 16 %
        assert_eq!(bed.messages(), [("abp_ppv", "Done")]);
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
        for sec in 0..32 {
            art_rec(&mut frame, 3, t0, sec);
            outs.extend(bed.push(&frame).unwrap());
            frame.clear();
        }
        let pk = vital::split(&outs).unwrap();
        assert_eq!(pk.iter().filter(|p| p.0 == vital::PKT_DEV).count(), 1); // the device once
        let (trks, recs) = decode(&outs);
        // sv_dlapco (20 s, overlap 10): windows ending at 20 and 30; abp_ppv: one at 30
        let names: Vec<&str> = trks.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["SV", "CO", "PPV", "SPV", "ART_RR", "SV", "CO"]);
        assert!(trks.iter().all(|t| t.did == 9));
        assert_eq!(trks[0].tid, 60001 + 16);
        let co: Vec<f32> = recs.iter().filter(|r| r.1 == 60001 + 17).map(|r| r.2).collect();
        assert!(co.len() == 2 && co.iter().all(|c| *c > 1.0 && *c < 12.0), "CO {:?}", co);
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
        for sec in 0..40 {
            vital::put_rec(&mut f, t0 + sec as f64, 1, &72f32.to_le_bytes());
        }
        assert!(bed.push(&f).unwrap().is_empty());
        assert_eq!(bed.messages(), [("abp_ppv", "No input tracks")]);
        assert!(bed.push(&[1, 2, 3]).is_err()); // a broken frame is refused whole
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
    fn qrs_stream_filter() {
        assert!(is_filter("ecg_qrs_stream") && is_filter("abp_ppv") && !is_filter("mine"));
        let t0 = 1_800_000_000.0;
        let mut bed = BedStream::new(&["abp_ppv", "ecg_qrs_stream"], Config::default()).unwrap();
        let mut frame = Vec::new();
        Trk { tid: 2, rec_type: vital::TYPE_WAV, fmt: 1, name: "ECG_II".into(), srate: 250.0, gain: 1.0, ..Default::default() }.encode_into(&mut frame);
        let (mut beats, mut afib, mut late) = (Vec::new(), Vec::new(), 0.0f64);
        // 60 s, 30 s without the wave, 30 s more
        for sec in 0..120 {
            if !(60..90).contains(&sec) {
                ecg_rec(&mut frame, 2, t0 + sec as f64, 250);
            }
            // another track of the bed goes on: the stream's time does not stand still
            vital::put_rec(&mut frame, t0 + sec as f64, 9, &72f32.to_le_bytes());
            let out = bed.push(&frame).unwrap();
            frame.clear();
            let (trks, recs) = decode(&out);
            assert!(trks.iter().all(|t| t.tid >= 60017 && t.tid <= 60019 && t.did == 0));
            for (dt, tid, v) in recs {
                match tid {
                    60017 => {
                        late = late.max(t0 + sec as f64 + 1.0 - dt);
                        beats.push(dt - t0);
                    }
                    60018 => assert!((40.0..=220.0).contains(&v), "width {v}"),
                    _ => afib.push((dt - t0, v)),
                }
            }
        }
        // every beat once: R waves at 0.4167 + n / 1.2 s
        let want: Vec<f64> = (0..144).map(|n| (0.5 + n as f64) / 1.2).filter(|t| *t < 60.0 || (*t >= 90.0 && *t < 120.0)).collect();
        let found = want.iter().filter(|w| beats.iter().filter(|b| (*b - **w).abs() < 0.05).count() == 1).count();
        assert!(found >= want.len() - 8, "{found} of {} beats; {:?}", want.len(), beats.iter().map(|b| (b * 100.0).round() / 100.0).collect::<Vec<_>>());
        assert!(beats.len() <= want.len(), "{} beats for {} R waves", beats.len(), want.len());
        assert!(beats.iter().all(|b| *b < 60.0 || *b >= 90.0), "a beat where there was no wave");
        assert!(beats.windows(2).all(|w| w[1] > w[0]), "beats out of order");
        // usually 1 s lag + 1.5 s lookahead + 1 s step; the last beats before a break wait LIVE_GAP more
        assert!(late < 10.0, "a beat came {late} s after it happened");
        // a regular rhythm: decisions every 5 s, none says AFib
        assert!(afib.len() >= 12 && afib.iter().all(|a| a.1 == 0.0), "{:?}", afib);
        assert_eq!(bed.messages(), [("abp_ppv", "No input tracks"), ("ecg_qrs_stream", "Done")]);
    }

    #[test]
    fn qrs_stream_takes_anything() {
        let t0 = 1_800_000_000.0;
        for kind in 0..6 {
            for sr in [62.5f32, 250.0, 500.0, 1.0, 0.0] {
                let mut bed = BedStream::new(&["ecg_qrs_stream"], Config::default()).unwrap();
                let mut frame = Vec::new();
                Trk { tid: 1, rec_type: vital::TYPE_WAV, fmt: 1, name: "ECG".into(), srate: sr, gain: 1.0, ..Default::default() }.encode_into(&mut frame);
                for sec in 0..40 {
                    let n = (sr.round() as usize).max(1);
                    let mut b = (n as u32).to_le_bytes().to_vec();
                    for i in 0..n {
                        let v = match kind {
                            0 => f32::NAN,
                            1 => 0.0,
                            2 => f32::INFINITY,
                            3 => ((i * 7919 + sec * 31) % 2001) as f32 * 1e30 - 1e33,
                            4 => if (i + sec) % 3 == 0 { f32::NAN } else { ecg(sec as f64 + i as f64 / n as f64) as f32 },
                            _ => ecg(sec as f64 + i as f64 / n as f64) as f32,
                        };
                        b.extend_from_slice(&v.to_le_bytes());
                    }
                    // kind 5: the records overlap, come twice and jump back
                    let t = if kind == 5 { t0 + (sec / 2 * 2) as f64 * 0.7 } else { t0 + sec as f64 };
                    vital::put_rec(&mut frame, t, 1, &b);
                    vital::split(&bed.push(&frame).unwrap()).unwrap();
                    frame.clear();
                }
            }
        }
    }
}
