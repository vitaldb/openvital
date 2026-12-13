//! The packets of Vital Recorder (.vital files, the VRN stream): just what the filters need.
//! Track info (TRK), records (REC) and device info (DEV); little-endian, strings are u32 length
//! + UTF-8. Layout as in VitalRecorder's rs/vitalcore/src/vital.rs.
//!
//!   packet: u8 type, u32 body length, body
//!   TRK:    u16 tid, u8 rec type, u8 fmt, str name, str unit, f32 min, f32 max, u32 color,
//!           f32 srate, f64 gain, f64 offset, u8 montype, [u32 did]
//!   REC:    u16 infolen (>= 10), f64 dt, u16 tid, ..., then the data:
//!           wave u32 n + n samples; number one sample; string u32 0 + str
//!   DEV:    u32 did, str type, str name, str port, str company

use crate::dsp::Res;

pub const PKT_TRK: u8 = 0;
pub const PKT_REC: u8 = 1;
pub const PKT_DEV: u8 = 9;

pub const TYPE_WAV: u8 = 1;
pub const TYPE_NUM: u8 = 2;
pub const TYPE_STR: u8 = 5;

pub const FMT_FLOAT: u8 = 1;

/// Bytes of one sample of the format, 0 if unknown.
pub fn fmt_size(f: u8) -> usize {
    match f {
        1 | 7 | 8 => 4,
        2 => 8,
        5 | 6 => 2,
        3 | 4 => 1,
        _ => 0,
    }
}

/// Monitor types the filters' inputs are found by, and those of filter outputs.
pub const MON_ECG_WAV: u8 = 1;
pub const MON_ECG_HR: u8 = 2;
pub const MON_IABP_WAV: u8 = 4;
pub const MON_IABP_MBP: u8 = 7;
pub const MON_PLETH_HR: u8 = 9;
pub const MON_PLETH_SPO2: u8 = 10;
pub const MON_NIBP_SBP: u8 = 16;
pub const MON_NIBP_DBP: u8 = 17;
pub const MON_NIBP_MBP: u8 = 18;
pub const MON_STO2_L: u8 = 42;
pub const MON_STO2_R: u8 = 43;
pub const MON_EEG_WAV: u8 = 44;
/// FILT<ith>_<k>: the k-th output (1 or 2) of the bed's ith filter (1 to 8), else 0.
pub fn mon_filt(ith: usize, k: usize) -> u8 {
    if (1..=8).contains(&ith) && (1..=2).contains(&k) { (52 + (ith - 1) * 2 + (k - 1)) as u8 } else { 0 }
}

struct Reader<'a> {
    b: &'a [u8],
    bad: bool,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        if self.b.len() < n {
            self.bad = true;
            self.b = &[];
            return &[];
        }
        let (a, rest) = self.b.split_at(n);
        self.b = rest;
        a
    }
    fn u8(&mut self) -> u8 {
        self.take(1).first().copied().unwrap_or(0)
    }
    fn u16(&mut self) -> u16 {
        self.take(2).try_into().map(u16::from_le_bytes).unwrap_or(0)
    }
    fn u32(&mut self) -> u32 {
        self.take(4).try_into().map(u32::from_le_bytes).unwrap_or(0)
    }
    fn f32(&mut self) -> f32 {
        f32::from_bits(self.u32())
    }
    fn f64(&mut self) -> f64 {
        self.take(8).try_into().map(f64::from_le_bytes).unwrap_or(0.0)
    }
    fn string(&mut self) -> String {
        let n = self.u32() as usize;
        String::from_utf8_lossy(self.take(n)).trim_end_matches('\0').to_string()
    }
}

fn put_str(w: &mut Vec<u8>, s: &str) {
    w.extend_from_slice(&(s.len() as u32).to_le_bytes());
    w.extend_from_slice(s.as_bytes());
}

fn put_packet(out: &mut Vec<u8>, typ: u8, body: &[u8]) {
    out.push(typ);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
}

/// Cuts a buffer into (type, body). The lengths must add up to the buffer exactly.
pub fn split(b: &[u8]) -> Res<Vec<(u8, &[u8])>> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < b.len() {
        if b.len() - pos < 5 {
            return Err(format!("truncated packet header at offset {pos}"));
        }
        let n = u32::from_le_bytes([b[pos + 1], b[pos + 2], b[pos + 3], b[pos + 4]]) as usize;
        if n > b.len() - pos - 5 {
            return Err(format!("packet at offset {pos} is longer than the buffer"));
        }
        out.push((b[pos], &b[pos + 5..pos + 5 + n]));
        pos += 5 + n;
    }
    Ok(out)
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Trk {
    pub tid: u16,
    pub rec_type: u8,
    pub fmt: u8,
    pub name: String,
    pub unit: String,
    pub min_disp: f32,
    pub max_disp: f32,
    pub color: u32,
    pub srate: f32,
    /// physical = count * gain + offset (integer formats)
    pub gain: f64,
    pub offset: f64,
    pub mon_type: u8,
    pub did: u32,
}

/// None for a packet that cannot be used (short, tid 0, unknown type or format, wave without srate).
pub fn parse_trk(body: &[u8]) -> Option<Trk> {
    let mut r = Reader { b: body, bad: false };
    let mut t = Trk {
        tid: r.u16(),
        rec_type: r.u8(),
        fmt: r.u8(),
        name: r.string(),
        unit: r.string(),
        min_disp: r.f32(),
        max_disp: r.f32(),
        color: r.u32(),
        srate: r.f32(),
        gain: r.f64(),
        offset: r.f64(),
        mon_type: r.u8(),
        did: 0,
    };
    if r.bad || t.tid == 0 {
        return None;
    }
    if r.b.len() >= 4 {
        t.did = r.u32();
    }
    match t.rec_type {
        TYPE_WAV | TYPE_NUM if fmt_size(t.fmt) == 0 => return None,
        TYPE_WAV if !(t.srate > 0.0) => return None,
        TYPE_WAV | TYPE_NUM | TYPE_STR => {}
        _ => return None,
    }
    if t.gain == 0.0 {
        t.gain = 1.0;
    }
    Some(t)
}

impl Trk {
    /// Appends the TRK packet.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        let mut w = Vec::with_capacity(48 + self.name.len() + self.unit.len());
        w.extend_from_slice(&self.tid.to_le_bytes());
        w.push(self.rec_type);
        w.push(self.fmt);
        put_str(&mut w, &self.name);
        put_str(&mut w, &self.unit);
        w.extend_from_slice(&self.min_disp.to_le_bytes());
        w.extend_from_slice(&self.max_disp.to_le_bytes());
        w.extend_from_slice(&self.color.to_le_bytes());
        w.extend_from_slice(&self.srate.to_le_bytes());
        w.extend_from_slice(&self.gain.to_le_bytes());
        w.extend_from_slice(&self.offset.to_le_bytes());
        w.push(self.mon_type);
        w.extend_from_slice(&self.did.to_le_bytes());
        put_packet(out, PKT_TRK, &w);
    }
}

pub struct Rec<'a> {
    pub dt: f64,
    pub tid: u16,
    pub data: &'a [u8],
}

pub fn parse_rec(body: &[u8]) -> Option<Rec<'_>> {
    let mut r = Reader { b: body, bad: false };
    let infolen = r.u16() as usize;
    if r.bad || infolen < 10 || infolen > body.len() - 2 {
        return None;
    }
    let (dt, tid) = (r.f64(), r.u16());
    dt.is_finite().then_some(Rec { dt, tid, data: &body[2 + infolen..] })
}

fn sample(t: &Trk, b: &[u8]) -> f64 {
    let v = match t.fmt {
        1 => return f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
        2 => return f64::from_le_bytes(b[..8].try_into().unwrap()),
        3 => b[0] as i8 as f64,
        4 => b[0] as f64,
        5 => i16::from_le_bytes([b[0], b[1]]) as f64,
        6 => u16::from_le_bytes([b[0], b[1]]) as f64,
        7 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
        8 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
        _ => return f64::NAN,
    };
    v * t.gain + t.offset
}

/// The physical values of a wave record (as many as the data holds).
pub fn samples(t: &Trk, data: &[u8]) -> Vec<f32> {
    let sz = fmt_size(t.fmt);
    if data.len() < 4 || sz == 0 {
        return Vec::new();
    }
    let n = (u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize).min((data.len() - 4) / sz);
    data[4..4 + n * sz].chunks_exact(sz).map(|c| sample(t, c) as f32).collect()
}

/// The physical value of a number record; NaN when the data is short.
pub fn num_value(t: &Trk, data: &[u8]) -> f64 {
    let sz = fmt_size(t.fmt);
    if sz == 0 || data.len() < sz { f64::NAN } else { sample(t, data) }
}

/// The text of a string record.
pub fn str_value(data: &[u8]) -> String {
    let mut r = Reader { b: data, bad: false };
    r.u32();
    r.string()
}

/// Appends a REC packet with the given data part.
pub fn put_rec(out: &mut Vec<u8>, dt: f64, tid: u16, data: &[u8]) {
    let mut b = Vec::with_capacity(12 + data.len());
    b.extend_from_slice(&10u16.to_le_bytes());
    b.extend_from_slice(&dt.to_le_bytes());
    b.extend_from_slice(&tid.to_le_bytes());
    b.extend_from_slice(data);
    put_packet(out, PKT_REC, &b);
}

/// Appends a DEV packet.
pub fn put_dev(out: &mut Vec<u8>, did: u32, typ: &str, name: &str) {
    let mut b = Vec::new();
    b.extend_from_slice(&did.to_le_bytes());
    put_str(&mut b, typ);
    put_str(&mut b, name);
    put_str(&mut b, "");
    put_str(&mut b, "");
    put_packet(out, PKT_DEV, &b);
}
