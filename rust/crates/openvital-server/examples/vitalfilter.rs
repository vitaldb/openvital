//! Runs filters over a .vital file as a packet stream and prints what they add:
//!   cargo run --release --example vitalfilter -- FILE.vital abp_ppv sv_dlapco ...
//! The file's packets are pushed in pieces of 64 kB, as frames would arrive: track infos
//! first, then the records in time order. (A file need not keep that order: a re-saved one
//! can hold each track's records together, which no monitor sends.)
//! OPENVITAL_WORKER=PROGRAM: the same pieces go through `PROGRAM --worker` as DATA frames of
//! one bed (rust/docs/worker.md) instead of an in-process BedStream.
use flate2::read::GzDecoder;
use openvital_core::stream::{BedStream, Config};
use openvital_core::vital;
use std::collections::BTreeMap;
use std::io::Read;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mods: Vec<&str> = args[2..].iter().map(String::as_str).collect();
    let mut raw = Vec::new();
    GzDecoder::new(std::fs::File::open(&args[1]).expect("file")).read_to_end(&mut raw).expect("gzip");
    assert_eq!(&raw[..4], b"VITA");
    let hlen = u16::from_le_bytes([raw[8], raw[9]]) as usize;
    let body = &raw[10 + hlen..];
    let mut bed = BedStream::new(&mods, Config::default()).expect("filters");
    let mut worker = std::env::var("OPENVITAL_WORKER").ok().map(|prog| Worker::start(&prog, &mods));
    // the packets: others in file order, then records by time (stable)
    let (mut pos, mut n_in) = (0usize, 0usize);
    let (mut other, mut recs): (Vec<&[u8]>, Vec<(f64, &[u8])>) = (Vec::new(), Vec::new());
    while pos + 5 <= body.len() {
        let n = u32::from_le_bytes(body[pos + 1..pos + 5].try_into().unwrap()) as usize;
        if pos + 5 + n > body.len() {
            break;
        }
        let pkt = &body[pos..pos + 5 + n];
        match (pkt[0] == vital::PKT_REC).then(|| vital::parse_rec(&pkt[5..])).flatten() {
            Some(r) => recs.push((r.dt, pkt)),
            None => other.push(pkt),
        }
        pos += 5 + n;
        n_in += 1;
    }
    recs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let stream: Vec<u8> = other.into_iter().chain(recs.into_iter().map(|r| r.1)).flatten().copied().collect();
    // whole packets per push, about 64 kB each
    let mut out = Vec::new();
    let t = std::time::Instant::now();
    // OPENVITAL_PIECE=BYTES: the size of a push (default 64 kB)
    let piece: usize = std::env::var("OPENVITAL_PIECE").ok().and_then(|v| v.parse().ok()).unwrap_or(65536);
    let (mut pos, mut start) = (0usize, 0usize);
    // OPENVITAL_PIECE_PACKETS=N: N packets a push instead
    let per: usize = std::env::var("OPENVITAL_PIECE_PACKETS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut count = 0usize;
    while pos + 5 <= stream.len() {
        pos += 5 + u32::from_le_bytes(stream[pos + 1..pos + 5].try_into().unwrap()) as usize;
        count += 1;
        if (per == 0 && pos - start >= piece) || (per > 0 && count % per == 0) {
            // OPENVITAL_BY_TRACK=1: each track's records of the piece in a push of their own
            // (as a host that forwards per track would)
            let parts: Vec<Vec<u8>> = if std::env::var_os("OPENVITAL_BY_TRACK").is_some() {
                let mut by: BTreeMap<u16, Vec<u8>> = BTreeMap::new();
                let mut q = start;
                while q < pos {
                    let n = 5 + u32::from_le_bytes(stream[q + 1..q + 5].try_into().unwrap()) as usize;
                    let tid = if stream[q] == vital::PKT_REC { vital::parse_rec(&stream[q + 5..q + n]).map_or(0, |r| r.tid) } else { 0 };
                    by.entry(tid).or_default().extend_from_slice(&stream[q..q + n]);
                    q += n;
                }
                by.into_values().collect()
            } else {
                vec![stream[start..pos].to_vec()]
            };
            for part in parts {
                match worker.as_mut() {
                    Some(w) => w.data(&part),
                    None => out.extend(bed.push(&part).expect("push")),
                }
            }
            start = pos;
        }
    }
    let mut status = None;
    match worker.take() {
        Some(w) => {
            let (o, st) = w.finish(&stream[start..pos]);
            out = o;
            status = Some(st);
        }
        None => out.extend(bed.push(&stream[start..pos]).expect("push")),
    }
    let secs = t.elapsed().as_secs_f64();
    let mut names = BTreeMap::new();
    let mut stats: BTreeMap<u16, (usize, f64, f64, f64, f64)> = BTreeMap::new();
    for (typ, b) in vital::split(&out).expect("output") {
        if typ == vital::PKT_TRK {
            let trk = vital::parse_trk(b).unwrap();
            names.insert(trk.tid, (trk.name, trk.rec_type));
        } else if typ == vital::PKT_REC {
            let r = vital::parse_rec(b).unwrap();
            let e = stats.entry(r.tid).or_insert((0, f64::MAX, f64::MIN, f64::MAX, f64::MIN));
            e.0 += 1;
            e.1 = e.1.min(r.dt);
            e.2 = e.2.max(r.dt);
            if names[&r.tid].1 == vital::TYPE_NUM {
                let v = f32::from_le_bytes(r.data[..4].try_into().unwrap()) as f64;
                e.3 = e.3.min(v);
                e.4 = e.4.max(v);
            }
        }
    }
    // OPENVITAL_DUMP=FILE: every output record as "tid dt value", to compare two builds
    if let Ok(path) = std::env::var("OPENVITAL_DUMP") {
        let mut txt = String::new();
        for (typ, b) in vital::split(&out).expect("output") {
            if typ == vital::PKT_REC {
                let r = vital::parse_rec(b).unwrap();
                let v = match names[&r.tid].1 {
                    vital::TYPE_NUM => format!("{}", f32::from_le_bytes(r.data[..4].try_into().unwrap())),
                    vital::TYPE_STR => vital::str_value(r.data),
                    _ => format!("wav{}", r.data.len()),
                };
                txt.push_str(&format!("{} {:.3} {}\n", names[&r.tid].0, r.dt, v));
            }
        }
        std::fs::write(path, txt).expect("dump");
    }
    let count = |t: u8| vital::split(&out).unwrap().iter().filter(|p| p.0 == t).count();
    println!("out: {} track infos, {} records", count(vital::PKT_TRK), count(vital::PKT_REC));
    println!("{} packets in ({:.1} MB), {:.1} kB out, {:.2} s", n_in, body.len() as f64 / 1e6, out.len() as f64 / 1e3, secs);
    for (tid, (name, typ)) in &names {
        match stats.get(tid) {
            Some(s) if *typ == vital::TYPE_NUM => println!("  {tid} {name}: {} records over {:.0} s, values {:.2} to {:.2}", s.0, s.2 - s.1, s.3, s.4),
            Some(s) => println!("  {tid} {name}: {} records over {:.0} s", s.0, s.2 - s.1),
            None => println!("  {tid} {name}: no records"),
        }
    }
    match status {
        Some(st) => println!("{st}"),
        None => println!("{:?}", bed.messages()),
    }
}

/// `PROGRAM --worker` with one bed; its frames are read on a thread of their own.
struct Worker {
    child: std::process::Child,
    stdin: std::io::BufWriter<std::process::ChildStdin>,
    reader: std::thread::JoinHandle<(Vec<u8>, String)>,
}

fn frame(w: &mut impl std::io::Write, typ: u8, bed: u32, body: &[u8]) {
    w.write_all(&[typ]).unwrap();
    w.write_all(&bed.to_le_bytes()).unwrap();
    w.write_all(&(body.len() as u32).to_le_bytes()).unwrap();
    w.write_all(body).unwrap();
}

impl Worker {
    fn start(prog: &str, mods: &[&str]) -> Worker {
        use std::process::{Command, Stdio};
        let mut child = Command::new(prog).arg("--worker").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().expect("worker");
        let mut out = child.stdout.take().unwrap();
        let reader = std::thread::spawn(move || {
            let (mut pk, mut status) = (Vec::new(), String::new());
            let mut head = [0u8; 9];
            while out.read_exact(&mut head).is_ok() {
                let mut body = vec![0u8; u32::from_le_bytes(head[5..9].try_into().unwrap()) as usize];
                out.read_exact(&mut body).expect("frame");
                match head[0] {
                    130 => pk.extend(body),
                    131 => status = String::from_utf8_lossy(&body).into_owned(),
                    132 => eprintln!("worker error: {}", String::from_utf8_lossy(&body)),
                    _ => {}
                }
            }
            (pk, status)
        });
        let mut stdin = std::io::BufWriter::new(child.stdin.take().unwrap());
        let filters: Vec<_> = mods.iter().map(|m| serde_json::json!({ "modname": m })).collect();
        frame(&mut stdin, 2, 1, serde_json::json!({ "filters": filters }).to_string().as_bytes());
        Worker { child, stdin, reader }
    }
    fn data(&mut self, pk: &[u8]) {
        frame(&mut self.stdin, 3, 1, pk);
    }
    /// The last piece, STATUS, the pipe closed: all OUT and the status.
    fn finish(mut self, pk: &[u8]) -> (Vec<u8>, String) {
        if !pk.is_empty() {
            self.data(pk);
        }
        frame(&mut self.stdin, 5, 0, b"");
        drop(self.stdin);
        let r = self.reader.join().unwrap();
        self.child.wait().unwrap();
        r
    }
}
