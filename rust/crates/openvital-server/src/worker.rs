//! `openvital --worker [--threads N]`: the filters of a host's beds in this process, over the
//! host's pipe (stdin from the host, stdout to it). Protocol: rust/docs/worker.md.
use openvital_core::stream::{BedStream, Config};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::Instant;

pub const PROTOCOL: u32 = 1;
const MAX_BODY: usize = 1 << 20;
// host to worker
const HELLO: u8 = 1;
const OPEN: u8 = 2;
const DATA: u8 = 3;
const CLOSE: u8 = 4;
const STATUS: u8 = 5;
const PING: u8 = 6;
// worker to host
const R_HELLO: u8 = 129;
const OUT: u8 = 130;
const R_STATUS: u8 = 131;
const ERROR: u8 = 132;
const PONG: u8 = 134;

type Sink = Arc<Mutex<Box<dyn Write + Send>>>;

#[derive(Default)]
struct BedStatus {
    filters: Vec<(String, String)>,
    busy: Option<Instant>,
    frames: u64,
    queued: u64,
}
type Status = Arc<Mutex<BTreeMap<u32, BedStatus>>>;

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// One frame to the host; the host gone means the end.
fn send(out: &Sink, typ: u8, bed: u32, body: &[u8]) {
    let mut head = [0u8; 9];
    head[0] = typ;
    head[1..5].copy_from_slice(&bed.to_le_bytes());
    head[5..9].copy_from_slice(&(body.len() as u32).to_le_bytes());
    let mut w = lock(out);
    if w.write_all(&head).and_then(|_| w.write_all(body)).and_then(|_| w.flush()).is_err() {
        std::process::exit(0);
    }
}

/// Packets as OUT frames of at most MAX_BODY, cut between packets.
fn send_packets(out: &Sink, bed: u32, pk: &[u8]) {
    let (mut start, mut pos) = (0usize, 0usize);
    while pos + 5 <= pk.len() {
        let n = 5 + u32::from_le_bytes(pk[pos + 1..pos + 5].try_into().unwrap()) as usize;
        if pos + n - start > MAX_BODY && pos > start {
            send(out, OUT, bed, &pk[start..pos]);
            start = pos;
        }
        pos += n;
    }
    if pos > start {
        send(out, OUT, bed, &pk[start..pos.min(pk.len())]);
    }
}

fn error(out: &Sink, bed: u32, msg: &str, reopen: bool) {
    send(out, ERROR, bed, json!({ "error": msg, "reopen": reopen }).to_string().as_bytes());
}

/// stdout becomes the frame channel only: fd 1 (the standard handle on Windows) is pointed at
/// stderr, so whatever prints goes to the log.
#[cfg(unix)]
fn frame_channel() -> std::io::Result<std::fs::File> {
    use std::os::fd::FromRawFd;
    std::io::stdout().flush()?;
    // SAFETY: plain descriptor calls; the new descriptor is owned by the returned File.
    unsafe {
        let fd = libc::dup(1);
        if fd < 0 || libc::dup2(2, 1) < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(std::fs::File::from_raw_fd(fd))
    }
}

#[cfg(windows)]
fn frame_channel() -> std::io::Result<std::fs::File> {
    use std::os::windows::io::FromRawHandle;
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Console::{GetStdHandle, SetStdHandle, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE};
    std::io::stdout().flush()?;
    // SAFETY: the standard handles of this process; the output one is owned by the File from here
    // on (Rust's stdout looks the handle up at every write, so it now writes to stderr).
    unsafe {
        let h = GetStdHandle(STD_OUTPUT_HANDLE);
        if h == INVALID_HANDLE_VALUE || h.is_null() || SetStdHandle(STD_OUTPUT_HANDLE, GetStdHandle(STD_ERROR_HANDLE)) == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(std::fs::File::from_raw_handle(h as _))
    }
}

fn hello() -> Vec<u8> {
    let filters: Value = serde_json::from_str(openvital_core::api::FILTER_LIST).unwrap_or(Value::Null);
    let program = std::env::current_exe().ok().and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned())).unwrap_or_default();
    let sha: String = Sha256::digest(openvital_core::api::FILTER_LIST.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    json!({
        "protocol": PROTOCOL,
        "program": program,
        "target": format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
        "openvital": env!("OPENVITAL_VERSION"),
        "openecg": env!("OPENECG_VERSION"),
        "filters_sha256": sha,
        "filters": filters,
    })
    .to_string()
    .into_bytes()
}

fn status_json(status: &Status) -> Vec<u8> {
    let st = lock(status);
    let mut beds = serde_json::Map::new();
    let mut queued = 0;
    for (bed, s) in st.iter() {
        queued += s.queued;
        let filters: serde_json::Map<String, Value> = s.filters.iter().map(|(f, m)| (f.clone(), Value::from(m.as_str()))).collect();
        let busy = s.busy.map_or(0.0, |t| t.elapsed().as_secs_f64());
        beds.insert(bed.to_string(), json!({ "filters": filters, "busy_s": busy, "frames": s.frames, "queued_bytes": s.queued }));
    }
    json!({ "beds": beds, "queued_bytes": queued }).to_string().into_bytes()
}

fn open(body: &[u8]) -> Result<BedStream, String> {
    let o: Value = serde_json::from_slice(body).map_err(|e| format!("OPEN: {e}"))?;
    let list = o["filters"].as_array().ok_or("OPEN: no 'filters'")?;
    let mut filters = Vec::new();
    for f in list {
        let m = f["modname"].as_str().ok_or("OPEN: a filter without 'modname'")?;
        filters.push((m, f.get("options").cloned().unwrap_or(json!({}))));
    }
    let d = Config::default();
    let cfg = Config {
        tid_base: o["tid_base"].as_u64().map_or(d.tid_base, |v| v as u16),
        did: o["did"].as_u64().map_or(d.did, |v| v as u32),
        dev_name: o["dev_name"].as_str().map_or(d.dev_name, str::to_string),
        lag: o["lag"].as_f64().unwrap_or(d.lag),
    };
    BedStream::with_options(&filters, cfg)
}

/// Test hooks (tests/worker.rs): print on every DATA; panic on one DATA frame of one bed
/// (OPENVITAL_WORKER_TEST_PANIC=BED:FRAME, frames counted from 1).
struct Hooks {
    print: bool,
    panic_at: Option<(u32, u64)>,
}
fn hooks() -> &'static Hooks {
    static H: OnceLock<Hooks> = OnceLock::new();
    H.get_or_init(|| Hooks {
        print: std::env::var_os("OPENVITAL_WORKER_TEST_PRINT").is_some(),
        panic_at: std::env::var("OPENVITAL_WORKER_TEST_PANIC").ok().and_then(|v| {
            let (b, f) = v.split_once(':')?;
            Some((b.parse().ok()?, f.parse().ok()?))
        }),
    })
}

/// A bed: its stream, its OPEN, and the latest DEV and TRK packet of each device and track,
/// so that after a panic its stream can be opened again knowing the bed's tracks.
struct Bed {
    stream: BedStream,
    open: Vec<u8>,
    defs: BTreeMap<(u8, u32), Vec<u8>>,
    frames: u64,
}

impl Bed {
    fn keep_defs(&mut self, pk: &[u8]) {
        let Ok(list) = openvital_core::vital::split(pk) else { return };
        for (typ, body) in list {
            let id = match typ {
                openvital_core::vital::PKT_TRK if body.len() >= 2 => u16::from_le_bytes([body[0], body[1]]) as u32,
                openvital_core::vital::PKT_DEV if body.len() >= 4 => u32::from_le_bytes(body[..4].try_into().unwrap()),
                _ => continue,
            };
            let mut p = vec![typ];
            p.extend_from_slice(&(body.len() as u32).to_le_bytes());
            p.extend_from_slice(body);
            self.defs.insert((typ, id), p);
        }
    }
    /// A new stream from the OPEN and the definitions (DEV before TRK).
    fn reopen(&mut self) -> Result<(), String> {
        self.stream = open(&self.open)?;
        let mut defs: Vec<&Vec<u8>> = self.defs.values().collect();
        defs.sort_by_key(|p| p[0] != openvital_core::vital::PKT_DEV);
        let pk: Vec<u8> = defs.into_iter().flatten().copied().collect();
        self.stream.push(&pk).map(|_| ())
    }
}

fn bed_thread(rx: mpsc::Receiver<(u8, u32, Vec<u8>)>, out: Sink, status: Status) {
    let mut beds: HashMap<u32, Bed> = HashMap::new();
    for (typ, bed, body) in rx {
        match typ {
            OPEN => {
                beds.remove(&bed);
                match open(&body) {
                    Ok(s) => {
                        let filters = s.messages().iter().map(|(f, m)| (f.to_string(), m.to_string())).collect();
                        beds.insert(bed, Bed { stream: s, open: body, defs: BTreeMap::new(), frames: 0 });
                        let mut st = lock(&status);
                        let e = st.entry(bed).or_default();
                        e.filters = filters;
                    }
                    Err(e) => {
                        lock(&status).remove(&bed);
                        error(&out, bed, &e, false);
                    }
                }
            }
            CLOSE => {
                beds.remove(&bed);
                lock(&status).remove(&bed);
            }
            DATA => {
                if let Some(e) = lock(&status).get_mut(&bed) {
                    e.busy = Some(Instant::now());
                    e.queued = e.queued.saturating_sub(body.len() as u64);
                }
                let Some(b) = beds.get_mut(&bed) else {
                    lock(&status).remove(&bed);
                    error(&out, bed, "bed not open", true);
                    continue;
                };
                b.keep_defs(&body);
                b.frames += 1;
                let frame_no = b.frames;
                let s = &mut b.stream;
                let ret = catch_unwind(AssertUnwindSafe(|| {
                    let h = hooks();
                    if h.print {
                        println!("a filter printed this");
                    }
                    if h.panic_at == Some((bed, frame_no)) {
                        panic!("test panic in bed {bed}");
                    }
                    s.push(&body)
                }));
                let filters: Vec<(String, String)> = b.stream.messages().iter().map(|(f, m)| (f.to_string(), m.to_string())).collect();
                match ret {
                    Ok(Ok(pk)) => {
                        if !pk.is_empty() {
                            send_packets(&out, bed, &pk);
                        }
                    }
                    Ok(Err(e)) => error(&out, bed, &e, false),
                    Err(_) => {
                        // a stream left half way: the bed starts again with its tracks; this
                        // frame's records are lost, and the filters' state
                        match b.reopen() {
                            Ok(()) => error(&out, bed, "the bed's filters failed (panic); its stream started again", false),
                            Err(e) => {
                                beds.remove(&bed);
                                lock(&status).remove(&bed);
                                error(&out, bed, &format!("the bed's filters failed (panic) and it could not start again ({e}); open it again"), true);
                                continue;
                            }
                        }
                    }
                }
                if let Some(e) = lock(&status).get_mut(&bed) {
                    e.busy = None;
                    e.frames += 1;
                    e.filters = filters;
                }
            }
            _ => {}
        }
    }
}

pub fn run(threads: usize) -> ! {
    let frames = match frame_channel() {
        Ok(f) => f,
        Err(e) => {
            eprintln!("openvital worker: no frame channel ({e})");
            std::process::exit(2);
        }
    };
    let out: Sink = Arc::new(Mutex::new(Box::new(std::io::BufWriter::new(frames))));
    let status: Status = Default::default();
    let threads = threads.max(1);
    let (txs, joins): (Vec<mpsc::Sender<(u8, u32, Vec<u8>)>>, Vec<_>) = (0..threads)
        .map(|i| {
            let (tx, rx) = mpsc::channel();
            let (out, status) = (out.clone(), status.clone());
            let join = std::thread::Builder::new().name(format!("beds{i}")).spawn(move || bed_thread(rx, out, status)).expect("thread");
            (tx, join)
        })
        .unzip();
    // the host closed the pipe: the frames already taken are computed and sent, then the end
    let end = move |txs: Vec<mpsc::Sender<(u8, u32, Vec<u8>)>>| -> ! {
        drop(txs);
        for j in joins {
            let _ = j.join();
        }
        std::process::exit(0);
    };
    eprintln!("openvital worker: protocol {PROTOCOL}, {threads} threads, openvital {}, openecg {}", env!("OPENVITAL_VERSION"), env!("OPENECG_VERSION"));
    let mut stdin = std::io::stdin().lock();
    loop {
        let mut head = [0u8; 9];
        if stdin.read_exact(&mut head).is_err() {
            end(txs);
        }
        let typ = head[0];
        let bed = u32::from_le_bytes(head[1..5].try_into().unwrap());
        let n = u32::from_le_bytes(head[5..9].try_into().unwrap()) as usize;
        if n > MAX_BODY {
            eprintln!("openvital worker: frame of {n} bytes; the stream is lost");
            error(&out, 0, &format!("frame of {n} bytes (at most {MAX_BODY})"), false);
            std::process::exit(3);
        }
        let mut body = vec![0u8; n];
        if stdin.read_exact(&mut body).is_err() {
            end(txs);
        }
        match typ {
            HELLO => send(&out, R_HELLO, 0, &hello()),
            PING => send(&out, PONG, bed, &body),
            STATUS => send(&out, R_STATUS, 0, &status_json(&status)),
            OPEN | DATA | CLOSE => {
                match typ {
                    OPEN => {
                        lock(&status).entry(bed).or_default();
                    }
                    DATA => {
                        if let Some(e) = lock(&status).get_mut(&bed) {
                            e.queued += n as u64;
                        }
                    }
                    _ => {}
                }
                // a bed always on the same thread, so its frames keep their order
                let _ = txs[bed as usize % threads].send((typ, bed, body));
            }
            _ => error(&out, bed, &format!("unknown frame type {typ}"), false),
        }
    }
}
