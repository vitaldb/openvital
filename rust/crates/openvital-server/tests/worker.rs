//! `openvital --worker` over its pipe: what a host sees (protocol: rust/docs/worker.md).
use openvital_core::stream::{BedStream, Config};
use openvital_core::vital::{self, Trk};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::process::{Command, Stdio};

fn art(t: f64) -> f64 {
    let ph = (t * 1.2) % 1.0;
    let beat = (-((ph - 0.25) / 0.12).powi(2)).exp() + 0.35 * (-((ph - 0.6) / 0.15).powi(2)).exp();
    80.0 + 40.0 * (1.0 + 0.08 * (2.0 * std::f64::consts::PI * 0.25 * t).sin()) * beat
}

/// The bed's stream as DATA bodies: the track, then one second of ART per frame.
fn stream(secs: usize) -> Vec<Vec<u8>> {
    let mut first = Vec::new();
    Trk { tid: 3, rec_type: vital::TYPE_WAV, fmt: 5, name: "ART".into(), unit: "mmHg".into(), srate: 100.0, gain: 0.01, mon_type: vital::MON_IABP_WAV, did: 1, ..Default::default() }.encode_into(&mut first);
    let mut out = vec![first];
    for sec in 0..secs {
        let mut b = 100u32.to_le_bytes().to_vec();
        for i in 0..100 {
            b.extend_from_slice(&((art(sec as f64 + i as f64 / 100.0) * 100.0).round() as i16).to_le_bytes());
        }
        let mut f = Vec::new();
        vital::put_rec(&mut f, 1_800_000_000.0 + sec as f64, 3, &b);
        out.push(f);
    }
    out
}

fn frame(w: &mut impl Write, typ: u8, bed: u32, body: &[u8]) {
    w.write_all(&[typ]).unwrap();
    w.write_all(&bed.to_le_bytes()).unwrap();
    w.write_all(&(body.len() as u32).to_le_bytes()).unwrap();
    w.write_all(body).unwrap();
}

#[test]
fn beds_through_the_worker() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_openvital"))
        .args(["--worker", "--threads", "2"])
        .env("OPENVITAL_WORKER_TEST_PRINT", "1") // every DATA prints: it must not reach the frames
        .env("OPENVITAL_WORKER_TEST_PANIC", "7:6") // bed 7 panics on its 6th frame
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let reader = std::thread::spawn(move || {
        let mut frames = Vec::new();
        let mut head = [0u8; 9];
        while stdout.read_exact(&mut head).is_ok() {
            let n = u32::from_le_bytes(head[5..9].try_into().unwrap()) as usize;
            assert!(n <= 1 << 20, "frame of {n} bytes: the stream is broken");
            let mut body = vec![0u8; n];
            stdout.read_exact(&mut body).unwrap();
            frames.push((head[0], u32::from_le_bytes(head[1..5].try_into().unwrap()), body));
        }
        frames
    });
    let opens = [
        (1u32, json!({"filters": [{"modname": "abp_ppv", "options": {"method": "Philips type"}}]})),
        (2, json!({"filters": [{"modname": "abp_ppv"}], "tid_base": 61001})),
        (3, json!({"filters": [{"modname": "no_such_filter"}]})),
        (7, json!({"filters": [{"modname": "abp_ppv"}]})),
    ];
    let data = stream(50);
    {
        let mut w = std::io::BufWriter::new(child.stdin.take().unwrap());
        frame(&mut w, 1, 0, br#"{"protocol":1}"#);
        for (bed, o) in &opens {
            frame(&mut w, 2, *bed, o.to_string().as_bytes());
        }
        for f in &data {
            frame(&mut w, 3, 1, f);
            frame(&mut w, 3, 2, f);
        }
        for f in &data {
            frame(&mut w, 3, 7, f);
        }
        frame(&mut w, 3, 9, &data[0]); // never opened
        frame(&mut w, 6, 0, b"12345678");
        frame(&mut w, 5, 0, b"");
    } // stdin closed: the worker finishes what it has and ends
    let frames = reader.join().unwrap();
    assert!(child.wait().unwrap().success());

    let of = |t: u8| frames.iter().filter(move |f| f.0 == t);
    let hello: Value = serde_json::from_slice(&of(129).next().expect("HELLO").2).unwrap();
    assert_eq!(hello["protocol"], 1);
    assert!(hello["openecg"].as_str().unwrap().starts_with("0.6"), "{}", hello["openecg"]);
    assert!(hello["filters"].as_array().unwrap().iter().any(|f| f["modname"] == "ecg_beat_noise_detector"));
    assert_eq!(of(134).next().expect("PONG").2, b"12345678");
    let status: Value = serde_json::from_slice(&of(131).next().expect("STATUS").2).unwrap();
    assert!(status["beds"].get("1").is_some(), "{status}");
    let errors: BTreeMap<u32, Value> = of(132).map(|f| (f.1, serde_json::from_slice(&f.2).unwrap())).collect();
    assert_eq!(errors.keys().copied().collect::<Vec<_>>(), [3, 7, 9], "{errors:?}");
    assert_eq!(errors[&3]["reopen"], false);
    assert_eq!(errors[&7]["reopen"], false); // panicked, started again by itself
    assert_eq!(errors[&9]["reopen"], true); // not open

    // each bed's OUT is what the same stream gives in process
    for (bed, o) in &opens[..2] {
        let got: Vec<u8> = of(130).filter(|f| f.1 == *bed).flat_map(|f| f.2.clone()).collect();
        let filters: Vec<(&str, Value)> = o["filters"].as_array().unwrap().iter().map(|f| (f["modname"].as_str().unwrap(), f.get("options").cloned().unwrap_or(json!({})))).collect();
        let cfg = Config { tid_base: o["tid_base"].as_u64().map_or(60001, |v| v as u16), ..Default::default() };
        let mut s = BedStream::with_options(&filters, cfg).unwrap();
        let want: Vec<u8> = data.iter().flat_map(|f| s.push(f).unwrap()).collect();
        assert!(!want.is_empty());
        assert_eq!(got, want, "bed {bed}");
        let names: Vec<String> = vital::split(&got).unwrap().iter().filter(|p| p.0 == vital::PKT_TRK).map(|p| vital::parse_trk(p.1).unwrap().name).collect();
        let recs = vital::split(&got).unwrap().iter().filter(|p| p.0 == vital::PKT_REC).count();
        assert!(names.contains(&"PPV".to_string()) && recs >= 1, "bed {bed}: {names:?}, {recs} records");
    }
    // bed 7 knew its track after the panic: frames 7.. are a stream of 44 s, one PPV window
    let got: Vec<u8> = of(130).filter(|f| f.1 == 7).flat_map(|f| f.2.clone()).collect();
    let mut s = BedStream::new(&["abp_ppv"], Config::default()).unwrap();
    let want: Vec<u8> = std::iter::once(&data[0]).chain(&data[6..]).flat_map(|f| s.push(f).unwrap()).collect();
    assert!(!want.is_empty());
    assert_eq!(got, want, "bed 7");
}
