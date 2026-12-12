# openvital worker: filters in their own process (draft 2, 2026-12-13; VRN's and VitalRecorder's reviews in)

A host (vrnserver, later Vital Recorder) runs the filters of all its beds in a child process,
`openvital --worker`, instead of linking openvital-core. So:

- a fault in a filter (panic, memory error, endless loop, out of memory) ends the worker, not
  the recording; the host starts the worker again;
- a new openvital or openecg is one file to replace: the host is not rebuilt and not restarted;
- the worker computes on several threads (vrnserver's one filter thread holds about 80 beds).

The HTTP server (`openvital` without `--worker`) stays as it is, for the C++ Vital Recorder and
Python.

## Process and pipe

- The host starts `openvital --worker [--threads N]` and keeps it. One connection for the
  life of the worker: the child's stdin (host to worker) and stdout (worker to host).
  No socket name, no port; the same on Windows and Linux; the worker ends when the host
  closes stdin. On Windows the host also puts the worker in a Job Object, so that it ends when
  the host is killed (KILL_ON_JOB_CLOSE; this also ends a worker stuck in a loop that never
  reads stdin), and starts it with CREATE_NO_WINDOW. On macOS the worker is signed with the
  Developer ID (hardened runtime) and sits in the .app (Contents/MacOS); it is updated with
  the app, not in place.
- stdout carries frames only. At start the worker duplicates fd 1 to a private handle for its
  frames and points fd 1 at stderr (SetStdHandle on Windows), so a `println!` anywhere,
  openecg or a dependency included, goes to the log. A test filter that prints checks this. The host reads stdout and stderr on two threads
  of their own and keeps both drained.
- `--threads` defaults to the number of cores minus one, at most 16. A bed always computes on
  the same thread (bed id modulo threads), so its packets are handled in order.
- More than one worker is possible (e.g. one per 100 beds); the protocol does not change.

## Frames

Every message, both ways, is one frame, little-endian:

| bytes | field |
|---|---|
| 1 | type |
| 4 | bed (u32, chosen by the host; 0 for messages about the worker) |
| 4 | body length n (u32, at most 1 MiB; a longer frame is a fault of the sender) |
| n | body |

Host to worker:

| type | name | body |
|---|---|---|
| 1 | HELLO | JSON `{"protocol": 1}` |
| 2 | OPEN | JSON, see below; a bed id already open is closed first |
| 3 | DATA | Vital packets of the bed's stream as the host recorded it (DEV, TRK, REC; others are ignored), see below |
| 4 | CLOSE | empty |
| 5 | STATUS | empty |
| 6 | PING | 8 bytes, echoed |

Worker to host:

| type | name | body |
|---|---|---|
| 129 | HELLO | JSON `{"protocol": 1, "program": "openvital-0.6.0.exe", "target": "x86_64-pc-windows-msvc", "filters_sha256": "...", "openvital": "0.5.0+4dad9eb", "openecg": "0.6.0", "filters": [...]}`; `filters` is filters.json |
| 130 | OUT | Vital packets to add to the bed's stream: DEV and TRK of the outputs (once), REC |
| 131 | STATUS | JSON `{"beds": {"<bed>": {"filters": {"<filter>": "<last message>"}, "busy_s": t, "frames": n, "queued_bytes": n}}, "queued_bytes": n}`; `busy_s`: seconds the bed's current DATA has been computing (0 when idle); `frames`: DATA frames taken. Frames the host left out are counted by the host, per bed, on its /status |
| 132 | ERROR | JSON `{"error": "..."}`, about one bed or (bed 0) the worker |
| 134 | PONG | the PING's 8 bytes |

OPEN:

```json
{"filters": [{"modname": "abp_ppv", "options": {"method": "Philips type"}},
             {"modname": "ecg_beat_noise_detector"}],
 "tid_base": 60001, "did": 1, "dev_name": "openvital", "lag": 1.0}
```

A filter is named by its module name (`abp_ppv`); `filters.abp_ppv` means the same.
Everything but `filters` is optional, with these defaults (`stream::Config`). Option values
may be text, as a host's config gives them: numbers written as text are read as numbers.
vrnserver uses a new bed id at every OPEN (re-OPEN = CLOSE of the old id, OPEN of a new one). A filter that is
not built in, or bad options, gives ERROR for the bed and the other filters run.

DATA is the bed's stream after the host has taken it in: one track-id space per bed (the
host's ids), DEV and TRK packets as the host defines the tracks, and only records it accepted.
Not the units' raw frames: a bed can have several sources, and a unit chooses new track ids
at every boot. So the worker never sees a unit reboot. After every OPEN (also after a worker
restart) the host sends the DEV and TRK packets of the bed's tracks before any REC.

The worker answers DATA with OUT only when there is output; there is no reply per DATA.

Output times are the bed's record times, and they lag: a window is computed once records past
its end have come, so an output is up to one filter interval (40 s for abp_ppv) older than
the newest record. vrnserver takes OUT in as the source "openvital" (a new boot at every OPEN).
When the bed's file is closed (the patient leaves) before the last windows are computed, those
outputs are lost; what the recorder does with records older than a closed file is to be checked
on the vrnserver side.

## Order, load, faults

- Frames of one bed are handled in the order sent. Beds do not wait for each other.
- Load: the host keeps, per worker, the bytes written and not yet taken by the worker small
  (a bounded queue, e.g. 32 MiB). When it is full the host leaves DATA out, as vrnserver's
  filter queue does now, and counts the bytes. A bed that lost a frame is opened again: the
  host sends OPEN and the bed's DEV/TRK before its next records (a lost frame may have held
  track definitions). Recording is never held up.
- A panic in a filter is caught in the worker (BedStream catches it per window). A panic
  elsewhere in a bed's stream is caught per bed: the worker starts that bed's stream again
  from its OPEN and the last DEV/TRK packet of each device and track it has seen, sends ERROR
  with `"reopen": false`, and the other beds go on. The frame's records and the filters' state
  are lost. ERROR with `"reopen": true` (a bed not open, or one that could not start again)
  asks the host to OPEN it.
- A bed stuck in a filter: the reading thread answers PING, so PING alone does not see it.
  The host asks STATUS every 5 s; a bed with `busy_s` over 30 is closed and opened again (its
  thread is still stuck, so its frames wait), and if it stays stuck for 120 s the worker is
  replaced as below.
- Liveness: the host sends PING every 5 s. No PONG for 15 s, or the worker exits: the host
  kills it, starts a new one (waiting 1, 2, 4 ... up to 60 s between starts), sends HELLO and
  OPEN for every bed again. The filters' state is lost; outputs resume after one filter
  interval, as after plugging in a monitor.

## Update without restarting the host

1. The new program is put next to the old one under its own name
   (`openvital-0.6.0.exe`): Windows does not let a running program be replaced, and the
   name says what runs.
2. The administrator changes the host's own setting, which is read when saved (vrnserver.yaml,
   like its ota section):
   `openvital: {program: C:/vrnserver/openvital/openvital-0.6.0.exe, sha256: "...", threads: 4}`.
   The host checks the file, starts the new worker and sends HELLO. Which filters a bed runs
   stays in vr.conf (`[FILT/...]`). Not from VitalServer in protocol 1: a program fetched and
   run on a remote word needs a signature (ed25519, as the OTA firmware), not a SHA-256 written
   in the same setting.
3. If HELLO answers with protocol 1 within 10 s, the host sends OPEN for every bed to the new
   worker, sends DATA there from then on and closes the old worker's stdin. Otherwise it keeps
   the old worker, or (none yet) its fallback: no filters in vrnserver, in-process filters in
   Vital Recorder; and it reports the failure.
4. Outputs pause for one filter interval per bed, as above.

## In openvital (2026-12-13)

- `stream::BedStream::with_options`: options per filter.
- `openvital --worker [--threads N]` (`crates/openvital-server/src/worker.rs`): the frame loop,
  bed threads, catch_unwind per bed, versions in HELLO (`build.rs`: openvital from
  pyproject.toml and git, openecg from Cargo.lock). PING and STATUS are answered by the reading
  thread at once, not after the DATA queued before them. On end of stdin the worker computes
  the frames it has taken, sends their OUT and exits 0.
- `tests/worker.rs`: HELLO, OPEN with options, DATA of two beds, a bed that panics, a bed
  never opened, a filter that does not exist, PING, STATUS, every DATA printing to stdout;
  each bed's OUT equals the in-process BedStream's.
- `examples/vitalfilter` with `OPENVITAL_WORKER=PROGRAM` replays a .vital file through the
  worker: on a 3.2-h case with six filters (abp_ppv, ecg_qrs_detector, ecg_beat_noise_detector,
  sv_dlapco, ecg_hrv, pleth_ptt) the 147,398 output records equal the in-process ones; 67 s
  either way.
- Type-checked for x86_64-pc-windows-gnu; not yet run on Windows.

## Decided with VRN

- No in-process fallback in vrnserver: without a worker (not set, or failing), filters are off
  and recording goes on. vrnserver no longer links openvital-core; tests use the worker.
- The host shows on /status: the worker's program and versions (from HELLO), bytes left out,
  restarts.

## Decided with VitalRecorder

- vr-rs (vrgui) moves to the same worker after it has run a while in vrnserver, keeping
  openvital-core in process as its fallback (and its HTTP path for Python filters).
- A host takes a worker program only from its own installer or its administrator, or signed
  with a vitaldb key whose public key is built into the host; never a downloaded file vouched
  for by a hash alone.

## Open questions

- Filters written in Python (not built in): the worker could pass them to
  other filter server (`--forward URL`) as the HTTP server does; not in protocol 1.
