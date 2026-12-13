# openvital in Rust (stage 3: every filter)

A filter server for many beds, speaking the openvital filter protocol (`GET /`,
`POST /<modname>` with gzip JSON in and out; `python -m openvital` serves the same), and a
worker for hosts that run the filters of their beds in a child process (`openvital --worker`,
vital packets over its pipe: [docs/worker.md](docs/worker.md)).
A filter is named by its module name (`abp_ppv`); the module path of older configs
(`filters.abp_ppv`, `filters/abp_ppv`) means the same.

- `crates/openvital-core` - signal helpers (`dsp.rs`), QRS detection and the AFib rule
  (QRS detection, QRS width and the AFib rules come from the crate `openecg-core` of the openecg repository, the same code the Python package openecg runs), the filters (`filters/`), and the
  request layer (`api.rs`: parsed request in, the response JSON out).
  No global state: a filter that carries values between calls takes them in a state struct.
- `crates/openvital-py` - the Python binding: the extension module `openvital._core`
  (PyO3, one abi3 build for every Python >= 3.8). The filters of the Python package call it,
  so there is one implementation of each filter (see "The Python package" below).
- `crates/openvital-server` - HTTP server; its program is `openvital` (`openvital.exe`). Filters with state (`abp_ppv`, `pleth_pvi`,
  `pleth_dpop`, `pleth_spi`, `pkpd_3comp`, `ecg_qrs_detector`, `ecg_beat_noise_detector`) get a session keyed by (filter, `invokeid`); sessions idle
  for an hour are dropped. So `invokeid` must be unique per bed and filter instance.
  The other filters need no session.

Every filter of openvital is built in: `abp_ppv`, `pleth_pvi`, `pleth_dpop`,
`pleth_spi`, `pleth_ptt`, `ecg_hrv`, `ecg_qrs_detector`, `eeg_fft`, `pkpd_3comp`,
`resp_compliance`, `nirs_cox`, `ecg_mtwa`, `ecg_annotator`, and the model filters `abp_hpi`,
`sv_dlapco`, `ecg_classifier`, `ecg_beat_noise_detector`. Four exist only here, with no
Python reference: `abp_auc65`, `edi`, `ecg_qtc` and `ecg_af_burden` (see the main README;
`ecg_qtc` and `ecg_af_burden` use openecg's codec_v7 network). An input marked
`"optional": true` in `filters.json` may be missing (an empty track is given); a window runs
when at least one input is there.
Not yet: the `/fhir/...` endpoints.

The model filters need no ML runtime. `nn.rs` has the few 1-D layers their networks use
(convolution, batch normalisation, pooling, linear, the attention of the non-local block), in
float32 as torch and keras compute, and the weights are embedded in the binary from
`crates/openvital-core/weights/*.ovw` (1.7 MB). `parity/export_weights.py` writes those files
from `parity/pyfilters/*.pth` and `*.h5` - rerun it when a model changes (once in an
environment with torch, once in one with keras). `parity/quantize_weights.py` then stores two
of them smaller; the core turns them back into float32 when it loads them:
`abp_hpi.ovw` as float16 (`f16`), `sv_dlapco.ovw` as int8 per output channel except the
demographic layer `fnn.` (`int8 fnn.`; 0.62 MB instead of 1.10 MB as float16).

`GET /` returns `crates/openvital-core/filters.json`. It is also where the Python package
takes each filter's `cfg` from. It was written from the `cfg` of the Python reference
implementations by `parity/dump_cfgs.py` - rerun that after changing a cfg there.

## Build and run

    CARGO_TARGET_DIR=~/data/openvital-rs-target cargo build --release   # keep target/ off /mnt/tank
    ~/data/openvital-rs-target/release/openvital 3000 0.0.0.0

The worker's HELLO names the build: `openvital` is the package version and the git commit.
A build from a source without `.git` (an archive) takes the commit from `OPENVITAL_GIT_REV`.

## The Python package

`pip install openvital` installs the same core as `openvital._core`. A built-in filter
module is two lines (`openvital/filters/abp_ppv.py`):

    from openvital._builtin import bind
    cfg, run = bind(__name__)

`cfg` and `run(inp, opt, cfg)` behave as before, so `python -m openvital` (legacy and FHIR
API), vitaldb's `run_filter` and direct callers need no change, and no longer need scipy,
torch or tensorflow. A filter's state between calls is a `Session` of the core, kept in the
caller's `cfg['state']`. Inputs may be lists or numpy arrays; None and NaN are missing samples.

    VIRTUAL_ENV=~/venvs/openvital-fm maturin develop --release        # build into openvital/ of a checkout
    maturin build --release --zig --compatibility manylinux2014 -o DIR   # wheels (also --target
                                                                          # aarch64-unknown-linux-gnu, x86_64-pc-windows-gnu)

The Python implementations the filters were ported from are kept in `parity/pyfilters/`
(with their model files) as the reference of the parity tests. They are not part of the
package. `tests/test_filters.py` runs on the package, and with `OPENVITAL_TEST_REF=1` on the
reference. `parity_all.py` and `parity_edge.py` take `binding` in place of the server URL to
compare the package, instead of the server, with the reference.

## Filters that are not built in

`python -m openvital` speaks the same protocol, so a client cannot tell the servers apart. A
filter that is not built in here - any filter a user wrote in Python - is passed on to such a
server running next to this one:

    python -m openvital 3001 127.0.0.1 [FILTER_FOLDER] &
    openvital 3000 0.0.0.0 --forward http://127.0.0.1:3001

`GET /` then lists the built-in filters followed by those only the other server has, and a
`POST` for one of the latter is forwarded unchanged (request, answer and status code).
A filter that exists on both sides is computed here. Without `--forward` (old name
`--python`), a filter that is not built in answers 503, as `python -m openvital` does for a
filter it could not load.

`openvital --version` prints the build (as the worker's HELLO names it). An argument it does not
know is an error (exit 2, with the usage), not a server started on the default port.

## Same numbers as the Python library

Since the fixes of 2026-12-12 the Python library and this port compute the same thing; the
differences listed in the stage-2 version of this file are gone:

- `openvital.band_pass` filters with second-order sections, as here (the (b, a) form was
  unstable: largest pole radius 1.033 for 0.1-0.5 Hz at 100 Hz, 1.007 for 0.5-15 Hz at
  500 Hz, 1.001 for 0.01-100 Hz at 500 Hz). Both start each section from its steady state in
  closed form, so a constant input gives exactly zero.
- State carried between calls is per (filter, `invokeid`) on both sides: here a session,
  in Python `cfg['state']` from `openvital.StateStore`. `invokeid` must be unique per bed
  and filter instance.
- A record whose value is NaN or infinite is not sent (`openvital.clean_result`, `out.rs`).
- The filter fixes themselves (`pleth_pvi` float envelopes and carried value, `pleth_spi`
  bin, `pleth_ptt` pairing and output order, `ecg_hrv` spectrum and edge beats,
  `ecg_qrs_detector` without beats, `eeg_fft` power in uV2, `nirs_cox` bin edges and
  guards, `pkpd_3comp` syringe change, `resp_compliance` track names) are ported one to one.

## Parity

    python rust/parity/make_cases.py VITAL_DIR NATIVE_DIR 12 20   # test segments from .vital files
    python rust/parity/parity_all.py FILTER NATIVE_DIR [DISTILL_DIR]   # server on :3111
    python rust/parity/parity_abp_ppv.py CASES_DIR 40
    python rust/parity/parity_abp_hpi.py CASES_DIR 20
    python rust/parity/parity_edge.py                             # odd requests
    python rust/parity/load.py NATIVE_DIR                         # throughput per filter
    python rust/parity/impact_and_load.py CASES_DIR               # effect of the band-pass bug

Each case is one bed: its windows go to the server in order under one invokeid, and the
Python filter gets one state dict for the case. The Python result goes through
`openvital.clean_result`, as in the Python server. A window agrees when every number of the
response matches within 1e-6. `parity/sos.py` is an independent scipy band-pass
(`tests/test_filters.py` checks `openvital.band_pass` against scipy).

Results (2026-12-12, after the fixes; VitalDB Open: 12 cases at 500 Hz ECG / pleth and
128 Hz EEG, 20 cases of 100 Hz pieces; `abp_ppv` on 40 cases at 100 Hz):

| filter | windows | agree | note |
|---|---|---|---|
| `abp_ppv` | 13,587 | 100 % | method `Aboy` (the Python reference has only it; the default is `Philips type` since 2026-12-13) |
| `pleth_pvi` | 1,184 | 99.6 % | 5 windows, see below; Python 374 ms per window |
| `pleth_dpop` | 1,280 | 99.3 % | 9 windows, see below; Python 163 ms per window |
| `pleth_spi` | 1,280 | 100 % | |
| `pleth_ptt` | 1,280 | 100 % | |
| `ecg_hrv` | 782 | 100 % | no call fails any more |
| `ecg_qrs_detector` | 1,184 | 99.7 % | 4 windows, see below |
| `eeg_fft` | 400 | 100 % | |
| `pkpd_3comp` | 1,440 | 100 % | 7 models, pump volumes from the cases |
| `nirs_cox` | 24 | 100 % | oximetry made up from the pressure track |
| `resp_compliance` | 480 | 100 % | made-up breaths |
| `ecg_mtwa` | 283 | 100 % | waves compared sample by sample, largest difference 8e-8 |
| `ecg_annotator` | 480 | 99.8 % | 1 window, see below |
| `abp_hpi` | 1,800 | 100 % | `parity_abp_hpi.py`: 20-s windows of adjacent pieces; 592 with a value, all identical |
| `sv_dlapco` | 2,280 | 18.8 % | int8 weights (see above); largest relative difference 2.4e-2; with and without demographics. Against float32 weights on 46,558 20-s windows: SV differs by 0.3 mL on average, 1.3 mL at the 99th percentile, 2.6 mL at most (float16: 0.02 / 0.06 / 0.5 mL) |
| `ecg_classifier` | 480 | 100 % | 16,584 labels; Python side in an environment with keras |
| `ecg_beat_noise_detector` | - | - | not compared since 2026-12-13: replaced by openecg (see the module); the Python reference is the old filter |

The model filters are compared with `TOL=1e-3` (they compute in float32; labels and the
integer HPI must be equal).

Odd requests (`parity_edge.py`, 2026-12-13): 204 cases, 188 agree. Of the 16 that differ, 10 are
`sv_dlapco` (int8 weights, see above), 5 `ecg_beat_noise_detector` (now openecg, not the Python
reference) and one the constant flow / pressure described below.

Throughput (measured 2026-12-11, before the fixes; `load.py`, 300 beds x 2 calls, 64 client threads on the same 64-core machine,
500 Hz waves of the default interval): 447 requests/s for `ecg_hrv` (241 kB bodies, 300 s of
ECG), 1,300 for `ecg_qrs_detector`, 2,100-3,200 for the others; every request answered.

The port follows the Python code statement by statement, including where Python raises
(the server then answers 500, as the Python server does).

JSON floats are parsed with serde_json's `float_roundtrip`: without it a 1-ULP parsing error
moved the first-maximum choice on flat samples and changed PPV in 7 windows.

Where the two sides differ, and why:

- `pleth_dpop` and `pleth_pvi`, under 1 % of windows: the respiratory-rate step picks minima of the pulse
  envelope, which has plateaus equal up to rounding; NumPy's BLAS `dot` and a plain sum
  round them differently. Python with a plain sum instead of `np.dot` gives the Rust values.
- `ecg_qrs_detector`, windows starting with a 10-s gap: Python sometimes emits an
  "AFib = 0" mark for the gap and sometimes not (rounding noise, see above); Rust never
  does. R peaks and QRS widths are identical.
- `ecg_annotator`, 1 window of 480: the P wave lies on a run of equal samples, where the
  wavelet transform is zero up to rounding and its zero crossing falls 2 samples apart.
- An exactly constant ECG, and `resp_compliance` with constant flow and pressure: the
  Python result is rounding noise (spurious R peaks; 1 / compliance around 1e-17).

Found while porting the last six filters, and fixed on the Python side as well:

- `ecg_beat_noise_detector` picked its candidate peaks with scipy's
  `find_peaks(distance=...)`, which ranks peaks with an unstable sort. With equal heights
  (55 of 80 peaks in a 10-s segment of a wave with few distinct levels) the choice depended
  on NumPy's sort, that is on the CPU. Both sides now keep the later of two equal peaks;
  agreement went from 87 % to 100 %.
- `sv_dlapco` failed on an empty wave and on a single sample, and gave a stroke volume for a
  flat line; all three now give no value.
- `abp_hpi` failed when the wave contained a null.

Time per request (one core, HTTP included; Python in parentheses, torch and keras use
several cores): `ecg_classifier` 13 ms (100), `sv_dlapco` 25 ms (28), `ecg_annotator` 6 ms (8),
`ecg_mtwa` 198 ms (395), `abp_hpi` 1 ms, `ecg_beat_noise_detector` 66 ms (26).

## Left as it is, on both sides

Questions of intent rather than of arithmetic - see the report of 2026-12-12:
`pleth_dpop` accepts a beat only when its amplitude is between 20 and 100 (a pressure range,
applied to a pleth in device units); `pleth_spi` scores amplitude against a normal
distribution of mean 1 and SD 0.2; `eeg_fft` removes the baseline with a 91-sample
Savitzky-Golay filter (it takes most of the power below 2 Hz at 128 Hz, and the cut-off
moves with the sampling rate); a failed respiratory-rate estimate is reported as 13 /min;
waves are downsampled to 100 Hz by taking every n-th sample; `abp_hpi` is not predictive
(one BatchNorm layer shared by five convolutions - the port reproduces it as it is).

## Filters on a packet stream

`openvital_core::stream::BedStream` takes a bed's Vital Recorder packets as they arrive
(track infos and records) and returns the packets of the filters' outputs: no JSON, the
windows are cut and the input tracks found as Vital Recorder does, and each bed keeps its
filters' state. vrnserver runs a bed's `[FILT/...]` filters this way.

`ecg_qrs_detector` is the one filter built for a stream: it is called every second with the
last 5 s (interval 5 s, overlap 4 s) and keeps openecg's streaming detector
(`openecg_core::QrsStream`) between calls, so a beat comes out once, 1 to 5 s after it
happened, with openecg's quality marks (SQI; ARTIFACT when its shape matches no recent or
remembered beat or the baseline jumps across it), under every host (Vital Recorder, the server, the Python package, a BedStream).
It has no separate Python implementation; what it finds is measured in the openecg
repository (MIT-BIH, NSTDB).
