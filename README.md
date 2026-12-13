# openvital

Open-source library for biosignal analysis: a Rust core, used by a standalone filter server (`openvital`) and by the Python package. Provides signal processing utilities and clinical algorithm implementations for ECG, arterial blood pressure (ABP), photoplethysmography (PPG), capnography (CO₂), EEG, NIRS, and related vital-signs waveforms.

`openvital` is the successor to [pyvital](https://github.com/vitaldb/pyvital) — same authors, broader scope. Where pyvital focused on ECG, openvital expands to cover the full multi-signal panel of a clinical patient monitor.

QRS detection delegates to [`openecg`](https://pypi.org/project/openecg/) (gradient-thresholded detector validated at micro-F1 = 0.990 on MIT-BIH Arrhythmia DB, 48 records, 100 ms tolerance; openecg-core 0.1.0).

## Installation

```bash
pip install openvital
```

The built-in filters are compiled (Rust) and come inside the wheel, models included:
no scipy, torch or tensorflow is needed. Wheels exist per platform for every Python >= 3.8;
installing from source needs a Rust toolchain.

The standalone `openvital` program runs the filter server on its own (see
[rust/README.md](rust/README.md)): the same filters, the same protocol, nothing else to install.

## Migrating from pyvital

The package and module name changed from `pyvital` to `openvital`; the API is otherwise unchanged.

```python
# before
import pyvital
r_peaks = pyvital.detect_qrs(ecg, srate=500)

# after
import openvital
r_peaks = openvital.detect_qrs(ecg, srate=500)
```

## Core Functions

```python
import openvital

# Interpolate NaN values
data = openvital.interp_undefined(raw_data)

# QRS detection (gradient-thresholded, via openecg)
r_peaks = openvital.detect_qrs(ecg_data, srate=500)

# Blood pressure / pleth peak detection
minlist, maxlist = openvital.detect_peaks(abp_data, srate=100)

# Bandpass filter
filtered = openvital.band_pass(data, srate=500, fl=5, fh=15)

# Resampling
resampled = openvital.resample_hz(data, srate_from=500, srate_to=100)
```

## Filters

Each filter module has a `run(inp, opt, cfg)` function and a `cfg` dict describing its inputs, outputs, and parameters.
The built-in filters below run in the Rust core (`openvital._core`); their modules in
`openvital/filters` only bind `cfg` and `run` to it.

| Module | Description |
|--------|-------------|
| `abp_auc65` | Hypotension burden: MAP each minute from the clean beats of the arterial wave (flushes, blood samples, disconnected or damped lines left out), else the last non-invasive MAP (15 min at most); area under 65 mmHg (option `threshold`), minutes below and time-weighted average from the start of the bed |
| `abp_hpi` | Hypotension Prediction Index from arterial blood pressure |
| `abp_ppv` | Pulse Pressure Variation from arterial blood pressure, every 8 s. Option `method`: `Philips type` (default since 2026-12-13; 4 × 8 s blocks as the IntelliVue numeric was found to be computed; a reconstruction, PPV only) or `Aboy` (with SPV and respiratory rate) |
| `ecg_af_burden` | Atrial fibrillation every 30 s from openecg's codec_v7 rhythm head on clean 10-s parts; AF burden (% of decided time), ventricular rate in AF, AF onset / offset events |
| `ecg_annotator` | ECG waveform annotation using wavelets |
| `ecg_beat_noise_detector` | Beat type (N, V, P paced, F fusion, U unknown or low quality) and noise intervals from openecg's streaming detector (SQI, artifact check) and its codec_v7 network; supraventricular beats are not told apart. Every 8 s; beats 1.5–4 s after they happened, noise intervals 7 s |
| `ecg_classifier` | ECG rhythm and beat classification |
| `ecg_hrv` | Heart Rate Variability analysis |
| `ecg_mtwa` | Microvolt T-Wave Alternans detection |
| `ecg_qrs_detector` | R peaks, QRS width and rule-based AFib from openecg's streaming detector, with a signal quality index (SQI) and an artifact flag per beat; called every second, a beat is given once, 1–5 s after it happened |
| `ecg_qtc` | QT, QTcB (Bazett) and QTcF (Fridericia) every 30 s: QRS onset to T end of clean, regular, narrow beats as openecg's codec_v7 labels the waves; none for irregular rhythm |
| `edi` | Easy DAO2 index (Eun, Lee, Lee, Korean J Anesthesiol 2026): pulse pressure x HR x hemoglobin x SpO2 / body surface area over 5 min, every minute, and minutes below the low threshold; needs hemoglobin (option `hb` or an Hb track) and `height` / `weight` |
| `eeg_fft` | EEG frequency analysis (band powers, SEF, MF) |
| `nirs_cox` | Cerebral oximetry autoregulation index (COx) |
| `pkpd_3comp` | Pharmacokinetic 3-compartment model |
| `pleth_dpop` | Delta POP from plethysmography |
| `pleth_ptt` | Pulse Transit Time |
| `pleth_pvi` | Pleth Variability Index |
| `pleth_spi` | Surgical Pleth Index |
| `resp_compliance` | Respiratory compliance |
| `sv_dlapco` | Stroke volume estimation (DLAPCO) |

### Writing a filter

You can still write a filter in Python. It is one Python file in a filter folder (`python -m openvital FOLDER`) with a `cfg` dict and a `run(inp, opt, cfg)`
function that returns one track per entry of `cfg['outputs']`, in that order
(`[{'dt': seconds, 'val': value}, ...]` for a numeric track, or `None` for "nothing this time").

One server computes a filter for many beds. A value that must survive from one call to the
next (a smoothed result, a running histogram, drug amounts) therefore belongs in
`cfg['state']`, a dict the server keeps per caller (`invokeid`), not in a module global,
which every bed would share:

```python
def run(inp, opt, cfg):
    st = cfg.setdefault('state', {})
    last = st.get('last', 0)
    ...
    st['last'] = value
```

The server drops records whose value is NaN or infinite and converts numpy numbers, so a
filter can return what numpy gave it (`openvital.clean_result`).

## Filter Server

The server for production use is the standalone binary `openvital` (`openvital.exe` on Windows)
([rust/README.md](rust/README.md)): one file, per-bed filter state, many beds in parallel. A
host that records many beds (vrnserver) runs it as a child process, `openvital --worker`, and
passes vital packets over its pipe ([rust/docs/worker.md](rust/docs/worker.md)).

Filters are named by their module name (`abp_ppv`); the older `filters.abp_ppv` still works.

The Python package keeps its own server for existing setups and for filters written in Python:

```bash
python -m openvital [filter_folder] [port]
```

Both speak the same protocol, and `openvital --forward URL` passes filters it does
not have (yours) on to such a server (`--python URL` is the old name). The FHIR API below is served by the Python server only.

### Legacy JSON API

- `GET /` returns the list of available filters and their configurations.
- `POST /<module_name>` runs a filter with gzip-compressed JSON input.

### FHIR R4 API (since 0.4.0a1)

Each filter is also exposed as a FHIR R4 system-level Operation, designed to
interoperate with `api.vitaldb.net/fhir` (same `valueSampledData` encoding —
`period` ms, `factor` gain, `origin` bias, integer/decimal tokens with
`E`/`L`/`U`/`?` markers).

- `GET /fhir/metadata` — `CapabilityStatement` listing every available filter.
- `GET /fhir/OperationDefinition/<filter-name>` — full input/output contract.
- `POST /fhir/$<filter-name>` — takes a `Parameters` resource (input
  `Observation` + interval/overlap/options), returns a `Bundle` of result
  `Observation`s with LOINC-coded outputs. Filter names use hyphens
  (`ecg-qrs-detector`) where module names use underscores.

No public FHIR endpoint is hosted (the former `api.openvital.io` was removed on 2026-12-13):
run `python -m openvital` yourself to use it. The Rust server does not have it.

Example::

    curl -X POST https://your.host/fhir/\$ecg-qrs-detector \
         -H 'Content-Type: application/fhir+json' \
         -d @ecg_window.json   # Parameters resource with one Observation

## License

MIT
