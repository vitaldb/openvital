"""Throughput of the Rust server per filter, with many beds calling at once.

    python rust/parity/load.py NATIVE_DIR [URL] [BEDS] [CALLS_PER_BED]

One request body per filter is cut from the first case (500 Hz waves, as Vital Recorder
would send for the filter's default interval), compressed once, and sent by BEDS sessions
(distinct invokeids) CALLS_PER_BED times from 64 client threads. Times include HTTP, gzip
and JSON on the server; the Python client itself limits the top rates.
"""
import glob
import gzip
import json
import math
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

native = sys.argv[1]
url = sys.argv[2] if len(sys.argv) > 2 else 'http://127.0.0.1:3111'
beds = int(sys.argv[3]) if len(sys.argv) > 3 else 300
calls = int(sys.argv[4]) if len(sys.argv) > 4 else 2
d = np.load(sorted(glob.glob(os.path.join(native, '*.npz')))[0])


def wav(x, sr, sec):
    return {'srate': sr, 'vals': [None if math.isnan(v) else float(v) for v in x[:int(sr * sec)]]}


rng = np.random.default_rng(0)
t = np.arange(500) / 50
vol = 250 + 250 * np.sin(2 * np.pi * t / 4)
flow = 30 * np.cos(2 * np.pi * t / 4)
REQ = {  # filter: (inputs, interval, overlap, options)
    'pleth_pvi': ({'PLETH': wav(d['pleth'], 500, 40)}, 40, 3, []),
    'pleth_dpop': ({'PLETH': wav(d['pleth'], 500, 30)}, 30, 3, []),
    'pleth_spi': ({'PLETH': wav(d['pleth'], 500, 30)}, 30, 3, []),
    'pleth_ptt': ({'ECG': wav(d['ecg'], 500, 30), 'PLETH': wav(d['pleth'], 500, 30)}, 30, 5, []),
    'ecg_hrv': ({'ECG': wav(d['ecg'], 500, 300)}, 300, 2, []),
    'ecg_qrs_detector': ({'ECG': wav(d['ecg'], 500, 40)}, 40, 3, []),
    'eeg_fft': ({'EEG': wav(d['eeg'], 128, 60)}, 60, 58, []),
    'pkpd_3comp': ({'PUMP1_VOL': [{'dt': i + 0.5, 'val': 1 + 0.01 * i} for i in range(10)], 'PUMP1_CONC': [{'dt': 0, 'val': 20}]},
                   10, 0, {'model': 'Schnider', 'age': 50, 'sex': 'F', 'ht': 160, 'wt': 63}),
    'nirs_cox': ({'ART1_MBP': [{'dt': 1.0 + 2 * i, 'val': 70 + 10 * math.sin(i / 7)} for i in range(150)],
                  'SCO2_R': [{'dt': 1.5 + 2 * i, 'val': 60 + 3 * math.sin(i / 7)} for i in range(150)]}, 300, 0, []),
    'resp_compliance': ({'VOL': wav(vol, 50, 10), 'AWF': wav(flow, 50, 10), 'AWP': wav(5 + vol / 50 + 0.1 * flow + 0.05 * rng.normal(size=500), 50, 10)}, 10, 0, []),
}
run = f'{os.getpid()}-{time.time():.0f}'
print(f'{beds} beds x {calls} calls per filter')
print(f"{'filter':18s} {'body kB':>8s} {'ok':>6s} {'req/s':>8s} {'median ms':>10s} {'p99 ms':>8s}")
for name, (inp, iv, ov, opt) in REQ.items():
    def body(bed):
        return gzip.compress(json.dumps({'invokeid': f'{run}-{bed}', 'interval': iv, 'overlap': ov, 'options': opt, 'inputs': inp}).encode(), 1)
    bodies = [body(b) for b in range(beds)]

    def call(b):
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(urllib.request.Request(f'{url}/{name}', data=bodies[b], method='POST')) as r:
                r.read()
                ok = r.status == 200
        except Exception:
            ok = False
        return ok, time.perf_counter() - t0

    t0 = time.perf_counter()
    with ThreadPoolExecutor(64) as ex:
        res = list(ex.map(call, [b for _ in range(calls) for b in range(beds)]))
    dt = time.perf_counter() - t0
    lat = np.array([r[1] for r in res]) * 1000
    print(f'{name:18s} {len(bodies[0]) / 1000:8.1f} {sum(r[0] for r in res):6d} {len(res) / dt:8.0f} {np.median(lat):10.1f} {np.percentile(lat, 99):8.1f}')
