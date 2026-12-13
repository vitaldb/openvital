"""(1) How much the unstable band-pass changes the released Python filter's output.
(2) Throughput of the Rust server with many beds at once.

    python rust/parity/impact_and_load.py CASES_DIR [URL]
"""
import contextlib
import gzip
import importlib
import io
import json
import math
import os
import sys
import time
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
os.environ['REF'] = 'orig'
sys.argv = [sys.argv[0], sys.argv[1], '0'] + sys.argv[2:]
with contextlib.redirect_stdout(io.StringIO()):
    import parity_abp_ppv as P  # the parity script: loader, stable band-pass, client
import glob
import openvital

url = sys.argv[3] if len(sys.argv) > 3 else 'http://127.0.0.1:3111'
cases = sorted(glob.glob(os.path.join(sys.argv[1], '*.npz')))[:20]
orig_bp = openvital.band_pass


def py(x, stable):
    openvital.band_pass = P.band_pass_sos if stable else orig_bp
    P.mod.last_ppv = P.mod.last_spv = 0
    out = []
    for s in range(0, min(len(x), 360000) - 3000 + 1, 1000):
        w = x[s:s + 3000]
        if np.isnan(w).mean() > 0.5:
            out.append(None); continue
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(), np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            try:
                r = P.mod.run({'ART': {'srate': 100, 'vals': w}}, [], {'interval': 30})
            except Exception:
                r = None
        out.append(None if r is None else (float(r[0][0]['val']), float(r[2][0]['val'])))
    return out


d_ppv, rr_o, rr_s = [], [], []
n = only_one = 0
for f in cases:
    x = P.load(f)
    a, b = py(x, False), py(x, True)
    for u, v in zip(a, b):
        ok_u = u is not None and not math.isnan(u[0]); ok_v = v is not None and not math.isnan(v[0])
        n += ok_u or ok_v; only_one += ok_u != ok_v
        if ok_u and ok_v:
            d_ppv.append(abs(u[0] - v[0])); rr_o.append(u[1]); rr_s.append(v[1])
if not d_ppv:
    sys.exit('no window with a PPV in both')
d = np.array(d_ppv); ro, rs = np.array(rr_o), np.array(rr_s)
print(f'released vs stable band-pass, {len(cases)} cases: {n} windows with a PPV in either, {only_one} in only one of them')
print(f'  |PPV difference| median {np.median(d):.2f}, 90th pct {np.percentile(d, 90):.2f}, > 2 points in {100 * (d > 2).mean():.1f} % of windows')
print(f'  respiratory rate: released median {np.median(ro):.1f} (5-95 %: {np.percentile(ro, 5):.1f}-{np.percentile(ro, 95):.1f}), '
      f'stable median {np.median(rs):.1f} (5-95 %: {np.percentile(rs, 5):.1f}-{np.percentile(rs, 95):.1f})')

# load: BEDS beds, each sends ROUNDS windows; all beds in flight together
BEDS, ROUNDS = 300, 4
x = P.load(cases[0]); x = x[~np.isnan(x)][:3000 + 1000 * ROUNDS]
bodies = [gzip.compress(json.dumps({'invokeid': 'load', 'interval': 30, 'overlap': 20, 'options': {'method': 'Aboy'},
                                    'inputs': {'ART': {'srate': 100, 'vals': x[r * 1000:r * 1000 + 3000].tolist()}}}).encode())
          for r in range(ROUNDS)]


def bed(i):
    lat = []
    for r in range(ROUNDS):
        body = bodies[r].replace(b'', b'')  # same wave for every bed; the session differs by invokeid below
        req = urllib.request.Request(url + '/abp_ppv', data=gzip.compress(gzip.decompress(body).replace(b'"load"', f'"{os.getpid()}-bed{i}"'.encode())), method='POST')
        t = time.perf_counter()
        urllib.request.urlopen(req).read()
        lat.append(time.perf_counter() - t)
    return lat


t0 = time.perf_counter()
with ThreadPoolExecutor(64) as ex:
    lat = np.array([v for l in ex.map(bed, range(BEDS)) for v in l])
el = time.perf_counter() - t0
print(f'load: {BEDS} beds x {ROUNDS} windows = {len(lat)} requests in {el:.2f} s ({len(lat) / el:.0f} req/s from a Python client with 64 threads); '
      f'latency median {1000 * np.median(lat):.1f} ms, 99th pct {1000 * np.percentile(lat, 99):.1f} ms')
