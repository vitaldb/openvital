"""Parity of the Rust server with the Python filter on real arterial waves.

    python rust/parity/parity_abp_ppv.py CASES_DIR [N_CASES] [URL]

CASES_DIR holds npz files with a 100 Hz `abp` array (NaN = missing), or `abp_idx` / `abp_x`
10-s pieces. Each case is one bed:
30-s windows every 10 s, sent in order under one invokeid; the Python module's globals are
reset per case, which is what a per-bed session means.
"""
import glob
import gzip
import importlib
import json
import math
import os
import sys
import time
import urllib.request

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(_here, 'pyfilters'), os.path.join(_here, '..', '..'), _here]
cases = sorted(glob.glob(os.path.join(sys.argv[1], '*.npz')))[:int(sys.argv[2]) if len(sys.argv) > 2 else 20]
url = sys.argv[3] if len(sys.argv) > 3 else 'http://127.0.0.1:3111'
mod = importlib.import_module('abp_ppv')
import openvital  # noqa: E402




def load(f):
    d = np.load(f)
    if 'abp' in d:
        return d['abp'].astype(float)
    if not len(d['abp_idx']):
        return np.zeros(0)
    x = np.full((int(d['abp_idx'].max()) + 1, 1000), np.nan)  # 10-s pieces of the distillation cache
    x[d['abp_idx']] = d['abp_x']
    return x.ravel()


def rust(invokeid, vals):
    body = gzip.compress(json.dumps({'invokeid': invokeid, 'interval': 30, 'overlap': 20, 'options': {'method': 'Aboy'},
                                     'inputs': {'ART': {'srate': 100, 'vals': vals}}}).encode())
    req = urllib.request.Request(url + '/abp_ppv', data=body, method='POST')
    try:
        with urllib.request.urlopen(req) as r:
            return json.loads(gzip.decompress(r.read()))
    except urllib.error.HTTPError as e:
        return f'HTTP {e.code}'


RUN = f'{os.getpid()}-{time.time():.0f}'  # sessions outlive this script: never reuse an invokeid
n = same = both_none = err_py = err_rs = 0
worst = [0.0, 0.0, 0.0]
mism = []
t_py = t_rs = 0.0
for ci, f in enumerate(cases):
    x = load(f)
    state = {}
    for s in range(0, min(len(x), 360000) - 3000 + 1, 1000):
        w = x[s:s + 3000]
        if np.isnan(w).mean() > 0.5:
            continue
        vals = [None if math.isnan(v) else float(v) for v in w]
        t0 = time.perf_counter()
        try:
            sys.stdout = open(os.devnull, 'w')
            with np.errstate(all='ignore'):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    p = openvital.clean_result(mod.run({'ART': {'srate': 100, 'vals': list(vals)}}, [], {'interval': 30, 'state': state}))
        except Exception as e:
            p = 'ERR'
        finally:
            sys.stdout = sys.__stdout__
        t1 = time.perf_counter()
        r = rust(f'{RUN}-case{ci}', vals)
        t2 = time.perf_counter()
        t_py += t1 - t0; t_rs += t2 - t1
        n += 1
        if p == 'ERR' or isinstance(r, str):
            err_py += p == 'ERR'; err_rs += isinstance(r, str)
            same += (p == 'ERR') and isinstance(r, str)
            if (p == 'ERR') != isinstance(r, str):
                mism.append((os.path.basename(f), s, 'py' if p == 'ERR' else p, r))
            continue
        if p is None or r is None:
            ok = p is None and r is None
            both_none += ok; same += ok
            if not ok:
                mism.append((os.path.basename(f), s, 'None' if p is None else 'value', 'None' if r is None else 'value'))
            continue
        pv = [float(p[k][0]['val']) if p[k] else math.nan for k in range(3)]
        rv = [float(r[k][0]['val']) if r[k] else math.nan for k in range(3)]
        ok = True
        for k in range(3):
            if math.isnan(pv[k]) or math.isnan(rv[k]):
                ok &= math.isnan(pv[k]) and math.isnan(rv[k])
            else:
                d = abs(pv[k] - rv[k]); worst[k] = max(worst[k], d); ok &= d < 1e-6
        same += ok
        if not ok:
            mism.append((os.path.basename(f), s, [round(v, 4) for v in pv], [round(v, 4) for v in rv]))
print(f'{len(cases)} cases, {n} windows: agree {same} ({100 * same / max(n, 1):.2f} %), of which both None {both_none}; '
      f'python errors {err_py}, rust errors {err_rs}')
print(f'largest |difference| among compared values: PPV {worst[0]:.2e}  SPV {worst[1]:.2e}  RR {worst[2]:.2e}')
print(f'time per window: python {1000 * t_py / max(n, 1):.2f} ms, rust incl. HTTP+gzip+JSON {1000 * t_rs / max(n, 1):.2f} ms')
for m in mism[:15]:
    print('  mismatch', m)
