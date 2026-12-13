"""Parity of the Rust server with the Python filters, one filter per run.

    python rust/parity/parity_all.py FILTER NATIVE_DIR [DISTILL_DIR] [URL | binding]

With `binding` in place of the URL, the Rust side is the Python package itself
(`openvital.filters.FILTER`, i.e. the core through openvital._core) instead of the server.

NATIVE_DIR: npz files of `make_cases.py` (500 Hz ECG / pleth, 128 Hz EEG, numeric rows).
DISTILL_DIR: optional npz files with 100 Hz `ecg_x` / `ppg_x` 10-s pieces (a second, low
sampling-rate source for the wave filters).
Each case is one bed: windows of the filter's interval are sent in order under one invokeid,
and the Python filter gets one state dict per case (cfg['state'], as the Python server gives
one per invokeid). The Python result goes through openvital.clean_result, as in the server.
Outputs agree when every number matches within TOL (default 1e-6, absolute + relative) and
every label is equal. ecg_classifier needs an environment with keras for the Python side.
"""
import copy
import glob
import gzip
import importlib
import io
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
import warnings
from contextlib import redirect_stdout

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, 'pyfilters'), os.path.join(here, '..', '..'), here]
name, native = sys.argv[1], sys.argv[2]
distill = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != '-' else None
url = sys.argv[4] if len(sys.argv) > 4 else 'http://127.0.0.1:3111'
mod = importlib.import_module(name)
import openvital  # noqa: E402

TOL = float(os.environ.get('TOL', 1e-6))  # the model filters compute in float32: run them with TOL=1e-3
MAX_WIN = int(os.environ.get('MAX_WIN', 60))  # windows per case


STATE = {}


def reset_state():
    global STATE
    STATE = {}


def wav(x, srate):
    return {'srate': srate, 'vals': [None if math.isnan(v) else float(v) for v in x]}


def rows(a, t0, t1):
    return [{'dt': float(dt - t0), 'val': float(v)} for dt, v in a if t0 <= dt < t1]


def pieces(d, key):
    idx = d[key + '_idx']
    if not len(idx):
        return np.zeros(0)
    x = np.full((int(idx.max()) + 1, 1000), np.nan)
    x[idx] = d[key + '_x']
    return x.ravel()


MODELS = ['Schnider', 'Marsh', 'Modified Marsh', 'Minto', 'Kim', 'Kataria', 'Paedfusor']


def windows(ci, f, source):
    """Yield (inputs, interval, overlap, options) for one case."""
    d = np.load(f)
    iv, ov = mod.cfg['interval'], mod.cfg['overlap']
    if name == 'eeg_fft':
        ov = 50  # the default 58-s overlap would repeat nearly the same minute every 2 s
    hop = iv - ov
    opt = []
    if source == 'distill':
        if name.startswith('ecg_'):
            trk = [('ECG', pieces(d, 'ecg'), 100)]
        elif name == 'pleth_ptt':
            trk = [('ECG', pieces(d, 'ecg'), 100), ('PLETH', pieces(d, 'ppg'), 100)]
        elif name.startswith('pleth_'):
            trk = [('PLETH', pieces(d, 'ppg'), 100)]
        elif name in ('abp_ppv', 'abp_hpi', 'sv_dlapco'):
            trk = [('ART', pieces(d, 'abp'), 100)]
            if name == 'abp_ppv':
                opt = {'method': 'Aboy'}  # the Python reference has only Aboy
            if name == 'sv_dlapco' and ci % 2:
                opt = {'age': 30 + 5 * ci, 'sex': 'FM'[ci % 4 // 2], 'weight': 50 + 2 * ci, 'height': 150 + ci}
        else:
            return
    elif name.startswith('ecg_'):
        trk = [('ECG', d['ecg'], 500)]
    elif name == 'pleth_ptt':
        trk = [('ECG', d['ecg'], 500), ('PLETH', d['pleth'], 500)]
    elif name.startswith('pleth_'):
        trk = [('PLETH', d['pleth'], 500)]
    elif name == 'eeg_fft':
        trk = [('EEG', d['eeg'], 128)]
    elif name == 'pkpd_3comp':
        vol = d['ppf_vol']
        model = MODELS[ci % len(MODELS)]
        opt = {'model': model, 'age': 8 if model in ('Kataria', 'Paedfusor') else 40 + 3 * ci, 'sex': 'FM'[ci % 2],
               'ht': 150 + 2 * ci, 'wt': 50 + 3 * ci}
        for t in range(0, 1200, iv):
            yield {'PUMP1_VOL': rows(vol, t, t + iv), 'PUMP1_CONC': [{'dt': 0, 'val': 20}]}, iv, ov, opt
        return
    elif name == 'nirs_cox':
        mbp = d['mbp']
        if not len(mbp):
            return
        rng = np.random.default_rng(ci)  # no oximetry in these files: a made-up one that follows pressure
        sco = np.column_stack([mbp[:, 0] + 0.3, 60 + 0.1 * (mbp[:, 1] - 75) * rng.uniform(-1, 2) + rng.normal(0, 1, len(mbp))])
        for t in range(0, 1200, iv):
            yield {'ART1_MBP': rows(mbp, t, t + iv), 'SCO2_R': rows(sco, t, t + iv)}, iv, ov, opt
        return
    elif name == 'resp_compliance':
        rng = np.random.default_rng(ci)  # made-up volume-controlled breaths with a volume-dependent compliance
        sr, n = 50, 500
        for w in range(40):
            rate, vt, peep, res = rng.uniform(10, 18), rng.uniform(350, 600), rng.uniform(3, 8), rng.uniform(5, 15)
            t = np.arange(n) / sr
            ph = (t * rate / 60) % 1
            flow = np.where(ph < 1 / 3, vt / 1000 / (20 / rate), -vt / 1000 / (20 / rate) * 3 * np.exp(-(ph - 1 / 3) * 9))  # L/s
            vol = np.zeros(n)
            for k in range(1, n):
                vol[k] = 0 if ph[k] < ph[k - 1] else max(0, vol[k - 1] + flow[k] * 1000 / sr)
            c = 40 + 20 * np.sin(np.pi * vol / max(vol.max(), 1))
            awp = peep + vol / c + res * flow + rng.normal(0, 0.1, n)
            yield {'VOL': wav(vol, sr), 'AWF': wav(flow * 60, sr), 'AWP': wav(awp, sr)}, iv, ov, opt
        return
    else:
        return
    n = min(len(x) / sr for _, x, sr in trk)
    t, k = 0, 0
    while t + iv <= n and k < MAX_WIN:
        seg = [(nm, x[int(t * sr):int((t + iv) * sr)], sr) for nm, x, sr in trk]
        t += hop
        if any(np.isnan(x).mean() > 0.5 for _, x, _ in seg):
            continue
        k += 1
        yield {nm: wav(x, sr) for nm, x, sr in seg}, iv, ov, opt


BOUND = {}  # binding mode: one cfg (with its state) per invokeid, as the Python server keeps


def bound(invokeid, inp, iv, ov, opt):
    """The Rust core through the Python package (openvital.filters.<name>), with numpy waves."""
    thin = importlib.import_module('openvital.filters.' + name)
    cfg = BOUND.setdefault(invokeid, {'interval': iv, 'overlap': ov})
    inp = {k: {'srate': v['srate'], 'vals': np.array(v['vals'], dtype=float)} if isinstance(v, dict) else v for k, v in inp.items()}
    try:
        return thin.run(inp, opt, cfg)
    except Exception:
        return 'HTTP 500'


def rust(invokeid, inp, iv, ov, opt):
    if url == 'binding':
        return bound(invokeid, inp, iv, ov, opt)
    body = gzip.compress(json.dumps({'invokeid': invokeid, 'interval': iv, 'overlap': ov, 'options': opt, 'inputs': inp}).encode(), 1)
    try:
        with urllib.request.urlopen(urllib.request.Request(f'{url}/{name}', data=body, method='POST')) as r:
            return json.loads(gzip.decompress(r.read()))
    except urllib.error.HTTPError as e:
        return f'HTTP {e.code}'


def python(inp, iv, ov, opt):
    cfg = copy.deepcopy(mod.cfg)
    cfg['interval'], cfg['overlap'] = iv, ov
    cfg['state'] = STATE
    try:
        with redirect_stdout(io.StringIO()), np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return json.loads(json.dumps(openvital.clean_result(mod.run(copy.deepcopy(inp), opt, cfg)), allow_nan=False))
    except Exception as e:
        return f'ERR {type(e).__name__}: {e}'


worst = [0.0]


def same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        if math.isinf(a) or math.isinf(b):
            return a == b
        d = abs(a - b)
        worst[0] = max(worst[0], d / (1 + abs(a)))
        return d <= TOL * (1 + abs(a))
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


def first_diff(a, b, path=''):
    """Where two results first differ, for the mismatch lines."""
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f'{path}: {len(a)} / {len(b)} items'
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_diff(x, y, f'{path}[{i}]')
            if d:
                return d
        return ''
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        for k in a:
            d = first_diff(a[k], b[k], f'{path}.{k}')
            if d:
                return d
        return ''
    return '' if same(a, b) else f'{path}: {str(a)[:60]} / {str(b)[:60]}'


def count(o):
    return sum(count(x) for x in o) if isinstance(o, list) else sum(count(x) for x in o.values()) + (1 if 'val' in o else 0) if isinstance(o, dict) else 0


RUN = f'{os.getpid()}-{time.time():.0f}'
tot = dict(n=0, same=0, null=0, err=0, vals=0, t_py=0.0, t_rs=0.0)
mism = []
for source, folder in (('native', native), ('distill', distill)):
    if not folder:
        continue
    files = sorted(glob.glob(os.path.join(folder, '*.npz')))[:int(os.environ.get('N_CASES', 20))]
    for ci, f in enumerate(files):
        reset_state()
        for wi, (inp, iv, ov, opt) in enumerate(windows(ci, f, source)):
            t0 = time.perf_counter()
            p = python(inp, iv, ov, opt)
            t1 = time.perf_counter()
            r = rust(f'{RUN}-{source}-{ci}', inp, iv, ov, opt)
            t2 = time.perf_counter()
            tot['t_py'] += t1 - t0
            tot['t_rs'] += t2 - t1
            tot['n'] += 1
            perr, rerr = isinstance(p, str), isinstance(r, str)
            if perr or rerr:
                ok = perr and rerr
                tot['err'] += ok
            else:
                ok = same(p, r)
                tot['null'] += ok and p is None
                tot['vals'] += count(p) if ok and p is not None else 0
            tot['same'] += ok
            if not ok:
                mism.append((source, os.path.basename(f), wi, first_diff(p, r) or (str(p)[:150], str(r)[:150])))
n = max(tot['n'], 1)
print(f"{name}: {tot['n']} windows, agree {tot['same']} ({100 * tot['same'] / n:.2f} %) "
      f"[both null {tot['null']}, both error {tot['err']}], {tot['vals']} values compared, "
      f"largest relative difference {worst[0]:.1e}; per window python {1000 * tot['t_py'] / n:.1f} ms, "
      f"rust incl. HTTP {1000 * tot['t_rs'] / n:.1f} ms")
for m in mism[:8]:
    print('  mismatch', m)
