"""Odd requests: does the Rust server answer them the way the Python filter does?

    python rust/parity/parity_edge.py [URL]

For every ported filter: missing srate, empty / all-null / short / flat / gappy / noisy /
integer-valued waves, empty or missing numeric tracks, non-integer intervals, bad options.
A case agrees when both sides return null, both fail (Python exception, HTTP 500), or both
return the same numbers within TOL (default 1e-6; the models compute in float32, use 1e-3)
and the same labels. State is reset before every case on both sides.
FILTERS=a,b limits the run; ecg_classifier is skipped where keras is not installed.
"""
import copy
import gzip
import importlib
import io
import json
import math
import os
import sys
import urllib.error
import urllib.request
import warnings
from contextlib import redirect_stdout

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, 'pyfilters'), os.path.join(here, '..', '..'), here]
url = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:3111'
import openvital  # noqa: E402

rng = np.random.default_rng(0)


def beat_wave(sr, sec, hr=70, amp=40.0, base=80.0):
    t = np.arange(int(sr * sec)) / sr
    ph = (t * hr / 60) % 1
    return base + amp * np.exp(-((ph - 0.2) / 0.08) ** 2) + 0.3 * amp * np.exp(-((ph - 0.5) / 0.1) ** 2) + 2 * np.sin(2 * np.pi * t * 0.25)


def ecg_wave(sr, sec, hr=70):
    t = np.arange(int(sr * sec)) / sr
    ph = (t * hr / 60) % 1
    return 1.0 * np.exp(-((ph - 0.3) / 0.012) ** 2) + 0.2 * np.exp(-((ph - 0.55) / 0.05) ** 2) + 0.02 * rng.normal(size=len(t))


def wv(x, sr=None):
    d = {'vals': [None if (v is None or (isinstance(v, float) and math.isnan(v))) else float(v) for v in x]}
    if sr is not None:
        d['srate'] = sr
    return d


def wave_cases(make, sec, sr):
    x = make(sr, sec)
    gappy = x.copy()
    gappy[:int(sr * 1.5)] = np.nan
    gappy[rng.random(len(x)) < 0.3] = np.nan
    return {
        'no srate': wv(x), 'empty': wv([], sr), 'all null': wv([None] * len(x), sr), 'one second': wv(x[:sr], sr),
        'flat': wv(np.full(len(x), 3.0), sr), 'gappy': wv(gappy, sr), 'noise': wv(rng.normal(size=len(x)), sr),
        'integers': wv(np.round(x), sr), 'normal': wv(x, sr), 'float srate': wv(make(250, sec), 250.0),
        'one null': wv([None], sr),
    }


SUITE = {}
for f, make, key, sec in (('abp_ppv', beat_wave, 'ART', 30), ('pleth_pvi', beat_wave, 'PLETH', 40), ('pleth_dpop', beat_wave, 'PLETH', 30),
                          ('pleth_spi', beat_wave, 'PLETH', 30), ('ecg_hrv', ecg_wave, 'ECG', 120), ('ecg_qrs_detector', ecg_wave, 'ECG', 40),
                          ('eeg_fft', lambda sr, sec: rng.normal(size=int(sr * sec)) * 10, 'EEG', 20),
                          ('abp_hpi', beat_wave, 'ART', 30), ('sv_dlapco', beat_wave, 'ART', 30), ('ecg_annotator', ecg_wave, 'ECG', 33),
                          ('ecg_beat_noise_detector', ecg_wave, 'ECG', 20), ('ecg_classifier', ecg_wave, 'ECG', 20),
                          ('ecg_mtwa', ecg_wave, 'ECG', 302)):
    opt = {'method': 'Aboy'} if f == 'abp_ppv' else []  # the Python reference has only Aboy
    SUITE[f] = [(n, {key: w}, None, None, opt) for n, w in wave_cases(make, sec, 128 if f == 'eeg_fft' else 100).items()]
    SUITE[f].append(('no inputs', {}, None, None, opt))
a = wv(beat_wave(100, 30), 100)
SUITE['sv_dlapco'] += [(n, {'ART': a}, None, None, o) for n, o in (
    ('options', {'age': 45, 'sex': 'F', 'weight': 60, 'height': 160}), ('sex 1', {'age': 45, 'sex': 1, 'weight': 60, 'height': 160}),
    ('sex X', {'age': 45, 'sex': 'X', 'weight': 60, 'height': 160}), ('sex 2', {'age': 45, 'sex': 2, 'weight': 60, 'height': 160}),
    ('float options', {'age': 45.7, 'sex': 0, 'weight': 60.4, 'height': 160.9}), ('text age', {'age': '45', 'sex': 'M', 'weight': 60, 'height': 160}),
    ('bad age', {'age': 'x', 'sex': 'M', 'weight': 60, 'height': 160}), ('three options', {'age': 45, 'sex': 'F', 'weight': 60}))]
SUITE['abp_hpi'] += [(n, {'ART': wv(x, 100)}, None, None, []) for n, x in (
    ('too high', beat_wave(100, 30, base=180)), ('too low', beat_wave(100, 30, base=10)), ('damped', beat_wave(100, 30, amp=10)),
    ('19 seconds', beat_wave(100, 19)), ('17 seconds', beat_wave(100, 17)),
    ('few nulls', np.where(rng.random(3000) < 0.05, np.nan, beat_wave(100, 30))), ('spike', np.where(np.arange(3000) == 700, 190.0, beat_wave(100, 30))))]
e, p = ecg_wave(100, 30), beat_wave(100, 30)
SUITE['pleth_ptt'] = [
    ('normal', {'ECG': wv(e, 100), 'PLETH': wv(p, 100)}, None, None, []),
    ('different rates', {'ECG': wv(ecg_wave(500, 30), 500), 'PLETH': wv(p, 100)}, None, None, []),
    ('no ecg srate', {'ECG': wv(e), 'PLETH': wv(p, 100)}, None, None, []),
    ('one track', {'ECG': wv(e, 100)}, None, None, []),
    ('flat pleth', {'ECG': wv(e, 100), 'PLETH': wv(np.zeros(3000), 100)}, None, None, []),
    ('flat ecg', {'ECG': wv(np.zeros(3000), 100), 'PLETH': wv(p, 100)}, None, None, []),
    ('empty', {'ECG': wv([], 100), 'PLETH': wv([], 100)}, None, None, []),
    ('float interval', {'ECG': wv(e, 100), 'PLETH': wv(p, 100)}, 20.5, 2.5, []),
]
vol = [{'dt': 0.5 + i, 'val': 1.0 + 0.01 * i} for i in range(10)]
conc = [{'dt': 0, 'val': 20}]
ok = {'model': 'Schnider', 'age': 50, 'sex': 'F', 'ht': 160, 'wt': 63}
SUITE['pkpd_3comp'] = [(n, {'PUMP1_VOL': v, 'PUMP1_CONC': c}, iv, None, o) for n, v, c, iv, o in (
    ('normal', vol, conc, None, ok), ('conc 0', vol, [{'dt': 0, 'val': 0}], None, ok), ('no conc', vol, [], None, ok),
    ('no vol', [], conc, None, ok), ('unknown model', vol, conc, None, {**ok, 'model': 'X'}),
    ('sex X', vol, conc, None, {**ok, 'sex': 'X'}), ('sex X Marsh', vol, conc, None, {**ok, 'sex': 'X', 'model': 'Marsh'}),
    ('paedfusor adult', vol, conc, None, {**ok, 'model': 'Paedfusor'}), ('paedfusor child', vol, conc, None, {**ok, 'model': 'Paedfusor', 'age': 7}),
    ('kim', vol, conc, None, {**ok, 'model': 'Kim'}), ('no options', vol, conc, None, []), ('float interval', vol, conc, 10.0, ok),
    ('missing wt', vol, conc, None, {k: v for k, v in ok.items() if k != 'wt'}), ('zero volumes', [{'dt': 1, 'val': 0}], conc, None, ok),
    ('interval 0', vol, conc, 0, ok), ('float options', vol, conc, None, {**ok, 'age': 50.5, 'wt': 63.2}))]
SUITE['pkpd_3comp'].append(('missing track', {'PUMP1_VOL': vol}, None, None, ok))
mbp = [{'dt': 1.0 + 2 * i, 'val': 70 + 10 * math.sin(i / 7)} for i in range(150)]
sco = [{'dt': 1.5 + 2 * i, 'val': 60 + 3 * math.sin(i / 7 + 0.4)} for i in range(150)]
SUITE['nirs_cox'] = [(n, {'ART1_MBP': a, 'SCO2_R': b}, iv, None, []) for n, a, b, iv in (
    ('normal', mbp, sco, None), ('no sco', mbp, [], None), ('no mbp', [], sco, None), ('one bin', mbp[:4], sco[:4], None),
    ('constant mbp', [{'dt': m['dt'], 'val': 80} for m in mbp], sco, None), ('out of range', [{'dt': m['dt'], 'val': 250} for m in mbp], sco, None),
    ('float interval', mbp, sco, 300.0), ('interval 25', mbp, sco, 25), ('two bins', mbp[:9], sco[:9], None))]
SUITE['nirs_cox'].append(('missing track', {'ART1_MBP': mbp}, None, None, []))
t = np.arange(500) / 50
v, fl = 250 + 250 * np.sin(2 * np.pi * t / 4), 30 * np.cos(2 * np.pi * t / 4)
pr = 5 + v / 50 + 0.1 * fl + 0.05 * rng.normal(size=500)
SUITE['resp_compliance'] = [(n, i, None, None, []) for n, i in (
    ('normal', {'VOL': wv(v, 50), 'AWF': wv(fl, 50), 'AWP': wv(pr, 50)}),
    ('cfg names', {'VOL': wv(v, 50), 'flow': wv(fl, 50), 'awp': wv(pr, 50)}),
    ('different rates', {'VOL': wv(v, 50), 'AWF': wv(fl, 25), 'AWP': wv(pr, 50)}),
    ('flat volume', {'VOL': wv(np.full(500, 100.0), 50), 'AWF': wv(fl, 50), 'AWP': wv(pr, 50)}),
    ('flat flow', {'VOL': wv(v, 50), 'AWF': wv(np.zeros(500), 50), 'AWP': wv(pr, 50)}),
    ('all flat', {'VOL': wv(v, 50), 'AWF': wv(np.zeros(500), 50), 'AWP': wv(np.full(500, 9.0), 50)}),
    ('empty', {'VOL': wv([], 50), 'AWF': wv([], 50), 'AWP': wv([], 50)}),
    ('nulls', {'VOL': wv(np.where(rng.random(500) < 0.2, np.nan, v), 50), 'AWF': wv(fl, 50), 'AWP': wv(pr, 50)}),
    ('no srate', {'VOL': wv(v), 'AWF': wv(fl, 50), 'AWP': wv(pr, 50)}),
    ('lengths differ', {'VOL': wv(v, 50), 'AWF': wv(fl[:400], 50), 'AWP': wv(pr, 50)}))]


def same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return a == b or abs(a - b) <= TOL * (1 + abs(a))
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


def kind(o):
    return 'null' if o is None else 'fails' if isinstance(o, str) else 'values'


TOL = float(os.environ.get('TOL', 1e-6))
only = os.environ.get('FILTERS')
if only:
    SUITE = {k: v for k, v in SUITE.items() if k in only.split(',')}
else:
    try:
        import keras  # noqa: F401
    except ImportError:
        SUITE.pop('ecg_classifier')  # its Python side needs keras
total = bad = 0
k = 0
for name, cases in SUITE.items():
    mod = importlib.import_module(name)
    summary = []
    for label, inp, iv, ov, opt in cases:
        k += 1
        iv = mod.cfg['interval'] if iv is None else iv
        ov = mod.cfg['overlap'] if ov is None else ov
        cfg = copy.deepcopy(mod.cfg)
        cfg['interval'], cfg['overlap'] = iv, ov
        try:
            with redirect_stdout(io.StringIO()), np.errstate(all='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore')
                p = json.loads(json.dumps(openvital.clean_result(mod.run(copy.deepcopy(inp), opt, cfg)), allow_nan=False))
        except Exception as ex:
            p = f'{type(ex).__name__}: {ex}'
        body = gzip.compress(json.dumps({'invokeid': f'edge-{os.getpid()}-{k}', 'interval': iv, 'overlap': ov, 'options': opt, 'inputs': inp}).encode(), 1)
        try:
            if url == 'binding':  # the core through the Python package instead of the server
                try:
                    q = importlib.import_module('openvital.filters.' + name).run(copy.deepcopy(inp), opt, {'interval': iv, 'overlap': ov})
                except Exception:
                    q = 'HTTP 500'
                raise StopIteration
            with urllib.request.urlopen(urllib.request.Request(f'{url}/{name}', data=body, method='POST')) as r:
                q = json.loads(gzip.decompress(r.read()))
        except urllib.error.HTTPError as ex:
            q = f'HTTP {ex.code}'
        except StopIteration:
            pass
        agree = (isinstance(p, str) and isinstance(q, str)) or (not isinstance(p, str) and not isinstance(q, str) and same(p, q))
        total += 1
        bad += not agree
        summary.append(f'{label}={kind(p)}')
        if not agree:
            print(f'  DIFFERENT {name} / {label}: python {str(p)[:140]} | rust {str(q)[:140]}')
    print(f'{name}: ' + ', '.join(summary))
print(f'{total} cases, {total - bad} agree, {bad} differ')
