"""Regression tests for the filters: each feeds a signal whose answer is known.

Run::

    python -m pytest tests/test_filters.py        (or: python -m tests.test_filters)

By default the filters under test are those of the package (openvital/filters: the Rust
core through openvital._core). With OPENVITAL_TEST_REF=1 the same tests run on the Python
reference implementations kept for parity (rust/parity/pyfilters), which need scipy and,
for two tests, torch. No patient data.
"""

from __future__ import annotations
import copy
import importlib
import io
import json
import os
import sys
from contextlib import redirect_stdout

import numpy as np

import openvital
from openvital import StateStore, clean_result

REF = bool(os.environ.get('OPENVITAL_TEST_REF'))  # test the Python reference implementations
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_root, 'rust', 'parity', 'pyfilters') if REF
                else os.path.join(os.path.dirname(os.path.abspath(openvital.__file__)), 'filters'))


def run(name, inp, opt=None, state=None, **cfg_over):
    """Call a filter the way the server does: fresh cfg, the caller's state, cleaned result."""
    mod = importlib.import_module(name)
    cfg = copy.deepcopy(mod.cfg)
    cfg.update(cfg_over)
    cfg['state'] = {} if state is None else state
    with redirect_stdout(io.StringIO()), np.errstate(all='ignore'):
        ret = clean_result(mod.run(copy.deepcopy(inp), [] if opt is None else opt, cfg))
    json.dumps(ret, allow_nan=False)  # what the server sends must be valid JSON
    return ret


def val(track):
    return track[0]['val'] if track else None


def synth_ecg(nn_ms, dur=300, srate=250):
    """ECG-like wave: one narrow peak per beat, beat intervals given by nn_ms(t)."""
    x = np.zeros(dur * srate)
    k = np.arange(-12, 13)
    t = 1.0
    while t < dur - 1:
        i = int(round(t * srate))
        x[i - 12:i + 13] += np.exp(-k ** 2 / 8.0)
        t += nn_ms(t) / 1000
    return {'srate': srate, 'vals': x.tolist()}


def synth_pulse(dur=40, srate=100, hr=75, rr=15, base=80.0, amp=40.0, mod=0.1, delay=0.0):
    """Pressure-like wave whose pulse amplitude varies with respiration."""
    t = np.arange(dur * srate) / srate
    ph = ((t - delay) * hr / 60) % 1
    beat = np.exp(-((ph - 0.25) / 0.12) ** 2) + 0.35 * np.exp(-((ph - 0.6) / 0.15) ** 2)
    x = base + amp * (1 + mod * np.sin(2 * np.pi * rr / 60 * t)) * beat
    return {'srate': srate, 'vals': x.tolist()}


# ---- shared helpers ---------------------------------------------------------

def test_band_pass_is_stable():
    # the (b, a) form of 0.4.0 had poles outside the unit circle for these bands:
    # the output grew without bound along the signal
    rng = np.random.default_rng(0)
    for srate, fl, fh, n in [(100, 0.25, 8.33, 6000), (100, 0.1, 0.5, 6000), (500, 0.5, 15, 30000), (500, 0.01, 100, 150000)]:
        x = rng.normal(size=n)
        y = openvital.band_pass(x, srate, fl, fh)
        assert np.all(np.isfinite(y)) and np.abs(y).max() < 10 * np.abs(x).max(), (srate, fl, fh)
        assert np.abs(y[-n // 10:]).max() < 3 * np.abs(y[:n // 10]).max(), (srate, fl, fh)


def test_band_pass_passes_the_band():
    t = np.arange(3000) / 100
    for f, lo, hi in [(1.0, 0.95, 1.05), (0.02, 0.0, 0.05), (30.0, 0.0, 0.05)]:
        y = openvital.band_pass(np.sin(2 * np.pi * f * t), 100, 0.25, 8)
        gain = np.sqrt(2 * np.mean(y[500:-500] ** 2))
        assert lo <= gain <= hi, (f, gain)
    assert np.abs(openvital.band_pass(np.full(3000, 80.0), 100, 0.25, 8)).max() == 0.0


def test_band_pass_matches_scipy():
    try:
        from scipy.signal import butter, sosfiltfilt
    except ImportError:
        return
    x = np.random.default_rng(1).normal(size=5000).cumsum()
    for srate, fl, fh in [(100, 0.25, 8.33), (500, 0.5, 15)]:
        ref = sosfiltfilt(butter(5, [fl, fh], btype='band', fs=srate, output='sos'), x)
        assert np.abs(openvital.band_pass(x, srate, fl, fh) - ref).max() < 1e-6 * np.abs(ref).max()


def test_clean_result():
    r = clean_result([
        [{'dt': 1, 'val': float('nan')}, {'dt': 2, 'val': np.float64(3.5)}, {'dt': 3, 'val': np.int64(4)}, {'dt': 4, 'val': float('inf')}],
        {'srate': 100, 'vals': np.array([1.0, np.nan, 2.0])},
        [{'dt': 1, 'val': 'N'}],
    ])
    assert r == [[{'dt': 2, 'val': 3.5}, {'dt': 3, 'val': 4}], {'srate': 100, 'vals': [1.0, None, 2.0]}, [{'dt': 1, 'val': 'N'}]]
    assert type(r[0][1]['val']) is int
    json.dumps(r, allow_nan=False)
    assert clean_result(None) is None


def test_state_store_is_per_caller_and_bounded():
    s = StateStore(maxsize=3)
    s.get(('f', 'bed1'))['x'] = 1
    assert s.get(('f', 'bed1')) == {'x': 1} and s.get(('f', 'bed2')) == {} and s.get(('g', 'bed1')) == {}
    s.get(('f', 'bed1'))  # most recently used
    s.get(('f', 'bed3'))
    assert len(s) == 3 and s.get(('f', 'bed1')) == {'x': 1}
    assert s.get(('f', 'bed2')) == {}


# ---- filters ----------------------------------------------------------------

def test_eeg_total_power_is_in_uv2():
    t = np.arange(128 * 60) / 128
    # 10 uV sine at 10 Hz: power 50 uV2 = 16.99 dB re 1 uV2 (the baseline removal takes 0.3 dB)
    r = run('eeg_fft', {'EEG': {'srate': 128, 'vals': (10 * np.sin(2 * np.pi * 10 * t)).tolist()}})
    assert abs(val(r[0]) - 10 * np.log10(50)) < 0.5
    assert abs(val(r[2]) - 10) <= 0.5 and val(r[5]) > 99  # median frequency, alpha share
    r2 = run('eeg_fft', {'EEG': {'srate': 128, 'vals': (100 * np.sin(2 * np.pi * 10 * t)).tolist()}})
    assert abs(val(r2[0]) - val(r[0]) - 20) < 1e-6  # 10 x amplitude = + 20 dB
    # the same sine sampled at 250 Hz has the same power (the unnormalised value moved with the rate)
    t = np.arange(250 * 60) / 250
    r3 = run('eeg_fft', {'EEG': {'srate': 250, 'vals': (10 * np.sin(2 * np.pi * 10 * t)).tolist()}})
    # (the 91-sample baseline removal is twice as short in time at 250 Hz and takes 0.8 dB at 10 Hz)
    assert abs(val(r3[0]) - 10 * np.log10(50)) < 1.0
    assert run('eeg_fft', {'EEG': {'srate': 128, 'vals': [0.0] * 7680}}) is None


def test_hrv_spectrum():
    names = ['SDNN', 'RMSSD', 'pNN50', 'NNI', 'TP', 'VLF', 'LF', 'HF', 'LF_HF']
    # perfectly regular rhythm: no variability at all (VLF was 67,713 ms2)
    r = dict(zip(names, run('ecg_hrv', {'ECG': synth_ecg(lambda t: 800.0)})))
    assert val(r['SDNN']) < 1 and val(r['VLF']) < 1 and val(r['TP']) < 1
    # 20-ms swing at 0.25 Hz: variance 200 ms2, all of it in HF. Linear interpolation between
    # beats (1.25 per second) passes 77 % of the power at this frequency.
    r = dict(zip(names, run('ecg_hrv', {'ECG': synth_ecg(lambda t: 800 + 20 * np.sin(2 * np.pi * 0.25 * t))})))
    assert 130 < val(r['HF']) < 210 and val(r['LF']) < 5 and val(r['VLF']) < 5
    assert abs(val(r['SDNN']) ** 2 - 200) < 30
    # 30-ms swing at 0.1 Hz: variance 450 ms2 in LF
    r = dict(zip(names, run('ecg_hrv', {'ECG': synth_ecg(lambda t: 800 + 30 * np.sin(2 * np.pi * 0.1 * t))})))
    assert 380 < val(r['LF']) < 470 and val(r['HF']) < 10 and val(r['LF_HF']) > 30


def test_hrv_beat_at_the_edge_does_not_fail():
    e = synth_ecg(lambda t: 800.0, dur=60)
    x = np.array(e['vals'])
    k = np.arange(-12, 13)
    x[-26:-1] += np.exp(-k ** 2 / 8.0)  # a beat 50 ms before the end
    r = run('ecg_hrv', {'ECG': {'srate': 250, 'vals': x.tolist()}}, interval=60)
    assert r is not None and len(r[3]) > 50
    assert run('ecg_hrv', {'ECG': {'srate': 250, 'vals': [0.0] * 15000}}, interval=60) is None


def test_qrs_detector_without_beats():
    r = run('ecg_qrs_detector', {'ECG': {'srate': 250, 'vals': [None] * 5000 + synth_ecg(lambda t: 800.0, dur=20)['vals']}})
    # RPEAK, QRSW, AFIB, SQI, ARTIFACT: quality marks for every beat
    assert len(r) == 5 and len(r[0]) == len(r[1]) == len(r[4]) > 10
    r = run('ecg_qrs_detector', {'ECG': {'srate': 250, 'vals': [None] * 5000}})  # used to fail
    assert r is not None and r[0] == [] and r[1] == []


def test_ptt_outputs_and_order():
    srate, dur, delay = 250, 30, 0.25
    ecg = synth_ecg(lambda t: 800.0, dur=dur, srate=srate)
    # R peaks at 1.0 + 0.8 k s; each pulse starts 250 ms later, its foot about 40 ms before
    # that start and its peak 200 ms after it
    pleth = synth_pulse(dur=dur, srate=srate, hr=75, mod=0, delay=1.0 + delay)
    r = run('pleth_ptt', {'ECG': ecg, 'PLETH': pleth})
    ptt_min, ptt_dmax, ptt_max, r_peak = r
    assert len(ptt_min) > 20 and len(ptt_min) == len(ptt_dmax) == len(ptt_max)
    assert all(rec['val'] == 1 for rec in r_peak) and len(r_peak) >= 29  # the 4th output is R_PEAK
    # R peaks of the overlap (the first 5 s) were given by the window before
    assert min(rec['dt'] for rec in r_peak) >= 5
    for a, b, c in zip(ptt_min, ptt_dmax, ptt_max):
        assert 0 < a['val'] < b['val'] < c['val'] < 800  # foot, steepest slope, peak of one pulse
    assert abs(np.median([x['val'] for x in ptt_max]) - 450) < 30
    assert 150 < np.median([x['val'] for x in ptt_min]) < 280


ABOY = {'method': 'Aboy'}


def test_ppv_default_is_philips_type():
    if REF:
        import pytest
        pytest.skip('the Python reference has only the Aboy method')
    r = run('abp_ppv', {'ART': synth_pulse(dur=40, mod=0.08)})
    assert 10 < val(r[0]) < 22 and val(r[0]) == round(val(r[0])) and r[1] == [] and r[2] == []


def test_ppv_and_state_per_bed():
    r = run('abp_ppv', {'ART': synth_pulse(dur=30, mod=0.08)}, ABOY)
    ppv, spv, rr = (val(x) for x in r)
    assert 10 < ppv < 22 and abs(rr - 15) < 2 and 0 < spv < 15  # amplitude +-8 % -> PPV 16 %
    # one bed's smoothing must not pull another bed's value: A has PPV 16 %, B 30 %
    a, b = {}, {}
    va = val(run('abp_ppv', {'ART': synth_pulse(dur=30, mod=0.08)}, ABOY, state=a)[0])
    vb = val(run('abp_ppv', {'ART': synth_pulse(dur=30, mod=0.15)}, ABOY, state=b)[0])
    vb_alone = val(run('abp_ppv', {'ART': synth_pulse(dur=30, mod=0.15)}, ABOY)[0])
    assert vb == vb_alone and vb > va + 8
    if REF:
        assert a['last_ppv'] != b['last_ppv']
    else:
        assert a['_session'] is not b['_session']
    # too irregular / no valid breath: tracks may be empty, never NaN
    flat = run('abp_ppv', {'ART': {'srate': 100, 'vals': [80.0] * 3000}})
    assert flat is None or all(isinstance(t, list) for t in flat)


def test_pvi_envelopes_are_not_truncated():
    # a pleth of amplitude 1.0 (0-1 scale): whole-number envelopes made the pulse 0 or 1
    st = {}
    r = run('pleth_pvi', {'PLETH': synth_pulse(dur=40, base=0.2, amp=1.0, mod=0.08)}, state=st)
    assert len(r) == 2 and len(r[1]) >= 3
    assert all(8 < p['val'] < 25 for p in r[1])  # amplitude +-8 % -> about 16 %
    if REF:
        assert st['pp'] == r[1][-1]['val']  # carried to the next call of this bed
    assert run('pleth_pvi', {'PLETH': {'srate': 100, 'vals': [1.0] * 500}}) is None  # too short


def test_spi_histogram_bin():
    if REF:
        mod = importlib.import_module('pleth_spi')
        h = mod.Histogram(0, 100, 1000)
        for _ in range(5):
            h.learn(50)
        assert h.getbin(1000) == 999 and h.getbin(100) == 999 and h.getbin(-1) == 0
        h.learn(1000)
        h.learn(1000)  # the count in the last bin was returned as the bin number
        assert h.bins[999] == 2 and h.total == 7
    st1, st2 = {}, {}
    run('pleth_spi', {'PLETH': synth_pulse(dur=30, base=10, amp=5, mod=0)}, state=st1)
    run('pleth_spi', {'PLETH': synth_pulse(dur=30, base=10, amp=50, mod=0)}, state=st2)
    if not REF:
        assert st1['_session'] is not st2['_session']  # one histogram per bed
        return
    assert st1['hist_ppga'].bins != st2['hist_ppga'].bins  # one histogram per bed


def test_pkpd_state_and_syringe_change():
    opt = {'model': 'Schnider', 'age': 50, 'sex': 'M', 'ht': 170, 'wt': 70}

    def call(state, vols, t0=0):
        inp = {'PUMP1_VOL': [{'dt': k + 1, 'val': v} for k, v in enumerate(vols)], 'PUMP1_CONC': [{'dt': 0, 'val': 20}]}
        return run('pkpd_3comp', inp, opt, state=state)

    a, b = {}, {}
    ra = call(a, [0.1 * (k + 1) for k in range(10)])  # bed A: 0.1 mL/s of 2 % propofol
    rb = call(b, [0.0] * 10)                           # bed B: nothing infused
    assert ra[0][-1]['val'] > 1 and all(x['val'] == 0 for x in rb[0])
    rb = call(b, [0.0] * 10)
    assert all(x['val'] == 0 for x in rb[0])  # bed B never sees bed A's drug
    # new syringe: the counter restarts at 0.1 mL. The concentration must keep rising.
    cp_before = ra[0][-1]['val']
    ra = call(a, [0.1 * (k + 1) for k in range(10)])
    assert min(x['val'] for x in ra[0]) > 0 and ra[0][0]['val'] > cp_before * 0.9
    assert all(x['val'] >= 0 for x in ra[1])


def test_nirs_cox():
    rng = np.random.default_rng(0)
    t = np.arange(0, 300, 2.0)  # samples exactly on the 10-s bin edges too
    mbp = 80 + 10 * np.sin(2 * np.pi * t / 120)
    sco = 60 + 0.3 * (mbp - 80) + rng.normal(0, 0.05, len(t))
    inp = {'ART1_MBP': [{'dt': float(a), 'val': float(b)} for a, b in zip(t, mbp)],
           'SCO2_R': [{'dt': float(a), 'val': float(b)} for a, b in zip(t, sco)]}
    r = run('nirs_cox', inp)
    assert abs(val(r[1]) - 0.3) < 0.02 and val(r[2]) > 0.98 and len(r[3]) == 30
    assert abs(val(r[0]) - np.mean(mbp)) < 0.5  # the edge samples (dt = 0, 10, ...) are counted
    # constant pressure, or one point: no correlation to report
    flat = {'ART1_MBP': [{'dt': float(a), 'val': 80.0} for a in t], 'SCO2_R': inp['SCO2_R']}
    r = run('nirs_cox', flat)
    assert r[1] == [] and r[2] == [] and val(r[0]) == 80
    r = run('nirs_cox', {'ART1_MBP': inp['ART1_MBP'][:3], 'SCO2_R': inp['SCO2_R'][:3]})
    assert r[1] == [] and r[2] == []


def test_resp_compliance_by_cfg_names():
    srate, n = 50, 500
    t = np.arange(n) / srate
    ph = (t * 15 / 60) % 1
    flow = np.where(ph < 1 / 3, 0.375, -0.375 * 3 * np.exp(-(ph - 1 / 3) * 9))  # L/s
    vol = np.zeros(n)
    for k in range(1, n):
        vol[k] = 0 if ph[k] < ph[k - 1] else max(0.0, vol[k - 1] + flow[k] * 1000 / srate)
    awp = 5 + vol / 50 + 10 * flow  # compliance 50 mL/cmH2O, resistance 10, PEEP 5
    tracks = [{'srate': srate, 'vals': x.tolist()} for x in (vol, flow * 60, awp)]
    for names in (('VOL', 'flow', 'awp'), ('VOL', 'AWF', 'AWP')):  # cfg names, and the old fixed names
        r = run('resp_compliance', dict(zip(names, tracks)))
        assert len(r[1]) > 20
        assert abs(np.median([x['val'] for x in r[1]]) - 50) < 1
        assert abs(np.median([x['val'] for x in r[2]]) - 10) < 0.5
        assert abs(np.median([x['val'] for x in r[3]]) - 5) < 0.5


def test_mtwa_alternans_amplitude():
    srate, n_beats, rr = 500, 300, 0.8
    x = np.zeros(int((n_beats + 2) * rr * srate))
    k = np.arange(-150, 151)
    qrs = np.exp(-(k / 5.0) ** 2)
    twave = 0.2 * np.exp(-((k - 0) / 30.0) ** 2)
    for b in range(n_beats):
        r = int((1 + b * rr) * srate)
        x[r - 150:r + 151] += qrs
        alt = 0.010 if b % 2 else -0.010  # T wave alternates by +-10 uV
        x[r + 90 - 150:r + 90 + 151] += twave * (1 + alt / 0.2)
    r = run('ecg_mtwa', {'ECG': {'srate': srate, 'vals': x.tolist()}}, interval=len(x) / srate)
    volts = [v['val'] for v in r[3]]
    assert len(volts) >= 3 and all(3 < v < 11 for v in volts), volts  # uV, of the order of 10
    assert all(v['val'] > 3 for v in r[4]) and all(p['val'] == 1 for p in r[2])
    # without alternans: nothing above the noise
    x0 = np.zeros_like(x)
    for b in range(n_beats):
        r0 = int((1 + b * rr) * srate)
        x0[r0 - 150:r0 + 151] += qrs
        x0[r0 + 90 - 150:r0 + 90 + 151] += twave
    x0 += np.random.default_rng(0).normal(0, 0.002, len(x0))
    r = run('ecg_mtwa', {'ECG': {'srate': srate, 'vals': x0.tolist()}}, interval=len(x0) / srate)
    assert all(v['val'] < 3 for v in r[3])


def _torch():
    if not REF:  # the Rust core has the models built in
        return
    try:
        import torch  # noqa: F401
    except ImportError:
        import pytest
        pytest.skip('needs torch')


def test_beat_noise_peaks_do_not_depend_on_the_sort():
    """Of two equally high peaks closer than 0.15 s the later is kept, whatever NumPy's sort does."""
    if not REF:
        import pytest
        pytest.skip('a function of the Python reference implementation')
    _torch()
    mod = importlib.import_module('ecg_beat_noise_detector')
    x = np.zeros(400)
    for p in range(10, 390, 7):  # 55 local maxima of the same height, 7 samples apart
        x[p] = 1.0
    x[200] = 2.0
    peaks = mod.process_peaks(x, 100).tolist()
    assert 200 in peaks and all(b - a >= 15 for a, b in zip(peaks, peaks[1:]))
    # walking down from the last peak: every third one (21 samples) is kept until the high one
    assert peaks[-4:] == [325, 346, 367, 388] and 381 not in peaks


def test_hpi_accepts_missing_samples():
    """A wave with a few nulls is interpolated (np.isnan failed on None); mostly nulls: no value."""
    _torch()
    t = np.arange(3000) / 100
    ph = (t * 70 / 60) % 1
    x = 70 + 45 * np.exp(-((ph - 0.2) / 0.1) ** 2) + 15 * np.exp(-((ph - 0.5) / 0.12) ** 2)
    vals = x.tolist()
    r0 = run('abp_hpi', {'ART': {'srate': 100, 'vals': vals}})
    assert r0 is not None and 0 <= val(r0[0]) <= 100
    vals[500:520] = [None] * 20
    r1 = run('abp_hpi', {'ART': {'srate': 100, 'vals': vals}})
    assert r1 is not None and abs(val(r1[0]) - val(r0[0])) <= 5
    assert run('abp_hpi', {'ART': {'srate': 100, 'vals': [None] * 2000 + vals[:1000]}}) is None


if __name__ == '__main__':
    for _name, _fn in sorted(globals().items()):
        if _name.startswith('test_') and callable(_fn):
            _fn()
            print('ok', _name)
