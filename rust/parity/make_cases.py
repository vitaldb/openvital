"""Cut native-rate test segments from VitalDB Open .vital files for the parity tests.

    python rust/parity/make_cases.py VITAL_DIR OUT_DIR [N_FILES] [MINUTES]

Per file one npz: ecg (500 Hz), pleth (500 Hz), eeg (128 Hz) as float arrays with NaN for
gaps, and ppf_vol / mbp / sco2 as (dt, val) rows, all for the same MINUTES starting 30 min
into the record. Tracks a file lacks are stored empty. Files are read one after another.
"""
import os
import sys

import numpy as np
import vitaldb

src, dst = sys.argv[1], sys.argv[2]
n_files = int(sys.argv[3]) if len(sys.argv) > 3 else 12
minutes = float(sys.argv[4]) if len(sys.argv) > 4 else 20
os.makedirs(dst, exist_ok=True)
WAVES = {'ecg': ('SNUADC/ECG_II', 500), 'pleth': ('SNUADC/PLETH', 500), 'eeg': ('BIS/EEG1_WAV', 128)}
NUMS = {'ppf_vol': 'Orchestra/PPF20_VOL', 'mbp': 'Solar8000/ART_MBP', 'sco2': 'Invos/SCO2_R'}
done = 0
for name in sorted(os.listdir(src)):
    if done >= n_files:
        break
    out = os.path.join(dst, name.replace('.vital', '.npz'))
    if os.path.exists(out):
        done += 1
        continue
    vf = vitaldb.VitalFile(os.path.join(src, name), [w[0] for w in WAVES.values()] + list(NUMS.values()))
    t0, t1 = vf.dtstart + 1800, vf.dtstart + 1800 + minutes * 60
    if vf.dtend < t1:
        continue
    d = {}
    for key, (trk, hz) in WAVES.items():
        x = vf.to_numpy([trk], 1 / hz)[:, 0] if trk in vf.trks else np.zeros(0)
        d[key] = x[int(1800 * hz):int((1800 + minutes * 60) * hz)].astype(np.float64)
    for key, trk in NUMS.items():
        rows = [(r['dt'] - t0, r['val']) for r in vf.trks[trk].recs if t0 <= r['dt'] < t1] if trk in vf.trks else []
        d[key] = np.array(rows, dtype=np.float64).reshape(-1, 2)
    if np.isfinite(d['ecg']).mean() < 0.9 or np.isfinite(d['pleth']).mean() < 0.9:
        continue
    np.savez_compressed(out, **d)
    done += 1
    print(name, {k: v.shape for k, v in d.items()}, flush=True)
