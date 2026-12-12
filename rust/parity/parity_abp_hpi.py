"""Parity of abp_hpi on continuous arterial waves.

    python rust/parity/parity_abp_hpi.py CASES_DIR [N_CASES] [URL]

The 100 Hz pieces of a case are 10 s long and often not adjacent, so parity_all.py (which
lays them on a time axis) gives the filter mostly gaps. Here every pair of adjacent pieces
is one 20-s request. Prints how many windows agree and the distribution of the values.
"""
import copy
import glob
import gzip
import json
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, 'pyfilters'), os.path.join(here, '..', '..')]
import abp_hpi  # noqa: E402
import openvital  # noqa: E402
import urllib.request  # noqa: E402

folder = sys.argv[1]
n_cases = int(sys.argv[2]) if len(sys.argv) > 2 else 20
url = sys.argv[3] if len(sys.argv) > 3 else 'http://127.0.0.1:3111'
n = same = null = 0
diffs, vals = [], []
for ci, f in enumerate(sorted(glob.glob(os.path.join(folder, '*.npz')))[:n_cases]):
    d = np.load(f)
    idx, x = d['abp_idx'], d['abp_x']
    for k in np.nonzero(np.diff(idx) == 1)[0][:100]:
        w = np.concatenate([x[k], x[k + 1]])
        inp = {'ART': {'srate': 100, 'vals': [None if np.isnan(v) else float(v) for v in w]}}
        cfg = copy.deepcopy(abp_hpi.cfg)
        p = json.loads(json.dumps(openvital.clean_result(abp_hpi.run(copy.deepcopy(inp), [], cfg))))
        body = gzip.compress(json.dumps({'invokeid': f'hpi-{ci}', 'interval': 20, 'overlap': 10, 'options': [], 'inputs': inp}).encode(), 1)
        with urllib.request.urlopen(urllib.request.Request(f'{url}/abp_hpi', data=body, method='POST')) as r:
            q = json.loads(gzip.decompress(r.read()))
        n += 1
        same += p == q
        null += p is None and q is None
        if p is not None and q is not None:
            diffs.append(abs(p[0][0]['val'] - q[0][0]['val']))
            vals.append(p[0][0]['val'])
print(f'abp_hpi: {n} windows, identical {same} ({100 * same / max(n, 1):.2f} %), both null {null}, '
      f'largest difference {max(diffs, default=0)}; python values: median {np.median(vals) if vals else None}, '
      f'5-95 % {np.percentile(vals, [5, 95]).tolist() if vals else None}')
