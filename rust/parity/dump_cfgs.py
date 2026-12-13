"""Write the filter list the Rust server returns on GET /, from the Python modules' cfg.

    python rust/parity/dump_cfgs.py        # -> rust/crates/openvital-core/filters.json

Same fields and defaults as `openvital/__main__.py` builds for its own GET /.
"""
import importlib
import json
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, 'pyfilters'), os.path.join(here, '..', '..')]
PORTED = ['abp_ppv', 'ecg_hrv', 'ecg_qrs_detector', 'eeg_fft', 'nirs_cox', 'pkpd_3comp',
          'pleth_dpop', 'pleth_ptt', 'pleth_pvi', 'pleth_spi', 'resp_compliance',
          'abp_hpi', 'sv_dlapco', 'ecg_classifier', 'ecg_beat_noise_detector', 'ecg_annotator', 'ecg_mtwa']
try:
    import keras  # noqa: F401
except ImportError:  # only cfg is read: a stand-in is enough where keras is not installed
    from unittest import mock
    sys.modules['keras'] = sys.modules['keras.models'] = mock.MagicMock()
out = []
for m in PORTED:
    cfg = importlib.import_module(m).cfg
    out.append({'modname': m, 'name': cfg.get('name', m), 'group': cfg.get('group', ''), 'desc': cfg.get('desc', ''),
                'interval': cfg.get('interval', 60), 'overlap': cfg.get('overlap', 0), 'inputs': cfg.get('inputs', []),
                'options': cfg.get('options', []), 'outputs': cfg.get('outputs', []),
                'license': cfg.get('license', ''), 'reference': cfg.get('reference', '')})
# filters written in Rust only (no Python reference) keep their entries
path = os.path.join(here, '..', 'crates', 'openvital-core', 'filters.json')
out += [c for c in json.load(open(path)) if c['modname'] not in PORTED]
with open(path, 'w') as f:
    json.dump(out, f)
print(len(out), 'filters')
