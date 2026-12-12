"""Write the weights of the model filters in the flat format the Rust core embeds.

    python rust/parity/export_weights.py      # -> rust/crates/openvital-core/weights/*.ovw

Run it once in an environment with torch (abp_hpi, sv_dlapco, ecg_beat_noise_detector) and
once in one with keras (ecg_classifier); each run writes the models it can read.

File: b'OVW1', u32 tensor count, then per tensor: u16 name length, name (utf-8), u8 ndim,
u32 dims..., float32 little-endian values in C order.
Layouts are those of torch: Conv1d (out, in, kernel), Linear (out, in). Keras kernels
(kernel, in, out) and (in, out) are transposed to them.
"""
import os
import struct

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
src = os.path.join(here, 'pyfilters')
dst = os.path.join(here, '..', 'crates', 'openvital-core', 'weights')
os.makedirs(dst, exist_ok=True)


def write(fname, tensors):
    with open(os.path.join(dst, fname), 'wb') as f:
        f.write(b'OVW1' + struct.pack('<I', len(tensors)))
        for name, a in tensors:
            a = np.ascontiguousarray(a, dtype='<f4')
            nb = name.encode()
            f.write(struct.pack('<H', len(nb)) + nb + struct.pack('<B', a.ndim) + struct.pack(f'<{a.ndim}I', *a.shape))
            f.write(a.tobytes())
    print(fname, len(tensors), 'tensors', sum(int(np.size(a)) for _, a in tensors), 'values')


try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    for pth, out in (('model_hpi_state_dict_v1.pth', 'abp_hpi.ovw'), ('model_dlapco_v1.pth', 'sv_dlapco.ovw'),
                     ('UniMSNet.pth', 'ecg_beat_noise_detector.ovw')):
        sd = torch.load(os.path.join(src, pth), map_location='cpu')
        write(out, [(k, v.numpy()) for k, v in sd.items() if not k.endswith('num_batches_tracked')])

try:
    import keras
except ImportError:
    keras = None
if keras is not None:
    for h5, out in (('model_beat.h5', 'ecg_classifier_beat.ovw'), ('model_rhythm.h5', 'ecg_classifier_rhythm.ovw')):
        m = keras.models.load_model(os.path.join(src, h5), compile=False)
        tensors = []
        k = {'Conv1D': 0, 'Dense': 0}
        for layer in m.layers:
            kind = layer.__class__.__name__
            if kind not in k:
                continue
            w, b = [np.asarray(x) for x in layer.get_weights()]
            w = w.transpose(2, 1, 0) if kind == 'Conv1D' else w.T
            pre = f"{'conv' if kind == 'Conv1D' else 'dense'}{k[kind]}"
            k[kind] += 1
            tensors += [(pre + '.weight', w), (pre + '.bias', b)]
        write(out, tensors)
