"""Stores a weight file (OVW1, float32) smaller, as OVW2:
    quantize_weights.py IN.ovw OUT.ovw f16|int8 [KEEP_PREFIX ...]
f16: every tensor as float16. int8: tensors with two or more axes as int8 with one scale per
first-axis slice (output channel), max|w|/127; the others (biases, normalisation) stay float32.
Tensors whose names start with a KEEP_PREFIX stay float32 (sv_dlapco: fnn., the layer that
takes raw age / sex / weight / height, where int8 moves SV by about 14 mL).
The Rust core turns both back into float32 when it loads them (nn.rs Weights::parse)."""
import struct, sys
import numpy as np

def read(path):
    b = open(path, 'rb').read()
    assert b[:4] == b'OVW1'
    n, = struct.unpack_from('<I', b, 4); p = 8; out = []
    for _ in range(n):
        nl, = struct.unpack_from('<H', b, p); name = b[p+2:p+2+nl]; p += 2 + nl
        nd = b[p]; p += 1
        dims = struct.unpack_from('<%dI' % nd, b, p); p += 4 * nd
        cnt = int(np.prod(dims)) if nd else 1
        out.append((name, dims, np.frombuffer(b, '<f4', cnt, p).copy())); p += 4 * cnt
    return out

def write(path, tensors, mode, keep=()):
    o = [b'OVW2', struct.pack('<I', len(tensors))]
    for name, dims, v in tensors:
        kept = name.decode().startswith(tuple(keep)) if keep else False
        o += [struct.pack('<H', len(name)), name, bytes([len(dims)]), struct.pack('<%dI' % len(dims), *dims)]
        if kept:
            o += [b'\x00', v.astype('<f4').tobytes()]
        elif mode == 'f16' and np.all(np.abs(v) < 6e4):
            o += [b'\x01', v.astype('<f2').tobytes()]
        elif mode == 'int8' and len(dims) >= 2:
            w = v.reshape(dims[0], -1)
            scale = np.abs(w).max(axis=1) / 127.0
            scale[scale == 0] = 1.0
            q = np.clip(np.round(w / scale[:, None]), -127, 127).astype(np.int8)
            o += [b'\x02', scale.astype('<f4').tobytes(), q.tobytes()]
        else:
            o += [b'\x00', v.astype('<f4').tobytes()]
    open(path, 'wb').write(b''.join(o))

if __name__ == '__main__':
    write(sys.argv[2], read(sys.argv[1]), sys.argv[3], sys.argv[4:])
