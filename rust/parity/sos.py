"""The band-pass of the Rust core, for the Python side of the parity tests."""
import numpy as np
from scipy.signal import sosfiltfilt


def band_pass_sos(data, srate, fl, fh, order=5):
    """Same Butterworth band-pass as second-order sections (what the Rust core filters with)."""
    if fl > fh:
        fl, fh = fh, fl
    nyq = 0.5 * srate
    wl, wh = 2 * np.tan(np.pi * fl / nyq / 2), 2 * np.tan(np.pi * fh / nyq / 2)
    wo, bw = np.sqrt(wl * wh), wh - wl
    k = np.arange(1, order + 1)
    d = np.exp(1j * np.pi * (2 * k - 1 + order) / (2 * order)) * bw / 2
    disc = np.sqrt(d * d - wo * wo)
    p = np.stack([d + disc, d - disc], 1).ravel()
    gain = bw ** order * np.real(2.0 ** order / np.prod(2 - p))
    pd = (2 + p) / (2 - p)
    cplx = pd[pd.imag > 1e-12 * np.maximum(np.abs(pd), 1)]
    real = np.sort(pd[np.abs(pd.imag) <= 1e-12 * np.maximum(np.abs(pd), 1)].real)
    secs = [(-2 * q.real, abs(q) ** 2) for q in cplx] + [(-(a + b), a * b) for a, b in zip(real[::2], real[1::2])]
    secs.sort(key=lambda s: s[1])
    sos = np.array([[gain if i == 0 else 1, 0, -(gain if i == 0 else 1), 1, a1, a2] for i, (a1, a2) in enumerate(secs)])
    data = np.asarray(data, dtype=np.float64)
    if data.size == 0:
        raise IndexError('index 0 is out of bounds for axis 0 with size 0')  # as opendsp.filtfilt
    return sosfiltfilt(sos, data, padlen=min(3 * (2 * len(sos) + 1), data.size - 1))
