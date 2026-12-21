"""Load 1-second clips and turn them into low-frequency spectrograms."""
import csv
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, stft

SR = 4000              # wingbeats sit below 1500 Hz, so 4 kHz is enough
N_FFT = 512            # 128 ms window, 7.8 Hz per frequency bin
HOP = 64               # 16 ms step
FMIN, FMAX = 60, 1500  # Hz

_open = {}             # recordings that are already open


def read_labels(path="data/labels.csv"):
    with open(path, newline="") as f:
        return [(r["recording"], float(r["time_s"]), r["label"]) for r in csv.DictReader(f)]


def open_recording(name):
    if name not in _open:
        path = f"data/audio/{name}.wav"
        try:
            _open[name] = wavfile.read(path, mmap=True)   # does not load the whole file
        except ValueError:                                # 24-bit files cannot be mapped
            _open[name] = wavfile.read(path)
    return _open[name]


def load_clip(name, time_s, seconds=1.0):
    """Clip centred on time_s: first channel, 4 kHz, average removed."""
    sr, x = open_recording(name)
    n = int(seconds * sr)
    start = min(max(int((time_s - seconds / 2) * sr), 0), len(x) - n)
    clip = x[start:start + n]
    if clip.ndim == 2:
        clip = clip[:, 0]
    clip = clip.astype(np.float64)
    clip -= clip.mean()
    g = gcd(sr, SR)
    return resample_poly(clip, SR // g, sr // g)


def spectrogram(clip):
    """Return frequencies, times and power in dB. The clip average is 0 dB, so loudness is removed."""
    f, t, z = stft(clip, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=None)
    keep = (f >= FMIN) & (f <= FMAX)
    db = 10 * np.log10(np.abs(z[keep]) ** 2 + 1e-12)
    return f[keep], t, db - db.mean()