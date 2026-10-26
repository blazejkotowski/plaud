"""How tonal generated audio is, next to real: the share of energy in spectral peaks (8192 points, 60 Hz-5 kHz, 6 dB over
the +-7-bin mean) and the median spectral flatness, averaged over a directory's gNN.wav.

  python experiments/prior_flow/tonality.py LABEL=DIR [...]
"""
import glob
import sys

import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d

for arg in sys.argv[1:]:
  label, d = arg.split("=", 1)
  out = []
  for p in sorted(glob.glob(f"{d}/g*.wav")):
    x, fs = sf.read(p); x = x.mean(1) if x.ndim > 1 else x
    N = 8192
    S = np.abs(np.fft.rfft(np.stack([x[i:i + N] * np.hanning(N) for i in range(0, len(x) - N, 4096)]), axis=1)) ** 2
    f = np.fft.rfftfreq(N, 1 / fs); P = S[:, (f > 60) & (f < 5000)]
    pk = (P >= np.roll(P, 1, 1)) & (P > np.roll(P, -1, 1)) & (P > 4 * uniform_filter1d(P, 15, axis=1))
    out.append([(P * pk).sum() / P.sum(), np.median(np.exp(np.mean(np.log(P + 1e-20), 1)) / np.mean(P, 1))])
  m = np.mean(out, 0)
  print(f"  {label:14s} energy in peaks {m[0]:.2f}, median flatness {m[1]:.4f}  ({len(out)} passages)")
