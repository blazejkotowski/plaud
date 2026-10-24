"""env20 by band: mean level bias and mean |error| (dB, 20 ms envelopes, 48 log bands as aligned.py) and each band's
weight in env20, over p00-p03.

  python experiments/stft/per_band.py DIR [DIR ...]
"""

import os
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "metrics"))
import aligned  # noqa: E402


def per_band(d):
  out = []
  for p in ("p00", "p01", "p02", "p03"):
    xo, fs = aligned._load(f"{d}/{p}_orig.wav")
    xr, _ = aligned._load(f"{d}/{p}_recon.wav")
    n = min(len(xo), len(xr))
    Po, fc = aligned.band_power(xo[:n], fs)
    Pr, _ = aligned.band_power(xr[:n], fs)
    floor = 10 * np.log10(Po.max()) - 80
    k = int(0.02 * fs / 128)
    Do, Dr = aligned._db(uniform_filter1d(Po, k, axis=1), floor), aligned._db(uniform_filter1d(Pr, k, axis=1), floor)
    share = Po.mean(1) / Po.mean(1).sum()
    w = np.log1p(share * 48); w /= w.sum()
    out.append(((Dr - Do).mean(1), np.abs(Dr - Do).mean(1), w))
  return fc, [np.mean([o[i] for o in out], 0) for i in range(3)]


if __name__ == "__main__":
  for d in sys.argv[1:]:
    fc, (bias, err, w) = per_band(d)
    print(f"{d}: env20 {(err * w).sum():.2f}; weighted bias {(bias * w).sum():+.2f} dB")
    groups = [(0, 12), (12, 20), (20, 28), (28, 36), (36, 48)]
    print("   " + "  ".join(f"{fc[a]:.0f}-{fc[b - 1]:.0f} Hz: bias {np.average(bias[a:b], weights=w[a:b] + 1e-9):+.1f} err {np.average(err[a:b], weights=w[a:b] + 1e-9):.1f} (w {w[a:b].sum():.2f})" for a, b in groups))
