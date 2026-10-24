"""Tonal-structure metric: how much of the original's harmonic peaks survive, measured on a fine spectrogram.

A partial played as a steady sinusoid makes a narrow, tall peak in a long-window spectrum (16384 at 48 kHz: 2.9 Hz
bins, 0.34 s); the same energy played as a noise band (random phase, or a frequency that wanders frame to frame) makes
a wide, low bump. So per frame, the peak contrast C = level - local floor (20th percentile over +-45 Hz) is compared at
the original's peaks (C_orig > 10 dB, within 60 dB of the frame's loudest bin):

  tonal20 = energy-weighted mean of max(0, min(C_orig, 20) - min(C_recon, 20)) over those peaks, dB (0 = every peak
            stands at least as clear of its floor, up to 20 dB)

The cap: past ~20 dB a partial already sounds tonal (uncapped, passage 4's 40 dB partials played at 20 dB scored as
badly as passage 1's noise). Capped, it matches the user's ears on the drone bench: spectral synth p00 8.6, p01 1.0,
p02 7.5, p03 1.5 dB; factory p00 4.9 (rated above the spectral synth there).

reported for the low band (30-500 Hz), the mid band (500-4000 Hz) and both. Written for the drone bench, where the
spectral synth's passages 1 and 3 (energy under 500 Hz, partials 10-100 Hz apart) sound like noise with a hint of
harmony and passages 2 and 4 (500-2000 Hz, well-separated partials) sound right.

  python experiments/tonal/tonal.py DIR [DIR ...]      (DIR holds pNN_orig.wav, pNN_recon.wav)
"""

import glob
import os
import sys

import numpy as np
import scipy.ndimage as nd
import scipy.signal as ss
import soundfile as sf

N_FFT, HOP = 16384, 4096
CAP = 20.0
BANDS = {"lo": (30.0, 500.0), "mid": (500.0, 4000.0), "all": (30.0, 4000.0)}


def _spec(x, fs):
  f, _, Z = ss.stft(x, fs, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=None, padded=False)
  return f, 10.0 * np.log10(np.abs(Z) ** 2 + 1e-12)


def _mono(path):
  x, fs = sf.read(path, dtype="float64")
  return (x if x.ndim == 1 else x.mean(1)), fs


def scores(orig_path, recon_path):
  x, fs = _mono(orig_path)
  y, _ = _mono(recon_path)
  n = min(len(x), len(y))
  f, Lx = _spec(x[:n], fs)
  _, Ly = _spec(y[:n], fs)
  width = int(round(90.0 / (fs / N_FFT))) | 1
  Cx = Lx - nd.percentile_filter(Lx, 20, size=(width, 1), mode="nearest")
  Cy = Ly - nd.percentile_filter(Ly, 20, size=(width, 1), mode="nearest")
  up = np.zeros_like(Lx, dtype=bool)
  up[1:-1] = (Lx[1:-1] >= Lx[:-2]) & (Lx[1:-1] > Lx[2:])
  # the recon's peak may sit a bin or two off: take its best contrast within +-2 bins (~6 Hz)
  Cy_near = nd.maximum_filter(Cy, size=(5, 1), mode="nearest")
  peaks = up & (Cx > 10.0) & (Lx > Lx.max(0, keepdims=True) - 60.0)
  w = 10.0 ** (Lx / 10.0)
  out = {}
  for name, (a, b) in BANDS.items():
    m = peaks & ((f >= a) & (f < b))[:, None]
    out[f"tonal20_{name}"] = float((np.maximum(np.minimum(Cx, CAP) - np.minimum(Cy_near, CAP), 0.0) * w)[m].sum() / max(w[m].sum(), 1e-20)) if m.any() else float("nan")
  return out


def main():
  for d in sys.argv[1:]:
    rows = []
    for o in sorted(glob.glob(os.path.join(d, "p*_orig.wav"))):
      p = os.path.basename(o)[:3]
      r = os.path.join(d, f"{p}_recon.wav")
      if os.path.exists(r):
        s = scores(o, r)
        rows.append(s)
        print(f"  {p}  " + "  ".join(f"{k} {v:5.2f}" for k, v in s.items()))
    if rows:
      print(f"{d}: mean " + "  ".join(f"{k} {np.nanmean([r[k] for r in rows]):5.2f}" for k in rows[0]))


if __name__ == "__main__":
  main()
