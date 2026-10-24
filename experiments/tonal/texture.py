"""Spectral texture: how much the log magnitude fluctuates from frame to frame, recon vs original. The user hears the
2048 drone model as "phasy" while the original's own magnitudes through the same phase rebuild are clean; the decoder's
magnitudes are smoother in time than the original's (regression to the mean), and a static spectrum plays as phasy.

Per frame and bin (2048-point STFT, hop 256, dB), the fluctuation is the log magnitude minus its 11-frame (~60 ms)
moving average; its RMS over the loud bins (within 50 dB of the frame max), energy weighted, is taken per band, and

  tex_<band> = RMS fluctuation of the recon - that of the original, dB (negative = too smooth, positive = too rough)

  python experiments/tonal/texture.py DIR [DIR ...]      (DIR holds pNN_orig.wav, pNN_recon.wav)
"""

import glob
import os
import sys

import numpy as np
import scipy.ndimage as nd
import scipy.signal as ss
import soundfile as sf

N_FFT, HOP, AVG = 2048, 256, 11
BANDS = {"lo": (30.0, 500.0), "mid": (500.0, 4000.0), "hi": (4000.0, 16000.0)}


def _mono(path):
  x, fs = sf.read(path, dtype="float64")
  return (x if x.ndim == 1 else x.mean(1)), fs


def fluct(x, fs, ref_L=None):
  """Per-band RMS fluctuation (dB); the loud-bin mask and weights come from ref_L (the original's levels)."""
  f, _, Z = ss.stft(x, fs, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=None, padded=False)
  L = 10.0 * np.log10(np.abs(Z) ** 2 + 1e-12)
  R = L if ref_L is None else ref_L
  d = L - nd.uniform_filter1d(L, AVG, axis=1, mode="nearest")
  m = R > R.max(0, keepdims=True) - 50.0
  w = 10.0 ** (R / 10.0)
  out = {}
  for name, (a, b) in BANDS.items():
    k = m & ((f >= a) & (f < b))[:, None]
    out[name] = float(np.sqrt((w * d * d)[k].sum() / max(w[k].sum(), 1e-20))) if k.any() else float("nan")
  return out, L


def scores(orig_path, recon_path):
  x, fs = _mono(orig_path)
  y, _ = _mono(recon_path)
  n = min(len(x), len(y))
  fx, Lx = fluct(x[:n], fs)
  fy, _ = fluct(y[:n], fs, Lx)
  return {f"tex_{k}": fy[k] - fx[k] for k in BANDS}


def main():
  for d in sys.argv[1:]:
    rows = []
    for o in sorted(glob.glob(os.path.join(d, "p*_orig.wav"))):
      r = o.replace("_orig.wav", "_recon.wav")
      if os.path.exists(r):
        rows.append((os.path.basename(o)[:3], scores(o, r)))
    print(f"{d}: " + " | ".join(f"{p} " + " ".join(f"{v:+5.2f}" for v in s.values()) for p, s in rows))


if __name__ == "__main__":
  main()
