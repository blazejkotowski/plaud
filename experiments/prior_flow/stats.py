"""How close generated passages are to real ones, in distribution (there is no target to match frame by frame).

Controls (gNN_ctl.npy, [T, D] at the control rate), per dimension: mean and std, the std of the frame-to-frame step,
and the modulation spectrum (how the trajectory's variance splits over modulation rates: <1, 1-4, 4-16, 16-64,
>64 Hz), each as a log2 ratio to the real passages'. Audio (gNN.wav): onset rate (positive 5 ms envelope steps above
6 dB, per second), the 100 ms loudness spread in dB, and spectral flux, each next to the real value.

  python experiments/prior_flow/stats.py REAL_DIR LABEL=GEN_DIR [...]          (render.py outputs; --real for REAL_DIR)
"""

import glob
import os
import sys

import numpy as np
import soundfile as sf

RATE = 187.5
BANDS = [(0, 1), (1, 4), (4, 16), (16, 64), (64, 94)]


def ctl_stats(d):
  X = [np.load(p) for p in sorted(glob.glob(os.path.join(d, "g*_ctl.npy")))]
  mod = []
  for x in X:
    P = np.abs(np.fft.rfft(x - x.mean(0), axis=0)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    mod.append([P[(f >= lo) & (f < hi)].sum(0) for lo, hi in BANDS])
  mod = np.mean(mod, 0); mod = mod / mod.sum(0, keepdims=True)                     # [bands, D]
  A = np.concatenate(X)
  step = np.concatenate([np.diff(x, axis=0) for x in X])
  return A.mean(0), A.std(0), step.std(0), mod


def audio_stats(d):
  on, spread, flux = [], [], []
  for p in sorted(glob.glob(os.path.join(d, "g*.wav"))):
    x, fs = sf.read(p, dtype="float64"); x = x.mean(1) if x.ndim > 1 else x
    h = int(fs * 0.005)
    e = 10 * np.log10(np.add.reduceat(x ** 2, np.arange(0, len(x), h)) / h + 1e-10)
    on.append(np.sum(np.diff(e) > 6) / (len(x) / fs))
    h2 = int(fs * 0.1)
    l = 10 * np.log10(np.add.reduceat(x ** 2, np.arange(0, len(x), h2)) / h2 + 1e-10)
    spread.append(np.std(l[l > l.max() - 60]))
    S = np.abs(np.fft.rfft(np.stack([x[i:i + 2048] * np.hanning(2048) for i in range(0, len(x) - 2048, 512)]), axis=1))
    S = S / (S.sum(1, keepdims=True) + 1e-12)
    flux.append(np.mean(np.sqrt((np.diff(S, axis=0) ** 2).sum(1))) * 1e3)
  return np.mean(on), np.mean(spread), np.mean(flux)


def main():
  real = sys.argv[1]
  m0, s0, d0, mod0 = ctl_stats(real)
  a0 = audio_stats(real)
  D = len(m0)
  print(f"controls: log2(gen/real) of std | step std | modulation share <1,1-4,4-16,16-64,>64 Hz; per dim 0..{D - 1}")
  print(f"  {'real':14s} std {' '.join(f'{v:5.2f}' for v in s0)} | step {' '.join(f'{v:6.3f}' for v in d0)}")
  print(f"  {'':14s} mod " + " | ".join(" ".join(f"{v:.2f}" for v in mod0[:, j]) for j in range(D)))
  print(f"audio: onsets/s, 100 ms loudness spread dB, flux;  real {a0[0]:5.2f} {a0[1]:5.1f} {a0[2]:6.2f}")
  for arg in sys.argv[2:]:
    label, d = arg.split("=", 1)
    m, s, st, mod = ctl_stats(d)
    a = audio_stats(d)
    print(f"  {label:14s} std {' '.join(f'{np.log2(v / v0):+5.2f}' for v, v0 in zip(s, s0))} | step "
          f"{' '.join(f'{np.log2(v / v0):+6.2f}' for v, v0 in zip(st, d0))} | mean shift (real std) "
          f"{' '.join(f'{(v - v0) / sd:+5.2f}' for v, v0, sd in zip(m, m0, s0))}")
    print(f"  {'':14s} mod " + " | ".join(" ".join(f"{v:.2f}" for v in mod[:, j]) for j in range(D)))
    print(f"  {'':14s} audio {a[0]:5.2f} {a[1]:5.1f} {a[2]:6.2f}")


if __name__ == "__main__":
  main()
