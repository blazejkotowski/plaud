"""Metric from the diagnosis (2026-10-25): the drone fails where its partials are denser than the synth can represent
(p00 / p02: 2-30 Hz apart), and a sine bank with averaged levels at the exact partial frequencies sounds right. So the
metric asks, for each of the original's partials, whether the render has a clean line at that frequency. Time-mean
power spectrum, 65536-point Hann (0.73 Hz bins), hop 8192, over the whole passage:

  line   energy within +-1 bin of the partial over the energy within +-7 bins (+-5 Hz), dB
  loss   per partial, the original's line minus the render's (dB; 0 = as clean, positive = smeared or buried)

Partials: peaks of the original's spectrum over 30-6000 Hz, within 40 dB of the loudest, 6 dB over the +-7-bin mean.
Score = mean loss weighted by each partial's A-weighted energy in the original (what is heard, not just energy).

  python experiments/tonal/linefidelity.py LABEL=PATTERN [...]      (PATTERN with {} for the passage)
"""

import os
import sys

import numpy as np
import scipy.signal as ss
import soundfile as sf

ORIG = "experiments/stft/results/drone_sampled_stft_sharp2048/mags/{}_orig.wav"
N = 65536
PS = ["p00", "p02", "p01", "p03"]


def spectrum(path):
  x, fs = sf.read(path, dtype="float64")
  x = x if x.ndim == 1 else x.mean(1)
  f, _, Z = ss.stft(x, fs, nperseg=N, noverlap=N - 8192)
  return f, (np.abs(Z) ** 2).mean(1)


def a_weight(f):
  f2 = f ** 2
  ra = 12194 ** 2 * f2 ** 2 / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2))
  return (ra / 0.7943) ** 2                                                          # power, 0 dB at 1 kHz


LINE, LOCAL = int(os.environ.get("LF_LINE", 1)), int(os.environ.get("LF_LOCAL", 7))   # half-widths in 0.73 Hz bins


def lines(P, idx):
  return np.array([10 * np.log10(P[i - LINE:i + LINE + 1].sum() / P[i - LOCAL:i + LOCAL + 1].sum()) for i in idx])


def partials(f, P):
  k = np.where((f > 30) & (f < 6000))[0]
  pk = [i for i in k if P[i] > P[i - 1] and P[i] >= P[i + 1] and P[i] > 4 * P[i - 7:i + 8].mean()]
  pk = [i for i in pk if P[i] > P[pk].max() * 1e-4]
  return np.array(pk)


def main():
  ref = {p: spectrum(ORIG.format(p)) for p in PS}
  idx = {p: partials(*ref[p]) for p in PS}
  print(f"{'line loss, dB':14s}" + "".join(f"{p:>8s}" for p in PS) + f"   (partials: " + " ".join(f"{p} {len(idx[p])}" for p in PS) + ")")
  for arg in sys.argv[1:]:
    label, pat = arg.split("=", 1)
    row = []
    for p in PS:
      if not os.path.exists(pat.format(p)):
        row.append(" " * 8); continue
      f, Po = ref[p]
      _, Pr = spectrum(pat.format(p))
      i = idx[p]
      w = Po[i] * a_weight(f[i]); w = w / w.sum()
      row.append(f"{np.dot(w, lines(Po, i) - lines(Pr, i)):8.2f}")
    print(f"{label:14s}" + "".join(row))


if __name__ == "__main__":
  main()
