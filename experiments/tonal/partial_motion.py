"""After the resolution ladder ("maybe a bit better, not fully"): what else does averaging over the decoder's inputs
remove? Candidate: the motion of the partials. Per passage, the 20 strongest partials of the time-mean spectrum
(16384-point STFT, hop 512, peaks over 30-3000 Hz), each partial's level over time (its peak bin, dB):

  move   RMS of the level around its 4 s moving average, dB (swelling / pulsing, 0.25-several Hz)
  fast   share of that motion at 1-10 Hz, % (beating of close pairs)

energy-weighted over the partials.

  python experiments/tonal/partial_motion.py LABEL=PATTERN [...]      (PATTERN with {} for the passage)
"""

import os
import sys

import numpy as np
import scipy.ndimage as nd
import scipy.signal as ss
import soundfile as sf


def motion(x, fs, ref):
  f, _, Z = ss.stft(x, fs, nperseg=16384, noverlap=16384 - 512)
  P = np.abs(Z) ** 2
  L = 10 * np.log10(P + 1e-20)
  fps = fs / 512
  mv, fa, w = [], [], []
  for i in ref:
    e = L[i]
    d = e - nd.uniform_filter1d(e, int(4 * fps), mode="nearest")
    S = np.abs(np.fft.rfft(d)) ** 2
    fr = np.fft.rfftfreq(len(d), 1 / fps)
    mv.append(np.sqrt((d ** 2).mean()))
    fa.append(100 * S[(fr >= 1) & (fr < 10)].sum() / max(S[fr >= 0.25].sum(), 1e-20))
    w.append(P[i].mean())
  w = np.array(w) / np.sum(w)
  return float(np.dot(w, mv)), float(np.dot(w, fa))


def partial_bins(x, fs, n=20):
  f, _, Z = ss.stft(x, fs, nperseg=16384, noverlap=16384 - 512)
  L = 10 * np.log10((np.abs(Z) ** 2).mean(1) + 1e-20)
  k = np.where((f > 30) & (f < 3000))[0]
  pk = [i for i in k if L[i] > L[i - 1] and L[i] >= L[i + 1]]
  return sorted(pk, key=lambda i: -L[i])[:n]


def main():
  ref = "experiments/stft/results/drone_sampled_stft_sharp2048/mags/{}_orig.wav"
  print(f"{'':12s}" + "".join(f"{p:>16s}" for p in ["p00", "p02", "p01", "p03"]) + "   (move dB / fast %)")
  bins = {}
  for arg in sys.argv[1:]:
    label, pat = arg.split("=", 1)
    row = []
    for p in ["p00", "p02", "p01", "p03"]:
      if not os.path.exists(pat.format(p)):
        row.append(" " * 16); continue
      if p not in bins:
        x0, fs = sf.read(ref.format(p), dtype="float64")
        bins[p] = partial_bins(x0 if x0.ndim == 1 else x0.mean(1), fs)
      x, fs = sf.read(pat.format(p), dtype="float64")
      m, fa = motion(x if x.ndim == 1 else x.mean(1), fs, bins[p])
      row.append(f"{m:9.2f} /{fa:4.0f}")
    print(f"{label:12s}" + "".join(row))


if __name__ == "__main__":
  main()
