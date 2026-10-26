"""Ringing / metallic tones the original doesn't have (the universal synth's risk on percussion): frame by frame (8192
points, hop 2048), every spectral peak of the render (6 dB above its +-7-bin mean, within 40 dB of the frame's loudest,
60 Hz-6 kHz) is compared with the original's loudest bin within +-10 cents; its excess in dB (capped at 20) is
averaged weighted by the peak's energy. The mirror of partial_deficit.py: a tone the render adds, or holds longer
than the original (a ringing decay), counts; a peak the original also has doesn't.

  excess   dB (0 = no added tones)
  late     the same, only in frames more than 12 dB under the passage's loudest (decays and tails)

  python experiments/tonal/tonal_excess.py ORIG_PATTERN LABEL=PATTERN [...]    (patterns with {} for the passage)
"""

import sys

import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d, uniform_filter1d

N, HOP, CENTS = 8192, 2048, 10.0


def mono(p):
  x, fs = sf.read(p, dtype="float64")
  return (x if x.ndim == 1 else x.mean(1)), fs


def frames(x):
  w = np.hanning(N)
  idx = np.arange(0, len(x) - N, HOP)
  return np.abs(np.fft.rfft(np.stack([x[i:i + N] * w for i in idx]), axis=1)) ** 2   # [T, bins]


def excess(o, y, fs):
  Po, Py = frames(o), frames(y)
  T = min(len(Po), len(Py)); Po, Py = Po[:T], Py[:T]
  f = np.arange(Po.shape[1]) * fs / N
  Lo, Ly = 10 * np.log10(Po + 1e-20), 10 * np.log10(Py + 1e-20)
  local = uniform_filter1d(Py, 15, axis=1)
  peak = (Py >= np.roll(Py, 1, 1)) & (Py > np.roll(Py, -1, 1)) & (Py > 4 * local) \
         & (Ly > Ly.max(1, keepdims=True) - 40) & (f >= 60) & (f <= 6000)
  # the original's loudest level within +-10 cents of each bin (at least +-1 bin)
  Lo_near = np.full_like(Lo, -200.0)
  r = np.maximum(1, np.ceil(f * (2 ** (CENTS / 1200) - 1) * N / fs)).astype(int)
  for rv in np.unique(r):
    sel = r == rv
    Lo_near[:, sel] = maximum_filter1d(Lo, 2 * rv + 1, axis=1)[:, sel]
  ex = np.clip(Ly - Lo_near, 0.0, 20.0)
  wgt = Py * peak
  frame_db = 10 * np.log10(Po.sum(1) + 1e-20)
  late = (frame_db < frame_db.max() - 12)[:, None]
  e_all = (ex * wgt).sum() / max(wgt.sum(), 1e-30)
  e_late = (ex * wgt * late).sum() / max((wgt * late).sum(), 1e-30) if late.any() else float("nan")
  return e_all, e_late


def main():
  orig = sys.argv[1]
  print("excess dB (all frames / quiet frames), per passage p00-p03")
  for a in sys.argv[2:]:
    label, pat = a.split("=", 1)
    row = []
    for p in ["p00", "p01", "p02", "p03"]:
      o, fs = mono(orig.format(p)); y, _ = mono(pat.format(p))
      n = min(len(o), len(y))
      e, l = excess(o[:n], y[:n], fs)
      row.append(f"{e:4.1f} / {l:4.1f}")
    print(f"  {label:18s} " + " | ".join(row))


if __name__ == "__main__":
  main()
