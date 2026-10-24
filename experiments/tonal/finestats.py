"""Fine structure above 2 kHz, decoder vs original (2048 drone, dumped mags). The user hears the original's band levels
with the model's detail as heavy and the reverse as airy (airy_probe2.py), so this compares the detail: magnitudes
divided by their third-octave band level per frame, in dB, over the loud frames:

  spread  std of the normalised log magnitude across bins and frames (Rayleigh noise: 5.6 dB)
  frame   correlation of the normalised log magnitude between consecutive frames (0: renews every hop; 1: frozen)
  bin     correlation between neighbouring bins
  peaks   bins more than 6 dB above their band level, %

  python experiments/tonal/finestats.py [MAGS_DIR ...]
"""

import os
import sys

import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from airy_probe2 import band_level  # noqa: E402
from ddsp.synths.stft_synth import StftSynth  # noqa: E402

DEF = os.path.join(ROOT, "experiments/stft/results/drone_sampled_stft_sharp2048/mags")


def corr(a, b):
  a, b = a - a.mean(), b - b.mean()
  return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def stats(m, f, lo=2000.0, hi=16000.0):
  B = band_level(m, f)
  k = (f >= lo) & (f < hi)
  d = 20 * np.log10(m[k] / B[k] + 1e-9)
  return d.std(), corr(d[:, 1:], d[:, :-1]), corr(d[1:], d[:-1]), 100 * (d > 6).mean()


def main():
  syn = StftSynth(n_fft=2048, device="cpu")
  for mags in sys.argv[1:] or [DEF]:
    for p in ["p00", "p01", "p02", "p03"]:
      m = np.load(os.path.join(mags, f"{p}_mag.npy")).reshape(1025, -1)
      x, fs = sf.read(os.path.join(DEF, f"{p}_orig.wav"), dtype="float32")
      o = syn.analyse(torch.from_numpy(x if x.ndim == 1 else x.mean(1))[None])[0].numpy()
      T = min(o.shape[1], m.shape[1])
      f = np.arange(1025) * fs / 2048
      so, sd = stats(o[:, :T], f), stats(m[:, :T], f)
      print(f"{p} spread {so[0]:.1f}/{sd[0]:.1f} dB | frame corr {so[1]:.2f}/{sd[1]:.2f} | bin corr {so[2]:.2f}/{sd[2]:.2f} | "
            f"peaks {so[3]:.1f}/{sd[3]:.1f}%   (orig/model)")


if __name__ == "__main__":
  main()
