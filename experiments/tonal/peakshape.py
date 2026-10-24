"""Partial shape, decoder vs original (2048 drone, dumped mags): for local maxima within 30 dB of the frame max, the
-6 dB width in bins, and the contrast to the deepest bin within +-8 bins (peak minus valley, dB); plus how many of the
original's peaks the decoder has within +-1 bin.

  python experiments/tonal/peakshape.py [MAGS_DIR]
"""

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import soundfile as sf  # noqa: E402
from ddsp.synths.stft_synth import StftSynth  # noqa: E402

MAGS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "experiments/stft/results/drone_sampled_stft_sharp2048/mags")


def peaks(L):
  K, T = L.shape
  pk = np.zeros_like(L, dtype=bool)
  pk[1:-1] = (L[1:-1] > L[:-2]) & (L[1:-1] >= L[2:]) & (L[1:-1] > L.max(0, keepdims=True) - 30.0)
  return pk


def shape(L, pk):
  w, c = [], []
  for k, t in zip(*np.nonzero(pk)):
    v = L[k, t]
    lo = k
    while lo > 0 and L[lo - 1, t] > v - 6.0: lo -= 1
    hi = k
    while hi < L.shape[0] - 1 and L[hi + 1, t] > v - 6.0: hi += 1
    w.append(hi - lo + 1)
    c.append(v - L[max(0, k - 8):k + 9, t].min())
  return np.median(w), np.median(c)


def main():
  syn = StftSynth(n_fft=2048, device="cpu")
  for p in ["p00", "p01", "p02", "p03"]:
    m = np.load(os.path.join(MAGS, f"{p}_mag.npy")).reshape(1025, -1)
    x, _ = sf.read(os.path.join(MAGS, f"{p}_orig.wav"), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    o = syn.analyse(torch.from_numpy(x)[None])[0].numpy()
    T = min(o.shape[1], m.shape[1])
    Lo, Ld = 20 * np.log10(o[:, :T] + 1e-9), 20 * np.log10(m[:, :T] + 1e-9)
    po, pd = peaks(Lo), peaks(Ld)
    near = np.zeros_like(pd); near[1:-1] = pd[:-2] | pd[1:-1] | pd[2:]
    (wo, co), (wd, cd) = shape(Lo, po), shape(Ld, pd)
    print(f"{p} width orig {wo:.0f} dec {wd:.0f} bins | contrast orig {co:.1f} dec {cd:.1f} dB | "
          f"peaks/frame orig {po.sum() / T:.0f} dec {pd.sum() / T:.0f}, orig peaks kept {100 * (po & near).sum() / po.sum():.0f}%")


if __name__ == "__main__":
  main()
