"""Frequency-smearing probes (2048 drone): is the phasiness the decoder's wide partials and filled valleys (peakshape.py:
contrast 23 -> 12 dB on the phasy passages)? Renders with StftSynth's hybrid phase at TONAL_DB:

  blur     the original's magnitudes, power smoothed across frequency (Gaussian, SIGMA bins): should turn phasy
  sharpen  the decoder's magnitudes, valleys pushed down: L' = E + BETA (L - E), E = the max over +-8 bins (dB)

  python experiments/tonal/sharpen_probe.py SIGMA BETA TONAL_DB
"""

import os
import sys

import numpy as np
import scipy.ndimage as nd
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import peakshape  # noqa: E402
from ddsp.synths.stft_synth import StftSynth  # noqa: E402

MAGS = os.path.join(ROOT, "experiments/stft/results/drone_sampled_stft_sharp2048/mags")


def main():
  sigma, beta, tdb = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
  syn = StftSynth(n_fft=2048, phase="hybrid", tonal_db=tdb, median_gain=1.1, device="cpu")
  for p in ["p00", "p01", "p02", "p03"]:
    m = np.load(os.path.join(MAGS, f"{p}_mag.npy")).reshape(1025, -1)
    x, fs = sf.read(os.path.join(MAGS, f"{p}_orig.wav"), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    o = syn.analyse(torch.from_numpy(x)[None])[0].numpy()
    blur = np.sqrt(nd.gaussian_filter1d(o ** 2, sigma, axis=0))
    L = 20 * np.log10(m + 1e-9)
    E = nd.maximum_filter1d(L, 17, axis=0)
    sharp = 10 ** ((E + beta * (L - E)) / 20)
    sharp *= np.sqrt((m ** 2).sum(0, keepdims=True) / ((sharp ** 2).sum(0, keepdims=True) + 1e-20))   # keep frame energy
    for name, mm in [(f"blur{sigma:g}", blur), (f"sharp{beta:g}", sharp)]:
      out = os.path.join(HERE, "results", f"{name}_t{tdb:g}")
      os.makedirs(out, exist_ok=True)
      torch.manual_seed(0)
      with torch.no_grad():
        y = syn(torch.from_numpy(mm).float()[None])[0, 0].numpy()
      sf.write(os.path.join(out, f"{p}_orig.wav"), x, fs, subtype="PCM_16")
      sf.write(os.path.join(out, f"{p}_recon.wav"), np.clip(y[:len(x)], -1, 1), fs, subtype="PCM_16")
      Lm = 20 * np.log10(mm + 1e-9)
      w, c = peakshape.shape(Lm, peakshape.peaks(Lm))
      print(f"{p} {name}: width {w:.0f} contrast {c:.1f} dB", flush=True)


if __name__ == "__main__":
  main()
