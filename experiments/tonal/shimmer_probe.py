"""Playback probe from airy_features.py: the clips the user judged airy have independent slow fluctuation in narrow
regions above 2 kHz (comod ~0.0-0.1: neighbouring 1/6-octave band envelopes uncorrelated at 2-32 Hz); the heavy ones,
the e213 model among them, move as one block (comod 0.2-0.56). Here the e213 dumped magnitudes above LO Hz get a
random log-gain field, smooth across frequency (Gaussian, WIDTH octaves) and band-passed in time to 2-32 Hz, SIGMA dB
RMS, faded in over 1.4-2 kHz; each third-octave band's level per frame is restored afterwards, so only the fine
structure changes. Hybrid phase at 2 dB.

  python experiments/tonal/shimmer_probe.py SIGMA_DB WIDTH_OCT [LO_HZ]
"""

import os
import sys

import numpy as np
import scipy.ndimage as nd
import scipy.signal as ss
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from airy_probe2 import band_level  # noqa: E402
from airy_features import features  # noqa: E402
from ddsp.synths.stft_synth import StftSynth  # noqa: E402

MAGS = os.path.join(ROOT, "experiments/stft/results/drone_sampled_stft_sharp2048/mags")


def field(f, T, width_oct, sigma_db, lo, fps, rng):
  """[K, T] log-gain (natural log): white noise on a log-frequency grid, blurred over width_oct, band-passed 2-32 Hz."""
  g = np.log2(np.maximum(f, 1.0))
  grid = np.arange(np.log2(lo) - 1.0, np.log2(f[-1]) + 0.1, width_oct / 8)
  n = rng.standard_normal((len(grid), T))
  n = nd.gaussian_filter1d(n, 8 / 2.355, axis=0)                                     # FWHM = width_oct
  n = ss.sosfiltfilt(ss.butter(2, [2.0, 32.0], btype="band", fs=fps, output="sos"), n, axis=1)
  n = np.stack([np.interp(g, grid, n[:, t]) for t in range(T)], 1)
  n = n / n.std() * sigma_db / 20 * np.log(10)
  fade = np.clip((g - np.log2(0.7 * lo)) / (np.log2(lo) - np.log2(0.7 * lo)), 0, 1)[:, None]
  return n * fade


def main():
  sigma, width = float(sys.argv[1]), float(sys.argv[2])
  lo = float(sys.argv[3]) if len(sys.argv) > 3 else 2000.0
  name = f"shimmer_s{sigma:g}_w{width:g}"
  out = os.path.join(HERE, "results", name)
  os.makedirs(out, exist_ok=True)
  syn = StftSynth(n_fft=2048, phase="hybrid", tonal_db=2.0, median_gain=1.1, device="cpu")
  rng = np.random.default_rng(0)
  rows = []
  for p in ["p00", "p01", "p02", "p03"]:
    m = np.load(os.path.join(MAGS, f"{p}_mag.npy")).reshape(1025, -1)
    x, fs = sf.read(os.path.join(MAGS, f"{p}_orig.wav"), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    f = np.arange(1025) * fs / 2048
    m2 = m * np.exp(field(f, m.shape[1], width, sigma, lo, fs / 256, rng))
    hi = (f >= 0.7 * lo)[:, None]
    m2 = np.where(hi, m2 / band_level(m2, f) * band_level(m, f), m)
    torch.manual_seed(0)
    with torch.no_grad():
      y = syn(torch.from_numpy(m2).float()[None])[0, 0].numpy()[:len(x)]
    sf.write(os.path.join(out, f"{p}_orig.wav"), x, fs, subtype="PCM_16")
    sf.write(os.path.join(out, f"{p}_recon.wav"), np.clip(y, -1, 1), fs, subtype="PCM_16")
    v = features(y.astype(np.float64), fs)
    rows.append(f"{p} comod {v['comod']:.2f} mod_mid {v['mod_mid']:.1f}")
  print(name, " | ".join(rows), flush=True)


if __name__ == "__main__":
  main()
