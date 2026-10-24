"""Playback-side texture: the decoder's dumped magnitudes (eval_passages --dump-mag) times a random log-normal
fluctuation, low-passed in time per bin (one-pole, coefficient A), sigma dB RMS; rendered with StftSynth's hybrid
phase at a tonal threshold. Prints the magnitudes' frame-to-frame jitter (magdiag) against the original's, writes
pNN_orig/pNN_recon for listening and texture.py / tonal.py.

  python experiments/tonal/reinject.py SIGMA_DB A TONAL_DB [TONAL_ONLY]   (TONAL_ONLY=1: fluctuate the non-peak bins only)
"""

import os
import sys

import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import magdiag  # noqa: E402
from ddsp.synths.stft_synth import StftSynth  # noqa: E402

MAGS = os.path.join(ROOT, "experiments/stft/results/drone_sampled_stft_sharp2048/mags")


def fluctuation(K, T, sigma_db, a, gen):
  n = torch.randn(K, T, generator=gen)
  out = torch.empty_like(n)
  acc = torch.zeros(K)
  for t in range(T):
    acc = a * acc + n[:, t]
    out[:, t] = acc
  out = out / out.std()
  return torch.exp(out * sigma_db / 20.0 * np.log(10.0))


def main():
  sigma, a, tdb = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
  off_peak = len(sys.argv) > 4 and sys.argv[4] == "1"
  name = f"reinject_s{sigma:g}_a{a:g}_t{tdb:g}" + ("_offpeak" if off_peak else "")
  out = os.path.join(HERE, "results", name)
  os.makedirs(out, exist_ok=True)
  syn = StftSynth(n_fft=2048, phase="hybrid", tonal_db=tdb, median_gain=1.1, device="cpu")
  gen = torch.Generator().manual_seed(0)
  rows = []
  for p in ["p00", "p01", "p02", "p03"]:
    m = torch.from_numpy(np.load(os.path.join(MAGS, f"{p}_mag.npy")).reshape(1025, -1)).float()
    g = fluctuation(*m.shape, sigma, a, gen)
    if off_peak:
      s = torch.log(m + 1e-9)
      peak = torch.zeros_like(m, dtype=torch.bool)
      peak[1:-1] = (s[1:-1] >= s[:-2]) & (s[1:-1] > s[2:])
      peak = torch.nn.functional.max_pool1d(peak.float().T[:, None], 3, 1, 1)[:, 0].T > 0.5
      g = torch.where(peak, torch.ones_like(g), g)
    m2 = m * g
    torch.manual_seed(0)
    with torch.no_grad():
      y = syn(m2[None])[0, 0].numpy()
    x, fs = sf.read(os.path.join(MAGS, f"{p}_orig.wav"), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    sf.write(os.path.join(out, f"{p}_orig.wav"), x, fs, subtype="PCM_16")
    sf.write(os.path.join(out, f"{p}_recon.wav"), np.clip(y[:len(x)], -1, 1), fs, subtype="PCM_16")
    o = syn.analyse(torch.from_numpy(x)[None])[0].numpy()
    T = min(o.shape[1], m2.shape[1])
    rows.append((p, magdiag.stats(o[:, :T])[1], magdiag.stats(m[:, :T].numpy())[1], magdiag.stats(m2[:, :T].numpy())[1]))
  print(name, " | ".join(f"{p} jitter orig {jo:.2f} dec {jd:.2f} -> {jn:.2f} dB" for p, jo, jd, jn in rows), flush=True)


if __name__ == "__main__":
  main()
