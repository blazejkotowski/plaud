"""Second round: the user hears "model below 500 Hz, original above" (airy_probe.py hi_orig) as the only clear fix and
the EQ'd model as not, so the heaviness is above 500 Hz and not static balance. All probes keep the model below 500 Hz;
2048 drone e213 dumped mags, hybrid phase at 2 dB:

  mid_orig   the original at 500-2000 Hz only (the model above 2 kHz)
  top_orig   the original above 2 kHz only (the model at 500-2000 Hz)
  env_orig   above 500 Hz: the original's per-band level over time (third octaves, per frame) on the model's fine
             structure (the model's magnitudes divided by its own band level)
  fine_orig  above 500 Hz: the model's band level over time on the original's fine structure

  python experiments/tonal/airy_probe2.py
"""

import os
import sys

import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from ddsp.synths.stft_synth import StftSynth  # noqa: E402

MAGS = os.path.join(ROOT, "experiments/stft/results/drone_sampled_stft_sharp2048/mags")


def band_level(m, f):
  """Per-bin copy of each third-octave band's RMS level per frame, [K, T]."""
  edges = 500.0 * 2.0 ** (np.arange(0, 16) / 3.0)
  out = np.ones_like(m)
  for a, b in zip(edges[:-1], edges[1:]):
    k = (f >= a) & (f < b)
    if k.any():
      out[k] = np.sqrt((m[k] ** 2).mean(0, keepdims=True)) + 1e-12
  return out


def main():
  syn = StftSynth(n_fft=2048, phase="hybrid", tonal_db=2.0, median_gain=1.1, device="cpu")
  for p in ["p00", "p01", "p02", "p03"]:
    m = np.load(os.path.join(MAGS, f"{p}_mag.npy")).reshape(1025, -1)
    x, fs = sf.read(os.path.join(MAGS, f"{p}_orig.wav"), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    o = syn.analyse(torch.from_numpy(x)[None])[0].numpy()
    T = min(o.shape[1], m.shape[1])
    o, m = o[:, :T], m[:, :T]
    f = np.arange(1025) * fs / 2048
    lo, mid = (f < 500)[:, None], ((f >= 500) & (f < 2000))[:, None]
    Bo, Bm = band_level(o, f), band_level(m, f)
    probes = {"mid_orig": np.where(mid, o, m), "top_orig": np.where(lo | mid, m, o),
              "env_orig": np.where(lo, m, m / Bm * Bo), "fine_orig": np.where(lo, m, o / Bo * Bm)}
    for name, mm in probes.items():
      out = os.path.join(HERE, "results", f"airy_{name}")
      os.makedirs(out, exist_ok=True)
      torch.manual_seed(0)
      with torch.no_grad():
        y = syn(torch.from_numpy(mm).float()[None])[0, 0].numpy()
      sf.write(os.path.join(out, f"{p}_orig.wav"), x, fs, subtype="PCM_16")
      sf.write(os.path.join(out, f"{p}_recon.wav"), np.clip(y[:len(x)], -1, 1), fs, subtype="PCM_16")
    print(p, "done", flush=True)


if __name__ == "__main__":
  main()
