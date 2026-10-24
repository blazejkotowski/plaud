"""Where does "heavy synthetic block vs airy" live? Oracle splices of the e213 decoder magnitudes (2048 drone, dumped
mags) with the original's, rendered with StftSynth's hybrid phase at 2 dB (the e213 listening setting):

  ref      the original's magnitudes (the clean reference through our phase)
  lo_orig  the original below SPLIT Hz, the decoder above
  hi_orig  the decoder below SPLIT Hz, the original above
  eq       the decoder EQ'd per bin to the original's long-term spectrum (balance only, no fine structure)

  python experiments/tonal/airy_probe.py [SPLIT]
"""

import os
import sys

import numpy as np
import scipy.ndimage as nd
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from ddsp.synths.stft_synth import StftSynth  # noqa: E402

MAGS = os.path.join(ROOT, "experiments/stft/results/drone_sampled_stft_sharp2048/mags")


def main():
  split = float(sys.argv[1]) if len(sys.argv) > 1 else 500.0
  syn = StftSynth(n_fft=2048, phase="hybrid", tonal_db=2.0, median_gain=1.1, device="cpu")
  for p in ["p00", "p02"]:
    m = np.load(os.path.join(MAGS, f"{p}_mag.npy")).reshape(1025, -1)
    x, fs = sf.read(os.path.join(MAGS, f"{p}_orig.wav"), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    o = syn.analyse(torch.from_numpy(x)[None])[0].numpy()
    T = min(o.shape[1], m.shape[1])
    o, m = o[:, :T], m[:, :T]
    lo = (np.arange(1025) * fs / 2048 < split)[:, None]
    ratio = nd.uniform_filter1d((o ** 2).mean(1), 5) / (nd.uniform_filter1d((m ** 2).mean(1), 5) + 1e-20)
    probes = {"ref": o, "lo_orig": np.where(lo, o, m), "hi_orig": np.where(lo, m, o), "eq": m * np.sqrt(ratio)[:, None]}
    for name, mm in probes.items():
      out = os.path.join(HERE, "results", f"airy_{name}")
      os.makedirs(out, exist_ok=True)
      torch.manual_seed(0)
      with torch.no_grad():
        y = syn(torch.from_numpy(mm).float()[None])[0, 0].numpy()
      sf.write(os.path.join(out, f"{p}_orig.wav"), x, fs, subtype="PCM_16")
      sf.write(os.path.join(out, f"{p}_recon.wav"), np.clip(y[:len(x)], -1, 1), fs, subtype="PCM_16")
    print(p, "eq gain range", f"{10 * np.log10(ratio.min()):.1f}..{10 * np.log10(ratio.max()):.1f} dB", flush=True)


if __name__ == "__main__":
  main()
