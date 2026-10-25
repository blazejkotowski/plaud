"""Playback probe for the steady-line comb (combdepth.py): the e213 dumped magnitudes with hybrid phase at 2 dB below
tonal_hi_hz and TONAL_HI_DB above (StftSynth tonal_hi_db), so the decoder's small static ripples above 2 kHz are no
longer locked into steady sinusoids while strong peaks (real partials) still are. Prints comb / lines per passage.

  python experiments/tonal/tonal_hi_probe.py TONAL_HI_DB [HZ]
"""

import os
import sys

import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from airy_probe2 import MAGS  # noqa: E402
from combdepth import comb  # noqa: E402
from ddsp.synths.stft_synth import StftSynth  # noqa: E402


def main():
  db = float(sys.argv[1])
  hz = float(sys.argv[2]) if len(sys.argv) > 2 else 2000.0
  name = f"tonalhi{db:g}_{hz:g}"
  out = os.path.join(HERE, "results", name)
  os.makedirs(out, exist_ok=True)
  syn = StftSynth(n_fft=2048, phase="hybrid", tonal_db=2.0, tonal_hi_db=db, tonal_hi_hz=hz, median_gain=1.1, device="cpu")
  rows = []
  for p in ["p00", "p01", "p02", "p03"]:
    m = torch.from_numpy(np.load(os.path.join(MAGS, f"{p}_mag.npy")).reshape(1025, -1)).float()[None]
    x, fs = sf.read(os.path.join(MAGS, f"{p}_orig.wav"), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    torch.manual_seed(0)
    with torch.no_grad():
      y = syn(m)[0, 0].numpy()[:len(x)]
    sf.write(os.path.join(out, f"{p}_orig.wav"), x, fs, subtype="PCM_16")
    sf.write(os.path.join(out, f"{p}_recon.wav"), np.clip(y, -1, 1), fs, subtype="PCM_16")
    c, l = comb(y.astype(np.float64), fs)
    rows.append(f"{p} {c:5.2f} /{l:4.1f}")
  print(f"{name:16s}", " | ".join(rows), flush=True)


if __name__ == "__main__":
  main()
