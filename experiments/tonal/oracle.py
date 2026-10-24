"""Oracle for the drone's lost tonality: the original's own STFT magnitudes, resynthesised by StftSynth with its
phase modes at several FFT sizes (hop 256), scored with tonal.py and aligned.py. No training: if the original's
magnitudes already come out as noise, the phase rebuild (or the resolution) is at fault, not the decoder.

  python experiments/tonal/oracle.py [TAKE ...]      (TAKE = n_fft:mode[:attr=v,...], mode random|locked|hybrid)
"""

import os
import sys

import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "experiments/metrics"))
import aligned  # noqa: E402
import tonal  # noqa: E402
from ddsp.synths.stft_synth import StftSynth  # noqa: E402

SET = os.environ.get("SET", "drone_sampled")                                  # SET=percussion ... for the other sets
SRC = os.path.join(ROOT, f"experiments/stft/results/{SET}_stft_sharp/last_hm1.1")
OUT = os.path.join(HERE, "results", "oracle" if SET == "drone_sampled" else f"oracle_{SET}")
PASSAGES = ["p00", "p01", "p02", "p03"]
DEFAULT = ["1024:hybrid", "1024:locked", "1024:random", "2048:hybrid", "2048:locked", "4096:hybrid", "4096:locked"]


def take(spec):
  parts = spec.split(":")
  n_fft, mode = int(parts[0]), parts[1]
  synth = StftSynth(n_fft=n_fft, phase=mode, median_gain=1.1 if mode != "locked" else 1.0, device="cpu")
  for kv in (parts[2].split(",") if len(parts) > 2 else []):
    k, v = kv.split("=")
    setattr(synth, k, type(getattr(synth, k))(float(v)))
  d = os.path.join(OUT, spec.replace(":", "_").replace(",", "_").replace("=", ""))
  os.makedirs(d, exist_ok=True)
  rows = []
  for p in PASSAGES:
    x, fs = sf.read(os.path.join(SRC, f"{p}_orig.wav"), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    torch.manual_seed(0)
    with torch.no_grad():
      mag = synth.analyse(torch.from_numpy(x)[None])
      y = synth(mag)[0, 0].numpy()
    o, r = os.path.join(d, f"{p}_orig.wav"), os.path.join(d, f"{p}_recon.wav")
    sf.write(o, x, fs, subtype="PCM_16")
    sf.write(r, np.clip(y, -1, 1), fs, subtype="PCM_16")
    s = tonal.scores(o, r)
    a = aligned.scores(o, r)
    rows.append([s["tonal20_all"], a["env20"], a["ltas"], a["attack"]])
  rows = np.array(rows)
  print(f"{spec:28s} tonal20 " + " ".join(f"{v:5.2f}" for v in rows[:, 0]) +
        f" | env20 {rows[:, 1].mean():5.2f} ltas {rows[:, 2].mean():5.2f} attack {rows[:, 3].mean():5.2f}", flush=True)


if __name__ == "__main__":
  for spec in (sys.argv[1:] or DEFAULT):
    take(spec)
