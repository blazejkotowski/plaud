"""Decisive probe after every random texture failed by ear (STFT noise, detail discriminator, shimmer): the user hears
airy_probe2.py fine_orig (the model's band levels on the ORIGINAL's fine detail above 500 Hz) as airy. Is that the
detail's statistics, or that it is the detail of this moment of the sound? fine_shift takes the original's detail from
SHIFT seconds later in the same passage (circular), so every statistic is the original's but it no longer lines up
with the rest of the sound. Same render as fine_orig (e213 dumped mags, hybrid at 2 dB).

  python experiments/tonal/fine_shift_probe.py [SHIFT_S]
"""

import os
import sys

import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from airy_probe2 import MAGS, band_level  # noqa: E402
from ddsp.synths.stft_synth import StftSynth  # noqa: E402


def main():
  shift_s = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
  out = os.path.join(HERE, "results", f"fine_shift{shift_s:g}")
  os.makedirs(out, exist_ok=True)
  syn = StftSynth(n_fft=2048, phase="hybrid", tonal_db=2.0, median_gain=1.1, device="cpu")
  for p in ["p00", "p01", "p02", "p03"]:
    m = np.load(os.path.join(MAGS, f"{p}_mag.npy")).reshape(1025, -1)
    x, fs = sf.read(os.path.join(MAGS, f"{p}_orig.wav"), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    o = syn.analyse(torch.from_numpy(x)[None])[0].numpy()
    T = min(o.shape[1], m.shape[1])
    o, m = o[:, :T], m[:, :T]
    f = np.arange(1025) * fs / 2048
    detail = o / band_level(o, f)
    detail = np.roll(detail, -int(round(shift_s * fs / 256)), axis=1)
    mm = np.where((f < 500)[:, None], m, detail * band_level(m, f))
    torch.manual_seed(0)
    with torch.no_grad():
      y = syn(torch.from_numpy(mm).float()[None])[0, 0].numpy()
    sf.write(os.path.join(out, f"{p}_orig.wav"), x, fs, subtype="PCM_16")
    sf.write(os.path.join(out, f"{p}_recon.wav"), np.clip(y[:len(x)], -1, 1), fs, subtype="PCM_16")
    print(p, "done", flush=True)


if __name__ == "__main__":
  main()
