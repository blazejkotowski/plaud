"""Listening probe after the detail discriminator failed by ear ("adds a modulated high frequency signal"): is the
factory noise-band drone model airier above 2 kHz than the StftSynth? Splices the 2048 e213 hybrid render (2 dB)
below and the factory model (configs/factory2/04_drone_sampled_nosilence, last.ckpt) above a 2 kHz crossover
(raised-cosine over 1.6-2.5 kHz, complex STFT of each render, 4096 / 512).

  python experiments/tonal/splice_factory.py
"""

import os

import numpy as np
import scipy.signal as ss
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
STFT = os.path.join(ROOT, "experiments/stft/results/drone_sampled_stft_sharp2048/final_t2")
FAC = os.path.join(HERE, "results/factory_drone")


def mono(p):
  x, fs = sf.read(p, dtype="float64")
  return (x if x.ndim == 1 else x.mean(1)), fs


def main():
  out = os.path.join(HERE, "results", "splice_factory_hi")
  os.makedirs(out, exist_ok=True)
  for p in ["p00", "p01", "p02", "p03"]:
    a, fs = mono(os.path.join(STFT, f"{p}_recon.wav"))
    b, _ = mono(os.path.join(FAC, f"{p}_recon.wav"))
    x, _ = mono(os.path.join(FAC, f"{p}_orig.wav"))
    n = min(len(a), len(b), len(x))
    f, _, A = ss.stft(a[:n], fs, nperseg=4096, noverlap=4096 - 512)
    _, _, B = ss.stft(b[:n], fs, nperseg=4096, noverlap=4096 - 512)
    w = np.clip((np.log2(f + 1e-9) - np.log2(1600.0)) / (np.log2(2500.0) - np.log2(1600.0)), 0.0, 1.0)
    w = (0.5 - 0.5 * np.cos(np.pi * w))[:, None]
    _, y = ss.istft((1.0 - w) * A + w * B, fs, nperseg=4096, noverlap=4096 - 512)
    sf.write(os.path.join(out, f"{p}_orig.wav"), x[:n], fs, subtype="PCM_16")
    sf.write(os.path.join(out, f"{p}_recon.wav"), np.clip(y[:n], -1, 1), fs, subtype="PCM_16")
    print(p, "done", flush=True)


if __name__ == "__main__":
  main()
