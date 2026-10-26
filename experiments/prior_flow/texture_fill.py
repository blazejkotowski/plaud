"""Fill the latents' missing fast motion with noise: the drone's partials need the energy of the latents' motion above
~16 Hz, not its waveform (randphase.sh), and the flow under-generates it. Per latent dimension, white noise high-passed
at --hz (FFT mask) is added to the generated controls so their power above --hz matches the real passages'; then the
controls are decoded through the synth.

  python experiments/prior_flow/texture_fill.py FLOW.pt REAL_DIR GEN_DIR OUT_DIR [--hz 16]
(REAL_DIR / GEN_DIR from render.py or stream_flow.py: gNN_ctl.npy) -> OUT_DIR/gNN.wav, gNN_ctl.npy; prints the gains.
"""
import argparse
import glob
import os

import numpy as np
import soundfile as sf
import torch
from omegaconf import OmegaConf

from ddsp import DDSP
from ddsp.interfaces import build_control_space

RATE = 187.5


def hi_power(x, hz):
  P = np.abs(np.fft.rfft(x - x.mean(0), axis=0)) ** 2 / len(x)
  f = np.fft.rfftfreq(len(x), 1 / RATE)
  return P[f >= hz].sum(0) / len(x)                                             # per-frame variance above hz, [D]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("flow"); ap.add_argument("real"); ap.add_argument("gen"); ap.add_argument("out")
  ap.add_argument("--hz", type=float, default=16.0)
  a = ap.parse_args()
  ck = torch.load(a.flow, weights_only=False, map_location="cpu")
  nf = int(ck["n_features"])
  R = [np.load(p) for p in sorted(glob.glob(f"{a.real}/g*_ctl.npy"))]
  G = [np.load(p) for p in sorted(glob.glob(f"{a.gen}/g*_ctl.npy"))]
  pr = np.mean([hi_power(x, a.hz) for x in R], 0); pg = np.mean([hi_power(x, a.hz) for x in G], 0)
  add = np.maximum(pr - pg, 0.0)                                                 # variance to add above hz
  add[:nf] = 0.0
  print(f"power above {a.hz} Hz per dim: real {np.round(pr, 4)}, generated {np.round(pg, 4)}, adding {np.round(add, 4)}")
  cfg = OmegaConf.load(ck["config"])
  fs, rf = int(cfg.audio.fs), int(cfg.model.resampling_factor)
  model = DDSP.load_from_checkpoint(ck["ckpt"], control_space=build_control_space(cfg.model.control_space),
                                    map_location="cpu", weights_only=False, device="cpu").eval()
  os.makedirs(a.out, exist_ok=True)
  rng = np.random.default_rng(0)
  for i, x in enumerate(G):
    n = rng.standard_normal(x.shape)
    N = np.fft.rfft(n, axis=0); f = np.fft.rfftfreq(len(x), 1 / RATE); N[f < a.hz] = 0
    n = np.fft.irfft(N, n=len(x), axis=0); n = n / n.std(0)
    y = x + n * np.sqrt(add)
    t = torch.from_numpy(y).float()
    with torch.no_grad():
      audio = model._synthesize(model.decoder(t[None, :, :nf], t[None, :, nf:]))[0]
    audio = audio.reshape(-1, audio.shape[-1])
    sf.write(os.path.join(a.out, f"g{i:02d}.wav"), audio.T.numpy(), fs)
    np.save(os.path.join(a.out, f"g{i:02d}_ctl.npy"), y)


if __name__ == "__main__":
  main()
