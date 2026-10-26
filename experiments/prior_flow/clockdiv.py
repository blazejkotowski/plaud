"""Clock divide on generated controls: each control held for DIV frames (sample-and-hold, as PLANC's Clock Div), either
every control ('all') or only the features ('features': loudness, centroid; the latents run on). Decoded through the
synth: OUT_DIR/<mode>_div<DIV>/gNN.wav.

  python experiments/prior_flow/clockdiv.py FLOW.pt GEN_DIR OUT_DIR [--divs 2 4 16] [--n 2]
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

ap = argparse.ArgumentParser()
ap.add_argument("flow"); ap.add_argument("gen"); ap.add_argument("out")
ap.add_argument("--divs", type=int, nargs="+", default=[2, 4, 16]); ap.add_argument("--n", type=int, default=2)
a = ap.parse_args()
ck = torch.load(a.flow, weights_only=False, map_location="cpu")
nf = int(ck["n_features"])
cfg = OmegaConf.load(ck["config"])
fs = int(cfg.audio.fs)
model = DDSP.load_from_checkpoint(ck["ckpt"], control_space=build_control_space(cfg.model.control_space),
                                  map_location="cpu", weights_only=False, device="cpu").eval()
for p in sorted(glob.glob(f"{a.gen}/g*_ctl.npy"))[: a.n]:
  x = np.load(p)
  for mode in ("all", "features"):
    for div in a.divs:
      idx = (np.arange(len(x)) // div) * div
      y = x.copy()
      cols = slice(None) if mode == "all" else slice(0, nf)
      y[:, cols] = x[idx][:, cols]
      t = torch.from_numpy(y).float()
      with torch.no_grad():
        au = model._synthesize(model.decoder(t[None, :, :nf], t[None, :, nf:]))[0]
      d = f"{a.out}/{mode}_div{div}"; os.makedirs(d, exist_ok=True)
      sf.write(f"{d}/{os.path.basename(p)[:3]}.wav", au.reshape(-1, au.shape[-1]).T.numpy(), fs)
      np.save(f"{d}/{os.path.basename(p)}", y)
print("done", a.out)
