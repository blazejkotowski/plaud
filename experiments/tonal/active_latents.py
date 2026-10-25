"""How many latent dims carry information: per dim, the mean KL of the encoder's posterior to N(0,1) over the passages
(nats per frame; ~0 = collapsed to the prior, the decoder can't use it) and the std of its mean over time.

  python experiments/tonal/active_latents.py CONFIG CKPT MAGS_DIR     (MAGS_DIR holds pNN_orig.wav)
"""

import glob
import os
import sys

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from ddsp import DDSP
from ddsp.interfaces import build_control_space


def main():
  cfg = OmegaConf.load(sys.argv[1])
  model = DDSP.load_from_checkpoint(sys.argv[2], control_space=build_control_space(cfg.model.control_space),
                                    map_location="cpu", weights_only=False, device="cpu").eval()
  kls, mus = [], []
  for w in sorted(glob.glob(os.path.join(sys.argv[3], "p*_orig.wav"))):
    x, _ = sf.read(w, dtype="float32", always_2d=True)
    with torch.no_grad():
      mu, scale = model.encoder(torch.from_numpy(x.mean(1))[None])
    var = (F.softplus(scale) + 1e-4) ** 2
    kls.append((0.5 * (mu * mu + var - torch.log(var) - 1))[0].numpy())
    mus.append(mu[0].numpy())
  kl, mu = np.concatenate(kls).mean(0), np.concatenate(mus).std(0)
  o = np.argsort(-kl)
  print(f"{len(kl)} dims: {int((kl > 0.1).sum())} with KL > 0.1 nats, {int((kl > 0.01).sum())} > 0.01 | "
        f"total KL {kl.sum():.2f} nats/frame | top: " + " ".join(f"{kl[i]:.2f}/{mu[i]:.2f}" for i in o[:8]) + "  (KL/std of mean)")


if __name__ == "__main__":
  main()
