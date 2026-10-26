"""Generate control trajectories with a flow prior (train_flow.py) and play them through its synth model.

Each passage is --seconds long, generated as the stream would: a first window of --window frames, then hops of
--window - --context new frames, each with the last --context frames clamped as a prefix (FlowPrior.sample).
The style of passage i is the (deterministic) style of a random real validation window (the last 5% of a file), so the passages span the
style space as the XY pad would. --real decodes real training windows of the full length instead (the synth's own reconstruction, the
reference a prior can at best match).

  python experiments/prior_flow/render.py FLOW.pt OUT_DIR [--n 4] [--seconds 16] [--steps 12] [--cfg 1] [--real]
writes OUT_DIR/gNN.wav (and gNN_ctl.npy, the generated controls, de-standardised).
"""

import argparse
import os

import numpy as np
import soundfile as sf
import torch
from omegaconf import OmegaConf

from ddsp import DDSP
from ddsp.interfaces import build_control_space
from ddsp.prior.flow_prior import FlowPrior
from experiments.prior_flow.train_flow import Windows


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("flow"); ap.add_argument("out")
  ap.add_argument("--n", type=int, default=4); ap.add_argument("--seconds", type=float, default=16)
  ap.add_argument("--steps", type=int, default=12); ap.add_argument("--cfg", type=float, default=1.0)
  ap.add_argument("--temperature", type=float, default=1.0)
  ap.add_argument("--window", type=int, default=0, help="frames per generation window (default: training seq_len)")
  ap.add_argument("--context", type=int, default=0, help="clamped prefix frames (default: window / 2)")
  ap.add_argument("--xfade", type=int, default=0, help="frames each chunk regenerates of the previous one (unclamped), "
                  "crossfaded linearly: the seam fix")
  ap.add_argument("--real", action="store_true"); ap.add_argument("--seed", type=int, default=0)
  a = ap.parse_args()
  dev = "cuda" if torch.cuda.is_available() else "cpu"
  ck = torch.load(a.flow, weights_only=False, map_location="cpu")
  fa = ck["args"]
  mean, std = ck["mean"].to(dev), ck["std"].to(dev)
  flow = FlowPrior(dim=len(mean), channels=fa["channels"], n_blocks=fa["n_blocks"], dilation_cycle=fa["dilation_cycle"],
                   style_dim=fa["style_dim"], prefix_cond=bool(fa.get("prefix_cond", 0))).to(dev).eval()
  flow.load_state_dict(ck["model"])
  cfg = OmegaConf.load(ck["config"])
  fs, rf = int(cfg.audio.fs), int(cfg.model.resampling_factor)
  model = DDSP.load_from_checkpoint(ck["ckpt"], control_space=build_control_space(cfg.model.control_space),
                                    map_location=dev, weights_only=False, device=dev).to(dev).eval()
  W = a.window or fa["seq_len"]; C = a.context or W // 2
  T = int(a.seconds * fs / rf)
  c = torch.load(fa["cache"], weights_only=False)
  va = Windows(c["trajs"], c["mean"], c["std"], T, "train") if a.real else Windows(c["trajs"], c["mean"], c["std"], W, "val")
  g = torch.Generator().manual_seed(a.seed); torch.manual_seed(a.seed)
  os.makedirs(a.out, exist_ok=True)
  nf = int(ck["n_features"])
  for i in range(a.n):
    ref = va.batch(1, g).to(dev)                                                 # [1, D, W or T]
    if a.real:
      x = ref
    else:
      s = flow.encode_style(ref)
      x = flow.sample(s, W, steps=a.steps, cfg=a.cfg, temperature=a.temperature)
      L = a.xfade
      r = torch.linspace(0, 1, L + 2, device=dev)[1:-1] if L > 0 else None
      while x.shape[-1] < T:
        y = flow.sample(s, W, steps=a.steps, cfg=a.cfg, temperature=a.temperature, prefix=x[..., -C:x.shape[-1] - L])
        if L > 0:
          x = torch.cat([x[..., :-L], (1 - r) * x[..., -L:] + r * y[..., C - L:C], y[..., C:]], -1)
        else:
          x = torch.cat([x, y[..., C:]], -1)
      x = x[..., :T]
    ctl = (x[0].t() * std + mean)                                                # [T, D]
    pa = float(ck.get("preemph", 0.0))
    if pa > 0:                                                                   # undo the latents' pre-emphasis
      lat = ctl[:, nf:].clone()
      for t in range(1, len(lat)):
        lat[t] = lat[t] + pa * lat[t - 1]
      ctl = torch.cat([ctl[:, :nf], lat], 1)
    with torch.no_grad():
      p = model.decoder(ctl[None, :, :nf], ctl[None, :, nf:])
      y = model._synthesize(p)[0]
    y = y.reshape(-1, y.shape[-1])                                               # [channels, samples]
    sf.write(os.path.join(a.out, f"g{i:02d}.wav"), y.T.cpu().numpy(), fs)
    np.save(os.path.join(a.out, f"g{i:02d}_ctl.npy"), ctl.cpu().numpy())
  print(f"{a.flow}: {a.n} x {a.seconds:.0f} s -> {a.out}")


if __name__ == "__main__":
  main()
