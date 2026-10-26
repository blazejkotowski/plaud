"""Stream a flow prior as nn~ would: FlowPriorWrapper (ddsp/prior/flow_stream.py), TorchScripted, called with --buffer
samples' worth of control frames at a time on one CPU thread, fixed controls (Style X/Y, temperature, CFG); the
generated controls are then decoded offline through the synth. Reports the cost per call (mean and worst) and writes
OUT_DIR/gNN.wav + gNN_ctl.npy for stats.py.

  python experiments/prior_flow/stream_flow.py FLOW.pt OUT_DIR [--n 4] [--seconds 16] [--buffer 512] [--steps 12]
      [--hop 128] [--context 256] [--temperature 1] [--cfg 1]
"""

import argparse
import os
import time

import numpy as np
import soundfile as sf
import torch
from omegaconf import OmegaConf

from ddsp import DDSP
from ddsp.interfaces import build_control_space
from ddsp.prior.flow_prior import FlowPrior
from ddsp.prior.flow_stream import FlowPriorWrapper
from experiments.prior_flow.train_flow import Windows


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("flow"); ap.add_argument("out")
  ap.add_argument("--n", type=int, default=4); ap.add_argument("--seconds", type=float, default=16)
  ap.add_argument("--buffer", type=int, default=512); ap.add_argument("--steps", type=int, default=12)
  ap.add_argument("--hop", type=int, default=128); ap.add_argument("--context", type=int, default=256)
  ap.add_argument("--temperature", type=float, default=1.0); ap.add_argument("--cfg", type=float, default=1.0)
  ap.add_argument("--xfade", type=int, default=16); ap.add_argument("--rep", type=float, default=0.0)
  ap.add_argument("--style-split", default="val", help="where the passages' styles come from: 'val' (the last 5% of each "
                  "file) or 'train'")
  a = ap.parse_args()
  torch.set_num_threads(1)
  ck = torch.load(a.flow, weights_only=False, map_location="cpu")
  fa = ck["args"]
  flow = FlowPrior(dim=len(ck["mean"]), channels=fa["channels"], n_blocks=fa["n_blocks"], dilation_cycle=fa["dilation_cycle"],
                   style_dim=fa["style_dim"], prefix_cond=bool(fa.get("prefix_cond", 0))).eval()
  flow.load_state_dict(ck["model"])
  c = torch.load(fa["cache"], weights_only=False)
  va = Windows(c["trajs"], c["mean"], c["std"], fa["seq_len"], "val")
  g = torch.Generator().manual_seed(0)
  with torch.no_grad():
    S = torch.cat([flow.encode_style(va.batch(64, g)) for _ in range(4)])
  lo, hi = torch.quantile(S, 0.05, 0), torch.quantile(S, 0.95, 0)
  if a.style_split == "train":
    tr = Windows(c["trajs"], c["mean"], c["std"], fa["seq_len"], "train")
    with torch.no_grad():
      S = torch.cat([flow.encode_style(tr.batch(64, g)) for _ in range(4)])
  w = FlowPriorWrapper(flow, ck["mean"], ck["std"], lo, hi, int(ck["n_features"]), hop=a.hop, context=a.context,
                       steps=a.steps, xfade=a.xfade)
  w = torch.jit.script(w)
  cfg = OmegaConf.load(ck["config"])
  fs, rf = int(cfg.audio.fs), int(cfg.model.resampling_factor)
  model = DDSP.load_from_checkpoint(ck["ckpt"], control_space=build_control_space(cfg.model.control_space),
                                    map_location="cpu", weights_only=False, device="cpu").eval()
  per_call = max(1, a.buffer // rf)
  T = int(a.seconds * fs / rf) // per_call * per_call
  os.makedirs(a.out, exist_ok=True)
  times = []
  torch.manual_seed(0)
  for i in range(a.n):
    xy = (S[torch.randint(0, len(S), (1,))] - lo) / (hi - lo)                       # a real window's style on the [0, 1] pad
    ctl = torch.zeros(1, w.prior_in_channels, per_call)
    L = w.lfo_in_dim
    ctl[0, L:L + 2] = xy.view(2, 1); ctl[0, L + 2] = a.temperature; ctl[0, L + 3] = a.cfg; ctl[0, L + 6] = a.rep
    w.reset_state()
    outs = []
    with torch.no_grad():
      for j in range(T // per_call):
        t0 = time.perf_counter(); y = w(ctl); dt = time.perf_counter() - t0
        if j > 0:
          times.append(dt)
        outs.append(y)
    traj = torch.cat(outs, -1)[0].t()                                            # [T, D]
    nf = int(ck["n_features"])
    with torch.no_grad():
      audio = model._synthesize(model.decoder(traj[None, :, :nf], traj[None, :, nf:]))[0]
    audio = audio.reshape(-1, audio.shape[-1])
    sf.write(os.path.join(a.out, f"g{i:02d}.wav"), audio.T.numpy(), fs)
    np.save(os.path.join(a.out, f"g{i:02d}_ctl.npy"), traj.numpy())
  t = np.array(times); call_s = per_call * rf / fs
  print(f"{a.flow}: buffer {a.buffer} ({per_call} frames/call), hop {a.hop}, {a.steps} steps: mean {t.mean() * 1e3:.2f} ms "
        f"= {t.mean() / call_s * 100:.1f}% of real time, worst {t.max() * 1e3:.1f} ms ({t.max() / call_s * 100:.0f}% of one "
        f"buffer), 99th pct {np.percentile(t, 99) * 1e3:.1f} ms -> {a.out}")


if __name__ == "__main__":
  main()
