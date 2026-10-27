"""Train the flow prior (ddsp/prior/flow_prior.py) on a control cache (build_cache.py).

Windows of --seq-len frames are drawn at random offsets inside one file's trajectory, standardised with the cache's
mean/std; the last 5% of every file is held out for validation. Stops at --minutes or --steps, saving OUT/last.pt
(and best.pt on validation) every --val-every steps.

  python experiments/prior_flow/train_flow.py CACHE.pt OUT_DIR [--minutes 20] [--seq-len 512] [--channels 256] ...
"""

import argparse
import math
import os
import time

import torch

from ddsp.prior.flow_prior import FlowPrior


class Windows:
  def __init__(self, trajs, mean, std, seq_len, split, val_frac=0.05):
    self.seq_len = seq_len
    self.x = []
    for tr in trajs:
      n_val = max(seq_len, int(len(tr) * val_frac))
      part = tr if split == "all" else (tr[:-n_val] if split == "train" else tr[-n_val:])
      if len(part) >= seq_len:
        self.x.append(((part - mean) / std).t().contiguous())                  # [D, T]
    w = torch.tensor([float(x.shape[1] - seq_len + 1) for x in self.x])
    self.p = w / w.sum()

  def batch(self, b, gen=None):
    idx = torch.multinomial(self.p, b, replacement=True, generator=gen)
    out = []
    for i in idx.tolist():
      x = self.x[i]
      o = int(torch.randint(0, x.shape[1] - self.seq_len + 1, (1,), generator=gen))
      out.append(x[:, o:o + self.seq_len])
    return torch.stack(out)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("cache"); ap.add_argument("out")
  ap.add_argument("--minutes", type=float, default=20); ap.add_argument("--steps", type=int, default=10 ** 9)
  ap.add_argument("--seq-len", type=int, default=512); ap.add_argument("--batch", type=int, default=32)
  ap.add_argument("--channels", type=int, default=256); ap.add_argument("--n-blocks", type=int, default=16)
  ap.add_argument("--dilation-cycle", type=int, default=8); ap.add_argument("--style-dim", type=int, default=2)
  ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--style-dropout", type=float, default=0.1)
  ap.add_argument("--kl-weight", type=float, default=1e-2); ap.add_argument("--free-bits", type=float, default=0.5)
  ap.add_argument("--val-every", type=int, default=1000)
  ap.add_argument("--prefix-cond", type=int, default=0, help="1: train to continue a known prefix (FlowPrior.prefix_cond)")
  a = ap.parse_args()
  dev = "cuda"
  c = torch.load(a.cache, weights_only=False)
  tr = Windows(c["trajs"], c["mean"], c["std"], a.seq_len, "train")
  va = Windows(c["trajs"], c["mean"], c["std"], a.seq_len, "val")
  model = FlowPrior(dim=len(c["mean"]), channels=a.channels, n_blocks=a.n_blocks, dilation_cycle=a.dilation_cycle,
                    style_dim=a.style_dim, prefix_cond=bool(a.prefix_cond)).to(dev)
  print(f"[flow] {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params, receptive field "
        f"{model.receptive_field()} frames, {sum(x.shape[1] for x in tr.x)} train frames", flush=True)
  opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.99), weight_decay=1e-4)
  total = a.steps if a.steps < 10 ** 9 else None
  os.makedirs(a.out, exist_ok=True)
  vgen = torch.Generator().manual_seed(0)
  vbatches = [va.batch(a.batch, vgen) for _ in range(10)]

  @torch.no_grad()
  def validate():
    model.eval(); torch.manual_seed(0)
    l = sum(model.flow_loss(x.to(dev), style_dropout=0.0, kl_weight=a.kl_weight, free_bits=a.free_bits)[1]["mse"]
            for x in vbatches) / len(vbatches)
    model.train(); return l

  t0, step, best = time.time(), 0, 1e9
  while step < a.steps and time.time() - t0 < a.minutes * 60:
    frac = (time.time() - t0) / (a.minutes * 60) if total is None else step / total
    for g in opt.param_groups:
      g["lr"] = a.lr * min(1.0, step / 500) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))
    loss, comps = model.flow_loss(tr.batch(a.batch).to(dev), style_dropout=a.style_dropout, kl_weight=a.kl_weight,
                                  free_bits=a.free_bits)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); step += 1
    if step % 200 == 0:
      print(f"[flow] step {step} {time.time() - t0:5.0f}s loss {float(loss):.4f} mse {comps['mse']:.4f} "
            f"kl {comps['kl']:.3f}", flush=True)
    if step % a.val_every == 0:
      vl = validate()
      ck = dict(model=model.state_dict(), args=vars(a), mean=c["mean"], std=c["std"], n_features=c["n_features"],
                config=c["config"], ckpt=c["ckpt"], step=step, preemph=c.get("preemph", 0.0))
      torch.save(ck, os.path.join(a.out, "last.pt"))
      if vl < best:
        best = vl; torch.save(ck, os.path.join(a.out, "best.pt"))
      print(f"[flow] step {step} val_mse {vl:.4f} (best {best:.4f})", flush=True)
  vl = validate()
  ck = dict(model=model.state_dict(), args=vars(a), mean=c["mean"], std=c["std"], n_features=c["n_features"],
            config=c["config"], ckpt=c["ckpt"], step=step, preemph=c.get("preemph", 0.0))
  torch.save(ck, os.path.join(a.out, "last.pt"))
  print(f"[flow] done step {step} val_mse {vl:.4f} -> {a.out}", flush=True)


if __name__ == "__main__":
  main()
