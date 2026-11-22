"""Train the flow prior (ddsp/prior/flow_prior.py) on a control cache (build_cache.py).

Windows of --seq-len frames are drawn at random offsets inside one file's trajectory, standardised with the cache's
mean/std; the last 5% of every file is held out for validation. Stops at --minutes or --steps, saving OUT/last.pt
(and best.pt on validation) every --val-every steps.

  python experiments/prior_flow/train_flow.py CACHE.pt OUT_DIR [--minutes 20] [--seq-len 512] [--channels 256] ...

sinres options (2026-11-21, fine-tuning a universal prior on CPU; all off by default): --device cpu|cuda, --threads N,
--clock cpu (budget = process CPU time / threads), --init PT (start from a trained prior; its args set the architecture),
--stats PT (standardise with that checkpoint's/cache's mean/std instead of this cache's: one fixed standardisation for a
universal prior), --ext-style 1 (condition on the cache's per-trajectory 'ext' vectors, e.g. the DDSP style row),
--train-only all|ext|ext_film|ext_film_out (which parameters adapt).
"""

import argparse
import math
import os
import time

import torch

from ddsp.prior.flow_prior import FlowPrior


class Windows:
  def __init__(self, trajs, mean, std, seq_len, split, val_frac=0.05, ext=None, by_file=False, dim_w=None):
    self.seq_len = seq_len
    self.x, self.e, self.w = [], [], []
    for j, tr in enumerate(trajs):
      if by_file:   # --val-split files: every 20th file is validation (short files, e.g. 4-s notes, cannot spare 512 frames)
        part = tr if split == "all" or (split == "train") == (j % 20 != 19) else tr[:0]
      else:
        n_val = max(seq_len, int(len(tr) * val_frac))
        part = tr if split == "all" else (tr[:-n_val] if split == "train" else tr[-n_val:])
      if len(part) >= seq_len:
        self.x.append(((part - mean) / std).t().contiguous())                  # [D, T]
        self.e.append(None if ext is None else ext[j]); self.w.append(None if dim_w is None else dim_w[j])
    w = torch.tensor([float(x.shape[1] - seq_len + 1) for x in self.x])
    self.p = w / w.sum()

  def batch(self, b, gen=None):
    idx = torch.multinomial(self.p, b, replacement=True, generator=gen)
    out, ext, w = [], [], []
    for i in idx.tolist():
      x = self.x[i]
      o = int(torch.randint(0, x.shape[1] - self.seq_len + 1, (1,), generator=gen))
      out.append(x[:, o:o + self.seq_len]); ext.append(self.e[i]); w.append(self.w[i])
    X = torch.stack(out)
    E = torch.stack(ext) if self.e and self.e[0] is not None else None
    Wd = torch.stack(w) if self.w and self.w[0] is not None else None
    return (X, E, Wd) if (E is not None or Wd is not None) else X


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
  ap.add_argument("--device", default="cuda"); ap.add_argument("--threads", type=int, default=0)
  ap.add_argument("--clock", default="wall"); ap.add_argument("--init", default="")
  ap.add_argument("--stats", default=""); ap.add_argument("--ext-style", type=int, default=0)
  ap.add_argument("--train-only", default="all"); ap.add_argument("--val-split", default="tail", help="tail | files")
  ap.add_argument("--mask-unpitched-f0", type=int, default=0, help="1: no loss on the f0 column of unpitched trajectories (cache 'pitched')")
  ap.add_argument("--save-at", default="", help="comma list of minutes: extra checkpoints OUT/<m>min.pt")
  ap.add_argument("--val-cache", default="", help="validation windows from this cache (all of it), 40 fixed batches of 32")
  ap.add_argument("--warmup", type=int, default=500)
  a = ap.parse_args()
  dev = a.device
  if a.threads > 0:
    torch.set_num_threads(a.threads)
  c = torch.load(a.cache, weights_only=False)
  init = torch.load(a.init, weights_only=False, map_location="cpu") if a.init else None
  if init is not None:   # the architecture comes from the pretrained prior
    for k in ("channels", "n_blocks", "dilation_cycle", "style_dim", "prefix_cond"):
      setattr(a, k.replace("-", "_"), init["args"][k])
  st = torch.load(a.stats, weights_only=False, map_location="cpu") if a.stats else (init if init is not None and a.init else c)
  mean, std = st["mean"], st["std"]
  ext = c.get("ext") if a.ext_style else None
  E = int(ext[0].numel()) if ext is not None else int(init["args"].get("ext_style_dim", 0)) if init is not None else 0
  a.ext_style_dim = E
  f0i = [i for i, nm in enumerate(c.get("names") or []) if "f0" in nm or "pitch" in nm]
  def make_dw(cache):   # per-trajectory loss weights: 0 on the f0 column of unpitched trajectories (--mask-unpitched-f0)
    if not (a.mask_unpitched_f0 and "pitched" in cache):
      return None
    out = []
    for pt in cache["pitched"]:
      w_ = torch.ones(len(mean))
      if not pt:
        w_[f0i] = 0.0
      out.append(w_)
    return out
  dim_w = make_dw(c)
  bf = a.val_split == "files"
  # with --val-cache the validation data is separate, so the whole training cache trains (4-s notes cannot spare frames)
  tr = Windows(c["trajs"], mean, std, a.seq_len, "all" if a.val_cache else "train", ext=ext, by_file=bf, dim_w=dim_w)
  if a.val_cache:   # a separate held-out cache, standardised with the same statistics
    vc = torch.load(a.val_cache, weights_only=False)
    va = Windows(vc["trajs"], mean, std, a.seq_len, "all", ext=vc.get("ext") if a.ext_style else None, dim_w=make_dw(vc))
  else:
    va = Windows(c["trajs"], mean, std, a.seq_len, "val", ext=ext, by_file=bf, dim_w=dim_w)
  model = FlowPrior(dim=len(mean), channels=a.channels, n_blocks=a.n_blocks, dilation_cycle=a.dilation_cycle,
                    style_dim=a.style_dim, prefix_cond=bool(a.prefix_cond), ext_style_dim=E).to(dev)
  if init is not None:
    missing, unexpected = model.load_state_dict(init["model"], strict=False)
    assert not unexpected and all(k.startswith("ext_proj") for k in missing), (missing, unexpected)
  if a.train_only != "all":   # cheap tiers: the external-condition projection, + FiLM linears, + output layer
    keep = ["ext_proj"] + (["film"] if "film" in a.train_only else []) + (["out_proj"] if a.train_only.endswith("out") else [])
    for n_, p_ in model.named_parameters():
      p_.requires_grad_(any(k in n_ for k in keep))
  print(f"[flow] {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params, receptive field "
        f"{model.receptive_field()} frames, {sum(x.shape[1] for x in tr.x)} train frames", flush=True)
  opt = torch.optim.AdamW([p_ for p_ in model.parameters() if p_.requires_grad], lr=a.lr, betas=(0.9, 0.99), weight_decay=1e-4)
  print(f"[flow] training {sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)} parameters ({a.train_only}) on {dev}", flush=True)
  mv = lambda t_: None if t_ is None else t_.to(dev)
  split = lambda b_: (b_[0].to(dev), mv(b_[1]), mv(b_[2])) if isinstance(b_, tuple) else (b_.to(dev), None, None)
  total = a.steps if a.steps < 10 ** 9 else None
  os.makedirs(a.out, exist_ok=True)
  vgen = torch.Generator().manual_seed(0)
  vbatches = [va.batch(32, vgen) for _ in range(40)] if a.val_cache else [va.batch(a.batch, vgen) for _ in range(10)]

  @torch.no_grad()
  def validate():
    model.eval(); torch.manual_seed(0)
    l = sum(model.flow_loss(*split(x)[:1], style_dropout=0.0, kl_weight=a.kl_weight, free_bits=a.free_bits, ext=split(x)[1],
                            dim_w=split(x)[2])[1]["mse"] for x in vbatches) / len(vbatches)
    model.train(); return l

  t0, c0, step, best = time.time(), time.process_time(), 0, 1e9
  nthr = torch.get_num_threads()
  el = (lambda: (time.process_time() - c0) / nthr) if a.clock == "cpu" else (lambda: time.time() - t0)
  saves = sorted(float(v) for v in a.save_at.split(",") if v)
  def ckpt():
    return dict(model=model.state_dict(), args=vars(a), mean=mean, std=std, n_features=c["n_features"],
                config=c["config"], ckpt=c["ckpt"], step=step, preemph=c.get("preemph", 0.0))
  print(f"[flow] initial val_mse {validate():.4f}", flush=True)
  while step < a.steps and el() < a.minutes * 60:
    if saves and el() >= saves[0] * 60:
      vl_ = validate(); torch.save(ckpt(), os.path.join(a.out, f"{saves[0]:g}min.pt"))
      print(f"[flow] save {saves[0]:g}min step {step} val_mse {vl_:.4f} (wall {time.time() - t0:.0f}s, cpu/thr {(time.process_time() - c0) / nthr:.0f}s)", flush=True)
      saves.pop(0)
    frac = el() / (a.minutes * 60) if total is None else step / total
    for g in opt.param_groups:
      g["lr"] = a.lr * min(1.0, step / max(1, a.warmup)) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))
    xb, eb, wb = split(tr.batch(a.batch))
    loss, comps = model.flow_loss(xb, style_dropout=a.style_dropout, kl_weight=a.kl_weight, free_bits=a.free_bits, ext=eb, dim_w=wb)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_([p_ for p_ in model.parameters() if p_.requires_grad], 1.0)
    opt.step(); step += 1
    if step % 200 == 0:
      print(f"[flow] step {step} {time.time() - t0:5.0f}s loss {float(loss):.4f} mse {comps['mse']:.4f} "
            f"kl {comps['kl']:.3f}", flush=True)
    if step % a.val_every == 0:
      vl = validate()
      ck = ckpt()
      torch.save(ck, os.path.join(a.out, "last.pt"))
      if vl < best:
        best = vl; torch.save(ck, os.path.join(a.out, "best.pt"))
      print(f"[flow] step {step} val_mse {vl:.4f} (best {best:.4f})", flush=True)
  vl = validate()
  for m_ in saves:   # budget reached before a requested save: save the final state under that name too
    torch.save(ckpt(), os.path.join(a.out, f"{m_:g}min.pt"))
  torch.save(ckpt(), os.path.join(a.out, "last.pt"))
  print(f"[flow] done step {step} val_mse {vl:.4f} -> {a.out}", flush=True)


if __name__ == "__main__":
  main()
