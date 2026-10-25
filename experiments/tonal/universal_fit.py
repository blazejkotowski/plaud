"""Proof before building (user, 2026-10-25: option 2, one universal synth, "but I want a proof that it works on both
drones and percussion"). The candidate: oscillators on a fixed pitch grid (STEP cents, 30 Hz to 6 kHz, fixed random
phases, levels per control frame, linear between frames) + StftSynth (1024 points, hop 256, hybrid playback, median
gain 1.1) for everything else. Model-free, per passage:

  1. fit   the synth's parameters (oscillator levels, STFT magnitudes) by gradient descent to the original, under one
           loss mixing long windows (close partials) and short ones (hits): log-magnitude L1 + spectral convergence at
           32768 / 8192 / 2048 / 512 / 128 points (hop n / 4). Can the synth represent both, and does the loss send the
           drone to the oscillators and keep the hits sharp?
  2. avg   every fitted parameter averaged over the K frames with the nearest decoder inputs (log rms, centroid, that
           set's model's latent means), as the reproduction the user confirmed. Averaging a free fit destroys the
           frame-level coordination the fit relies on (drone p02 deficit 4.9 -> 12.7), and a model would instead learn
           parameters that work after averaging, so:
  3. tied  the fit with the averaging built in: every frame's parameters ARE the power mean of free parameters over its
           K nearest frames, so the optimiser finds the best a model with these inputs could do with this synth and loss.

  python experiments/tonal/universal_fit.py RUN ORIG_DIR PASSAGE [ITERS] [STEP_CENTS] [K] [free|tied]
"""

import math
import os
import sys

import librosa
import numpy as np
import soundfile as sf
import torch
from omegaconf import OmegaConf
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from ddsp import DDSP  # noqa: E402
from ddsp.interfaces import build_control_space  # noqa: E402
from ddsp.synths.stft_synth import StftSynth  # noqa: E402

HOP = 256
RES = [32768, 8192, 2048, 512, 128]


class Bank:
  """Oscillators at fixed frequencies; levels a [K, T] per frame (frame t at sample t * HOP), linear in between."""

  def __init__(self, fs, step_cents, T, seed=0):
    n = int(math.floor(1200 * math.log2(6000.0 / 30.0) / step_cents)) + 1
    self.f = 30.0 * 2.0 ** (torch.arange(n, dtype=torch.float64) * step_cents / 1200.0)
    w = 2 * math.pi * self.f / fs
    g = torch.Generator().manual_seed(seed)
    phi = torch.rand(n, generator=g, dtype=torch.float64) * 2 * math.pi
    t0 = torch.arange(T, dtype=torch.float64) * HOP
    self.rot = torch.polar(torch.ones(n, T, dtype=torch.float64), (w[:, None] * t0[None] + phi[:, None]) % (2 * math.pi)).to(torch.complex64)
    nn_ = torch.arange(HOP, dtype=torch.float64)
    self.E = torch.polar(torch.ones(n, HOP, dtype=torch.float64), w[:, None] * nn_[None]).to(torch.complex64)   # [K, HOP]
    self.r = (torch.arange(HOP, dtype=torch.float32) / HOP)[None]
    self.K = n

  def __call__(self, a):
    """a [K, T] (>= 0) -> audio [(T - 1) * HOP]"""
    c = (a[:, :-1] * self.rot[:, :-1]).T                                         # [T-1, K]
    d = (a[:, 1:] * self.rot[:, :-1]).T
    seg = (c @ self.E).real * (1 - self.r) + (d @ self.E).real * self.r           # [T-1, HOP]
    return seg.reshape(-1)


def mr_loss(y, x):
  loss = 0.0
  for n in RES:
    w = torch.hann_window(n)
    X = torch.stft(x, n, n // 4, window=w, return_complex=True).abs()
    Y = torch.stft(y, n, n // 4, window=w, return_complex=True).abs()
    eps = 1e-4 * X.max()
    loss = loss + (torch.log(Y + eps) - torch.log(X + eps)).abs().mean() + torch.linalg.norm(X - Y) / torch.linalg.norm(X)
  return loss / len(RES)


def decoder_inputs(run, x, fs, T):
  cfg = OmegaConf.load(os.path.join(ROOT, f"configs/research_stft/{run}.yaml"))
  d = os.path.join(ROOT, f"training/research/synth/stft_{run}")
  ck = os.path.join(d, "last-v1.ckpt") if os.path.exists(os.path.join(d, "last-v1.ckpt")) else os.path.join(d, "last.ckpt")
  model = DDSP.load_from_checkpoint(ck, control_space=build_control_space(cfg.model.control_space), map_location="cpu",
                                    weights_only=False, device="cpu").eval()
  rms = librosa.feature.rms(y=x, frame_length=1024, hop_length=HOP)[0]
  cen = librosa.feature.spectral_centroid(y=x, sr=fs, n_fft=1024, hop_length=HOP)[0]
  with torch.no_grad():
    mu = model.encoder(torch.from_numpy(x)[None])[0][0].numpy()
  n = min(T, len(rms), len(cen), mu.shape[0])
  F = np.column_stack([np.log(rms[:n] + 1e-6), cen[:n], mu[:n]])
  F = (F - F.mean(0)) / (F.std(0) + 1e-9)
  if n < T:
    F = np.concatenate([F, np.repeat(F[-1:], T - n, 0)])
  return F


def main():
  run, orig_dir, p = sys.argv[1], sys.argv[2], sys.argv[3]
  iters = int(sys.argv[4]) if len(sys.argv) > 4 else 300
  step = float(sys.argv[5]) if len(sys.argv) > 5 else 10.0
  K = int(sys.argv[6]) if len(sys.argv) > 6 else 32
  mode = sys.argv[7] if len(sys.argv) > 7 else "tied"
  torch.set_num_threads(3)
  torch.manual_seed(0)
  x, fs = sf.read(os.path.join(orig_dir, f"{p}_orig.wav"), dtype="float32")
  x = x if x.ndim == 1 else x.mean(1)
  T = len(x) // HOP
  n = (T - 1) * HOP
  xt = torch.from_numpy(x[:n])
  # TONAL_DB: the STFT part's tonal-peak locking (100 = off: steady tones can only come from the oscillators; onsets keep
  # their coherent phase). With the default 8 dB the fit parked p03's partials in the STFT part (deficit 11.1 vs 3.9).
  tonal_db = float(os.environ.get("TONAL_DB", 8.0))
  syn = StftSynth(n_fft=1024, phase="hybrid", tonal_db=tonal_db, median_gain=1.1, device="cpu")
  bank = Bank(fs, step, T)
  m0 = syn.analyse(torch.from_numpy(x)[None])[0][:, :T]
  th_s = torch.log(m0 + 1e-7).sub(1.0).clone().requires_grad_(True)              # STFT magnitudes, log
  th_o = torch.full((bank.K, T), -9.0, requires_grad=True)                        # oscillator levels, log
  opt = torch.optim.Adam([th_s, th_o], lr=0.05)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=0.005)

  _, nb = cKDTree(decoder_inputs(run, x, fs, T)).query(decoder_inputs(run, x, fs, T), k=K)
  nb = torch.from_numpy(nb)

  def tie(th):
    return 0.5 * torch.log(torch.exp(2 * th)[:, nb].mean(2) + 1e-20)               # log of the power mean over neighbours

  def render(ls, lo):
    if mode == "tied":
      ls, lo = tie(ls), tie(lo)
    ys = syn(torch.exp(ls)[None])[0, 0][:n]
    yo = bank(torch.exp(lo))
    return ys + yo, ys, yo

  for it in range(iters):
    opt.zero_grad()
    y, _, _ = render(th_s, th_o)
    loss = mr_loss(y, xt)
    loss.backward()
    opt.step(); sched.step()
    if it % 50 == 0 or it == iters - 1:
      print(f"{run} {p} it {it} loss {loss.item():.4f}", flush=True)

  out = os.path.join(HERE, "results", f"universal_{run}" + ("" if mode == "tied" else "_free") + ("" if tonal_db == 8.0 else f"_t{tonal_db:g}"))
  os.makedirs(os.path.join(out, "fit"), exist_ok=True); os.makedirs(os.path.join(out, "avg"), exist_ok=True)
  with torch.no_grad():
    y, ys, yo = render(th_s, th_o)
    torch.manual_seed(1)
    ya, _, _ = render(tie(th_s), tie(th_o)) if mode == "free" else render(th_s, th_o)   # tied: a fresh phase draw
    e = lambda v: float((v ** 2).mean())
    for d, v in [("fit", y), ("avg", ya)]:
      sf.write(os.path.join(out, d, f"{p}_orig.wav"), x[:n], fs, subtype="PCM_16")
      sf.write(os.path.join(out, d, f"{p}_recon.wav"), np.clip(v.numpy(), -1, 1), fs, subtype="PCM_16")
    np.savez_compressed(os.path.join(out, f"{p}_params.npz"), stft=th_s.numpy(), osc=th_o.numpy(), f=bank.f.numpy())
    print(f"{run} {p} done: final loss {mr_loss(y, xt).item():.4f}, oscillators carry {100 * e(yo) / (e(yo) + e(ys)):.0f}% "
          f"of the fit's energy, avg loss {mr_loss(ya, xt).item():.4f}", flush=True)


if __name__ == "__main__":
  main()
