"""Streaming wrapper for the flow prior (flow_prior.py): nn~'s "prior" method, the PriorDiscreteWrapper's inlet layout.

The flow generates chunks of `hop` new control frames, each a window of `context + hop` frames whose first
`context - xfade` frames are clamped to the trajectory so far (FlowPrior.sample's prefix); the window also regenerates
the last `xfade` frames, held back unplayed, and the two are crossfaded: the clamp alone left seams in the features
(steps 3-4x the inside ones at chunk starts; with a 16-frame crossfade ~1). The ODE is PIPELINED: while
one finished chunk plays out, the next is integrated a few Euler steps per call (as many as keep it ahead of the
playhead), so no single call costs a whole ODE; latency is one chunk. The first chunk is integrated at reset (once).

Inlets (x: [1, C, n], one value per control frame): LFO 1..lfo_in_dim (inert: the flow has no LFO conditioning; kept
for a stable layout), Style X, Style Y (in [0, 1] as the discrete prior's pad, mapped onto the 5-95% range of training windows' styles), Temperature
(the scale of the starting noise; 0 -> 1), Style CFG (1 = off), Smoothing (one-pole low-pass on every output control, features and latents,
0 = off .. 0.95), Reseed Trigger (rising edge > 0.5: the next chunk starts without the past, a fresh phrase), Repetition (0..1, the last inlet;
anti-stasis: each chunk pushed away from the mean of its context, as PLANC's; 0 = off). Every
control is read at the start of a chunk. Output: [1, D, n] de-standardised controls, what decode() takes.
"""
from typing import List

import torch

from ddsp.prior.flow_prior import FlowPrior


class FlowPriorWrapper(torch.nn.Module):
  def __init__(self, flow: FlowPrior, mean: torch.Tensor, std: torch.Tensor, style_lo: torch.Tensor,
               style_hi: torch.Tensor, n_features: int, hop: int = 128, context: int = 256, steps: int = 12,
               lfo_inputs: int = 4, xfade: int = 16):
    super().__init__()
    self.flow = flow
    self.D = int(flow.dim)
    self.hop = int(hop)
    self.context = int(context)
    self.steps = int(steps)
    self.next_steps = int(steps)                                                 # ode_steps, taken at the next chunk
    self.clock_div = 1
    self.xfade = int(xfade)
    self.register_buffer("ramp", torch.linspace(0.0, 1.0, self.xfade + 2)[1:-1].view(1, 1, -1))
    self.n_features = int(n_features)
    self.lfo_in_dim = int(lfo_inputs)
    self.prior_in_channels = self.lfo_in_dim + 2 + 1 + 1 + 1 + 1 + 1
    self.register_buffer("mean", mean.reshape(1, -1, 1).float())
    self.register_buffer("std", std.reshape(1, -1, 1).float())
    self.register_buffer("style_lo", style_lo.reshape(1, -1).float())
    self.register_buffer("style_hi", style_hi.reshape(1, -1).float())
    W = self.context + self.hop
    # the trajectory so far (standardised, last `context` frames, of which the last `xfade` are held back: the next
    # chunk regenerates them and the two are crossfaded) and whether it exists yet
    self.register_buffer("past", torch.zeros(1, self.D, self.context))
    self.register_buffer("has_past", torch.zeros(1))
    # the chunk being integrated: its noise, its state, its step index, its conditioning
    self.register_buffer("x0", torch.zeros(1, self.D, W))
    self.register_buffer("x", torch.zeros(1, self.D, W))
    self.register_buffer("k", torch.zeros(1))
    self.register_buffer("work_prefix", torch.zeros(1))
    self.register_buffer("sc", torch.zeros(1, flow.null_style.shape[1]))
    self.register_buffer("cfg", torch.ones(1))
    self.register_buffer("rep", torch.zeros(1))
    # frames ready to play (standardised) and the smoothing state
    self.register_buffer("ready", torch.zeros(1, self.D, 0))
    self.register_buffer("smooth", torch.zeros(1, self.D, 1))
    self.register_buffer("primed", torch.zeros(1))
    self.register_buffer("reseed_prev", torch.zeros(1))
    self.register_buffer("reseed_pending", torch.zeros(1))
    # clock divide: the held output frame and the clock's phase (frames since the last hold), across calls
    self.register_buffer("held", torch.zeros(1, self.D, 1))
    self.register_buffer("clock_phase", torch.zeros(1))

  def _style(self, xy: torch.Tensor) -> torch.Tensor:
    u = torch.clamp(xy, 0.0, 1.0)                                               # [B, 2], the discrete prior's [0, 1] pad
    s = self.style_lo + u * (self.style_hi - self.style_lo)
    return self.flow.style_cond(s)

  @torch.jit.export
  def set_options(self, steps: int, clock_div: int):
    """ode_steps (from the next chunk; 1..64) and clock divide (frames every control is held for, 1 = off; the user
    chose all controls over the features alone, 2026-10-26)."""
    self.next_steps = max(1, min(int(steps), 64))
    self.clock_div = max(1, int(clock_div))

  def _start_chunk(self, ctl: torch.Tensor):
    """New chunk from the controls ctl [B, C] (read once per chunk; CFG and reseed from the first item)."""
    self.steps = self.next_steps
    c = self.lfo_in_dim
    self.sc = self._style(ctl[:, c:c + 2])
    temp = ctl[:, c + 2].view(-1, 1, 1)
    temp = torch.where(temp > 0.0, temp, torch.ones_like(temp))
    self.cfg = ctl[0, c + 3:c + 4].clone()
    if float(self.cfg[0]) <= 0.0:
      self.cfg = torch.ones(1, device=ctl.device)
    self.rep = torch.clamp(ctl[0, c + 6:c + 7], 0.0, 1.0).clone()
    self.x0 = torch.randn_like(self.x0) * temp
    self.x = self.x0.clone()
    self.k = torch.zeros(1, device=ctl.device)
    self.work_prefix = self.has_past.clone()
    if float(self.reseed_pending[0]) > 0.5:
      self.work_prefix = torch.zeros(1, device=ctl.device)
      self.reseed_pending = torch.zeros(1, device=ctl.device)

  def _step(self):
    S = self.steps
    i = int(self.k[0])
    t = float(i) / float(S)
    P = self.context - self.xfade                                               # clamped frames
    x = self.x
    known = torch.zeros_like(x)
    mask = torch.zeros_like(x[:, :1])
    if float(self.work_prefix[0]) > 0.5:
      if self.flow.prefix_cond:
        x = torch.cat([self.past[..., :P], x[..., P:]], -1)
        known = torch.cat([self.past[..., :P], torch.zeros_like(x[..., P:])], -1)
        mask = torch.cat([torch.ones_like(x[:, :1, :P]), torch.zeros_like(x[:, :1, P:])], -1)
      else:
        x = torch.cat([(1.0 - t) * self.x0[..., :P] + t * self.past[..., :P], x[..., P:]], -1)
    tt = torch.full((x.shape[0],), t, device=x.device)
    v = self.flow(x, tt, self.sc, known, mask)
    g = float(self.cfg[0])
    if g != 1.0:
      vu = self.flow(x, tt, self.flow.null_style.expand(x.shape[0], -1), known, mask)
      v = vu + g * (v - vu)
    self.x = x + v / float(S)
    self.k = self.k + 1.0

  def _finish_chunk(self):
    C = self.context
    L = self.xfade
    x = self.x
    r = float(self.rep[0])
    if r > 1.0e-6:
      # Repetition, as PLANC's anti-stasis: a long context makes every chunk continue the last and the sound settles; push
      # the chunk (everything after the clamped past) away from the mean of what the context has been doing. 0 = off.
      cbar = self.past[..., :C - L].mean(dim=2, keepdim=True) if float(self.has_past[0]) > 0.5 else x.mean(dim=2, keepdim=True)
      blk = x[..., C - L:]
      x = torch.cat([x[..., :C - L], blk + 0.35 * r * (blk - cbar)], dim=2)
    if float(self.has_past[0]) > 0.5:
      # the held-back frames crossfaded into their regeneration (on a reseed too: a fresh phrase, joined), then the
      # chunk's new frames but its last L, held back in turn
      held = self.past[..., C - L:]
      joined = held + (x[..., C - L:C] - held) * self.ramp
      traj = torch.cat([self.past[..., :C - L], joined, x[..., C:]], -1)
      self.ready = torch.cat([self.ready, joined, x[..., C:x.shape[-1] - L]], -1)
    else:
      traj = x
      self.ready = torch.cat([self.ready, x[..., C:x.shape[-1] - L]], -1)
    self.past = traj[..., -C:]
    self.has_past = torch.ones(1, device=x.device)

  @torch.jit.export
  def reset_state(self):
    self._reset(1)

  def _reset(self, B: int):
    dev = self.past.device
    W = self.context + self.hop
    self.primed = torch.zeros(1, device=dev)
    self.has_past = torch.zeros(1, device=dev)
    self.past = torch.zeros(B, self.D, self.context, device=dev)
    self.x0 = torch.zeros(B, self.D, W, device=dev)
    self.x = torch.zeros(B, self.D, W, device=dev)
    self.ready = torch.zeros(B, self.D, 0, device=dev)
    self.smooth = torch.zeros(B, self.D, 1, device=dev)
    self.held = torch.zeros(B, self.D, 1, device=dev)
    self.clock_phase = torch.zeros(1, device=dev)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    n = int(x.shape[-1])
    B = int(x.shape[0])
    if n == 0:
      return torch.zeros(B, self.D, 0, device=x.device)
    if self.past.shape[0] != B:
      self._reset(B)
    ctl = x[:, :, 0]                                                             # [1, C], read at chunk starts
    c = self.lfo_in_dim
    trig = float(x[0, c + 5].max())
    if trig > 0.5 and float(self.reseed_prev[0]) <= 0.5:
      self.reseed_pending = torch.ones(1, device=x.device)
    self.reseed_prev = x[0, c + 5, -1:].clone()
    if float(self.primed[0]) < 0.5:
      # prime: one chunk integrated now (a one-off cost), the next one started
      self._start_chunk(ctl)
      while int(self.k[0]) < self.steps:
        self._step()
      self._finish_chunk()
      self._start_chunk(ctl)
      self.primed = torch.ones(1, device=x.device)
    # integrate as many steps as keep the next chunk ready before `ready` runs out
    while self.ready.shape[-1] < n:
      while int(self.k[0]) < self.steps:
        self._step()
      self._finish_chunk()
      self._start_chunk(ctl)
    left_after = self.ready.shape[-1] - n                                         # frames still buffered after this call
    target = self.steps - (left_after * self.steps) // self.hop                   # steps due by now
    while int(self.k[0]) < min(target, self.steps):
      self._step()
    if int(self.k[0]) >= self.steps:
      self._finish_chunk()
      self._start_chunk(ctl)
    out = self.ready[..., :n]
    self.ready = self.ready[..., n:]
    y = out * self.std + self.mean                                               # [B, D, n]
    if self.clock_div > 1:
      # sample-and-hold every clock_div frames, the clock running on across calls
      ph = int(self.clock_phase[0])
      cols = []
      for i in range(n):
        if (ph + i) % self.clock_div == 0:
          self.held = y[:, :, i:i + 1].clone()
        cols.append(self.held)
      y = torch.cat(cols, -1)
      self.clock_phase = torch.full((1,), float((ph + n) % self.clock_div), device=y.device)
    a = float(torch.clamp(x[0, c + 4].mean(), 0.0, 0.95))
    if a > 0.0:
      # one-pole low-pass on EVERY control (loudness, centroid and the latents); a latent held still freezes the timbre
      sm = torch.empty_like(y)
      cur = self.smooth[:, :, 0]
      for i in range(n):
        cur = a * cur + (1.0 - a) * y[:, :, i]
        sm[:, :, i] = cur
      self.smooth[:, :, 0] = cur
      y = sm
    else:
      self.smooth = y[..., -1:].clone()
    return y


def build_wrapper(path: str, steps: int = 24, hop: int = 128, context: int = 256, xfade: int = 16,
                  n_styles: int = 256) -> FlowPriorWrapper:
  """A FlowPriorWrapper from a train_flow.py checkpoint (on the CPU); the pad's style range is the 5-95% range of the
  styles of n_styles training windows of the checkpoint's control cache."""
  from experiments.prior_flow.train_flow import Windows
  ck = torch.load(path, weights_only=False, map_location="cpu")
  fa = ck["args"]
  flow = FlowPrior(dim=len(ck["mean"]), channels=fa["channels"], n_blocks=fa["n_blocks"], dilation_cycle=fa["dilation_cycle"],
                   style_dim=fa["style_dim"], prefix_cond=bool(fa.get("prefix_cond", 0))).eval()
  flow.load_state_dict(ck["model"])
  c = torch.load(fa["cache"], weights_only=False)
  # training windows: the held-out ones are each file's last 5% (fades, endings), which skewed the pad quiet (harbour
  # loudness -0.62 vs -0.12 real std over 16 passages)
  va = Windows(c["trajs"], c["mean"], c["std"], fa["seq_len"], "train")
  if not va.x:   # short files (4-s notes) leave the tail split no training window: use every window
    va = Windows(c["trajs"], c["mean"], c["std"], fa["seq_len"], "all")
  g = torch.Generator().manual_seed(0)
  with torch.no_grad():
    S = torch.cat([flow.encode_style(va.batch(64, g)) for _ in range(max(1, n_styles // 64))])
  lo, hi = torch.quantile(S, 0.05, 0), torch.quantile(S, 0.95, 0)
  return FlowPriorWrapper(flow, ck["mean"], ck["std"], lo, hi, int(ck["n_features"]), hop=hop, context=context,
                          steps=steps, xfade=xfade)
