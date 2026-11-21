"""Flow-matching prior over the decoder's control trajectory (ported from PLANC's planc/prior/flow_prior.py).

Generates a whole window of controls -- what decode() takes: the features (loudness, centroid) and the latents,
standardised, [D, T] at the control rate -- at once, so the trajectory is coherent by construction, instead of
the LatentCompressor + AR-token chain (which PLANC measured to throw away most of the latents' variance).

Rectified flow: straight path x_t = (1-t)x0 + t x1, x0~N(0,I), x1 = data; target v = x1 - x0; a few Euler steps
x0 -> x1 at inference. Conditioning is a continuous per-window style (a small VAE over the window itself, 2-D =
the XY pad); a learnable null style gives classifier-free guidance. `sample` can clamp a known prefix (the
inpainting constraint on the flow path), which is how a stream continues its own past without seams.

ext_style_dim (sinres, 2026-11-21): an external per-window condition -- the DDSP model's style row (corpus identity) --
projected to cond_dim and added to the style code (also to the null style, so CFG stays a guidance on the XY style
only). The projection is zero-initialised: a prior pretrained without it is unchanged at the start of a fine-tune.
0 (default) creates no parameters, so existing checkpoints load strictly.

prefix_cond: the field also sees the known prefix and its mask as inputs ([x_t, known * mask, mask]), trained on
random prefix lengths (prefix_prob of the windows) with the loss on the unknown frames only, so continuing a past is
learned rather than imposed: the clamp alone left seams (loudness steps 4-6x the inside ones at chunk starts).
"""
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmb(nn.Module):
  def __init__(self, dim: int):
    super().__init__()
    self.dim = dim

  def forward(self, t: torch.Tensor) -> torch.Tensor:          # t [B] in [0,1] -> [B, dim]
    half = self.dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None] * freqs[None] * 1000.0
    return torch.cat([a.sin(), a.cos()], dim=-1)


class StyleEncoder(nn.Module):
  """Control window [B, D, T] -> style posterior (mu, logvar) [B, style_dim]: strided convs, mean+std pooling over
  time (a static and a moving window with the same average get different styles), VAE head."""

  def __init__(self, dim: int, style_dim: int, hidden: int = 128, n_down: int = 3):
    super().__init__()
    layers = [nn.Conv1d(dim, hidden, 5, padding=2), nn.SiLU()]
    for _ in range(n_down):
      layers += [nn.Conv1d(hidden, hidden, 5, stride=2, padding=2), nn.SiLU()]
    self.net = nn.Sequential(*layers)
    self.mu = nn.Linear(2 * hidden, style_dim)
    self.logvar = nn.Linear(2 * hidden, style_dim)

  def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    h = self.net(z)
    p = torch.cat([h.mean(-1), h.std(-1)], dim=-1)
    return self.mu(p), self.logvar(p).clamp(-8, 4)


class FiLMResBlock(nn.Module):
  """Dilated non-causal conv residual block, FiLM-modulated by the (time + style) code."""

  def __init__(self, ch: int, cond_dim: int, dilation: int):
    super().__init__()
    self.conv1 = nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation)
    self.conv2 = nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation)
    self.film = nn.Linear(cond_dim, 2 * ch)
    self.norm = nn.GroupNorm(8, ch)

  def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
    h = F.silu(self.norm(self.conv1(x)))
    g, b = self.film(cond).chunk(2, dim=-1)
    h = h * (1 + g[:, :, None]) + b[:, :, None]
    return x + self.conv2(F.silu(h))


class FlowPrior(nn.Module):
  def __init__(self, dim: int = 4, channels: int = 256, n_blocks: int = 16, dilation_cycle: int = 8,
               style_dim: int = 2, cond_dim: int = 256, t_dim: int = 128, prefix_cond: bool = False,
               ext_style_dim: int = 0):
    super().__init__()
    self.ext_style_dim = int(ext_style_dim)
    if self.ext_style_dim > 0:
      self.ext_proj = nn.Linear(self.ext_style_dim, cond_dim)
      nn.init.zeros_(self.ext_proj.weight); nn.init.zeros_(self.ext_proj.bias)
    self.dim = int(dim)
    self.style_dim = int(style_dim)
    self.prefix_cond = bool(prefix_cond)
    self.in_proj = nn.Conv1d(2 * dim + 1 if self.prefix_cond else dim, channels, 1)
    self.t_emb = SinusoidalTimeEmb(t_dim)
    self.t_mlp = nn.Sequential(nn.Linear(t_dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
    self.style_enc = StyleEncoder(dim, style_dim)
    self.style_proj = nn.Linear(style_dim, cond_dim)
    self.null_style = nn.Parameter(torch.zeros(1, cond_dim))
    self.blocks = nn.ModuleList([FiLMResBlock(channels, cond_dim, 2 ** (i % dilation_cycle)) for i in range(n_blocks)])
    self.out_proj = nn.Conv1d(channels, dim, 1)
    nn.init.zeros_(self.out_proj.weight); nn.init.zeros_(self.out_proj.bias)

  def receptive_field(self) -> int:
    return 1 + sum(4 * blk.conv1.dilation[0] for blk in self.blocks)

  def encode_style(self, z: torch.Tensor) -> torch.Tensor:
    return self.style_enc(z)[0]

  def style_cond(self, s: torch.Tensor) -> torch.Tensor:
    return self.style_proj(s)

  def ext_cond(self, ext: Optional[torch.Tensor], b: int, device) -> torch.Tensor:
    """ext [B, ext_style_dim] or [ext_style_dim] -> [B, cond_dim] (zeros when the prior has no external condition)."""
    if self.ext_style_dim == 0:
      return torch.zeros(1, 1, device=device)
    if ext is None:   # no condition = the zero vector through the projection (its bias), as for unlabelled training clips
      ext = torch.zeros(self.ext_style_dim, device=device)
    e = ext if ext.dim() == 2 else ext[None].expand(b, -1)
    return self.ext_proj(e.to(device))

  def forward(self, x: torch.Tensor, t: torch.Tensor, style_c: torch.Tensor,
              known: Optional[torch.Tensor] = None, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """x [B, D, T], t [B], style_c [B, cond_dim] (projected style or null) -> velocity [B, D, T]; with prefix_cond,
    known [B, D, T] (values where mask [B, 1, T] is 1)."""
    cond = self.t_mlp(self.t_emb(t)) + style_c
    if self.prefix_cond:
      if known is None or mask is None:
        known = torch.zeros_like(x)
        mask = torch.zeros_like(x[:, :1])
      x = torch.cat([x, known * mask, mask], 1)
    h = self.in_proj(x)
    for blk in self.blocks:
      h = blk(h, cond)
    return self.out_proj(h)

  def flow_loss(self, x1: torch.Tensor, style_dropout: float = 0.1, kl_weight: float = 1e-2,
                free_bits: float = 0.5, prefix_prob: float = 0.75, ext: Optional[torch.Tensor] = None,
                dim_w: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, float]]:
    """dim_w [B, D] (sinres): per-window weights of the control dimensions in the loss, e.g. 0 on the f0 column of an
    unpitched corpus (it is a constant there, not something to generate). None = all 1."""
    b = x1.shape[0]
    mu, logvar = self.style_enc(x1)
    s = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
    sc = self.style_cond(s)
    drop = torch.rand(b, device=x1.device) < style_dropout
    sc = torch.where(drop[:, None], self.null_style.expand(b, -1), sc) + self.ext_cond(ext, b, x1.device)
    x0 = torch.randn_like(x1)
    t = torch.rand(b, device=x1.device)
    xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
    if self.prefix_cond:
      T = x1.shape[-1]
      P = torch.randint(T // 8, T - T // 8, (b, 1, 1), device=x1.device)
      P = torch.where(torch.rand(b, 1, 1, device=x1.device) < prefix_prob, P, torch.zeros_like(P))
      mask = (torch.arange(T, device=x1.device).view(1, 1, T) < P).to(x1.dtype)        # [B, 1, T]
      xt = mask * x1 + (1 - mask) * xt                                                # the known frames are given
      err = (self.forward(xt, t, sc, x1, mask) - (x1 - x0)) ** 2 * (1 - mask)
      if dim_w is not None:
        err = err * dim_w[:, :, None]
        mse = err.sum() / ((1 - mask).sum(-1)[:, 0] * dim_w.sum(1)).sum().clamp(min=1.0)
      else:
        mse = err.sum() / ((1 - mask).sum() * x1.shape[1]).clamp(min=1.0)
    elif dim_w is not None:
      err = (self.forward(xt, t, sc) - (x1 - x0)) ** 2 * dim_w[:, :, None]
      mse = err.sum() / (dim_w.sum() * x1.shape[-1]).clamp(min=1.0)
    else:
      mse = F.mse_loss(self.forward(xt, t, sc), x1 - x0)
    # free bits: no KL penalty below free_bits nats per style dimension (no posterior collapse)
    kl_d = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).mean(0)
    loss = mse + kl_weight * torch.clamp(kl_d, min=free_bits).sum()
    return loss, dict(mse=float(mse.detach()), kl=float(kl_d.sum().detach()))

  @torch.no_grad()
  def sample(self, style: torch.Tensor, T: int, steps: int = 12, cfg: float = 1.0, temperature: float = 1.0,
             prefix: Optional[torch.Tensor] = None, ext: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Integrate x0 ~ N(0, temperature^2 I) -> x1 for style [B, style_dim]; with prefix [B, D, P] the first P frames
    are clamped to it on the flow path at every step. Returns standardised controls [B, D, T]."""
    b = style.shape[0]
    ec = self.ext_cond(ext, b, style.device)
    sc = self.style_cond(style) + ec
    null = self.null_style.expand(b, -1) + ec
    x0 = torch.randn(b, self.dim, T, device=style.device) * temperature
    x = x0
    P = 0 if prefix is None else prefix.shape[-1]
    known = None
    mask = None
    if P > 0 and self.prefix_cond:
      known = torch.cat([prefix, torch.zeros_like(x0[..., P:])], -1)
      mask = torch.zeros_like(x0[:, :1]); mask[..., :P] = 1.0
    for i in range(steps):
      t = i / steps
      if P > 0:
        x = torch.cat([prefix if self.prefix_cond else (1 - t) * x0[..., :P] + t * prefix, x[..., P:]], -1)
      tt = torch.full((b,), t, device=style.device)
      v = self.forward(x, tt, sc, known, mask)
      if cfg != 1.0:
        vu = self.forward(x, tt, null, known, mask)
        v = vu + cfg * (v - vu)
      x = x + v / steps
    if P > 0:
      x = torch.cat([prefix, x[..., P:]], -1)
    return x
