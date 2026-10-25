"""A discriminator on the fine detail of a magnitude spectrogram, for StftSynth. The drone decoder regresses the detail
above 2 kHz (its sharp, slowly drifting high partials) to a smooth, frozen mean, which the user hears as a "heavy
synthetic block" against the original's airiness; no regression loss, latent count or encoder input moved it. The
discriminator sees only the detail, the log magnitude minus its local level (+-8 bins), in a band of bins, so it
judges texture (peak sharpness, how it moves in time), not level, which the regression losses keep.
"""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


def mag_detail(mag: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
  """mag [B, K, T] -> detail of bins lo:hi [B, 1, hi - lo, T] (natural log units, clamped to [-8, 4])."""
  p = F.avg_pool2d(mag.pow(2).unsqueeze(1), (17, 1), 1, (8, 0), count_include_pad=False)
  d = 0.5 * (torch.log(mag.pow(2).unsqueeze(1) + 1.0e-14) - torch.log(p + 1.0e-14))
  return torch.clamp(d[:, :, lo:hi], -8.0, 4.0)


class MagDetailDiscriminator(nn.Module):
  def __init__(self, channels: int = 32, n_layers: int = 4):
    super().__init__()
    layers = [nn.Sequential(weight_norm(nn.Conv2d(1, channels, 5, 1, 2)), nn.LeakyReLU(0.2))]
    c = channels
    for _ in range(n_layers):
      c2 = min(4 * channels, 2 * c)
      layers.append(nn.Sequential(weight_norm(nn.Conv2d(c, c2, 5, 2, 2)), nn.LeakyReLU(0.2)))
      c = c2
    layers.append(weight_norm(nn.Conv2d(c, 1, 3, 1, 1)))
    self.layers = nn.ModuleList(layers)

  def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
    """x [B, 1, bins, frames] -> the feature maps of every layer, the last one the patch logits."""
    out: List[torch.Tensor] = []
    for layer in self.layers:
      x = layer(x)
      out.append(x)
    return out
