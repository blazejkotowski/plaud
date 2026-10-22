import math

import numpy as np
import torch
import torch.nn.functional as F

from .base_extractor import BaseExtractor


class OnsetExtractor(BaseExtractor):
  """
  Onset envelope at control rate: how sharply the level has just risen, held with a short decay.

  The level is the RMS of a short window (`frame` samples, centred) every `hop` samples, in dB. The onset strength
  is its rise over the mean of the previous `memory` frames, minus `threshold_db` (noise makes the level of short
  windows flicker by a few dB), scaled so that a `full_scale_db` rise is 1. The envelope holds each onset and decays
  with `decay_ms`; it is clipped to [0, 1] with a fixed scale (not normalised per clip), so a weak hit stays weak.
  The `rms` loudness feature (2048-sample window, 512 hop) spreads an attack over ~43 ms; this one resolves 2.7 ms
  at 48 kHz with the default hop, so it can gate a transient synth on time.

  Arguments:
    - frame, hop: int, the level analysis (hop should equal the model's resampling factor)
    - memory: int, frames the rise is measured against
    - threshold_db, full_scale_db, decay_ms: float, see above
  """
  def __init__(self, frame: int = 256, hop: int = 128, memory: int = 4, threshold_db: float = 3.0,
               full_scale_db: float = 24.0, decay_ms: float = 30.0, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.frame, self.hop, self.memory = frame, hop, memory
    self.threshold_db, self.full_scale_db, self.decay_ms = threshold_db, full_scale_db, decay_ms

  def _calculate(self, audio: torch.Tensor, fs: int = 48000, *args) -> torch.Tensor:
    x = audio
    squeeze_back = x.ndim == 1
    if squeeze_back:
      x = x.unsqueeze(0)
    x = x.detach().float().cpu()
    T = x.shape[-1]
    n = math.ceil(T / self.hop)
    pad = F.pad(x, (self.frame // 2, self.frame // 2 + n * self.hop - T))
    energy = F.avg_pool1d(pad.pow(2).unsqueeze(1), self.frame, self.hop).squeeze(1)[:, :n]   # centred on k * hop
    db = 10 * torch.log10(energy + 1e-10)                                      # [B, n]
    past = F.avg_pool1d(F.pad(db, (self.memory, 0), value=-100.0).unsqueeze(1), self.memory, 1).squeeze(1)[:, :n]
    o = (torch.clamp(db - past - self.threshold_db, min=0.0) / self.full_scale_db).numpy()
    a = math.exp(-self.hop / fs / (self.decay_ms / 1000))
    env = np.empty_like(o)
    for b in range(o.shape[0]):                                                # hold and decay
      g, ob, eb = 0.0, o[b], env[b]
      for t in range(n):
        g = max(float(ob[t]), g * a)
        eb[t] = g
    env = torch.from_numpy(env).clamp(0.0, 1.0)
    # one value per control frame -> audio rate (step: the dataset reads it back at frame positions)
    feat = env.repeat_interleave(self.hop, dim=-1)[:, :T].unsqueeze(-1)       # [B, T, 1]
    return feat.squeeze(0) if squeeze_back else feat
