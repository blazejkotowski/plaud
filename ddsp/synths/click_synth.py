import math

import torch
import torch.nn.functional as F

from .synths import BaseSynth, register_synth


@register_synth
class ClickSynth(BaseSynth):
  """
  Transient clicks as in transient modelling synthesis (Verma & Meng 1998) and DDSP-SFX (Liu et al. 2023): in each
  click frame of `frame` samples one impulse at a learned position, coloured by a learned spectral envelope. The
  impulse is a cosine over the DCT coefficients, turned into time by an inverse DCT; the cosine's frequency sets
  the position, so timing is sub-frame. Unlike a noise band, a click is coherent across frequencies and the same
  every time. A sum of partials in the DCT domain; frames are independent, so it streams without state.

  Arguments:
    - frame: int, click frame length in samples, a multiple of resampling_factor
    - n_env: int, spectral envelope bands, spaced logarithmically over the DCT coefficients
    - gain: float, output scale (the decoder's outputs are in (0, 2])
  Params per control frame, averaged over each click frame: amplitude, position, n_env envelope values.
  With model.transient_gate (an onset feature) only the amplitude is gated (`gated_params`): ungated, the decoder
  silences the clicks early in training (a click in every frame is a buzz) and they never come back.
  """

  def __init__(self, frame: int = 256, n_env: int = 16, gain: float = 0.25, fs: int = 44100,
               resampling_factor: int = 32, device: str = 'cuda'):
    super().__init__(fs=fs, resampling_factor=resampling_factor)
    assert frame % resampling_factor == 0, f"click frame {frame} must be a multiple of resampling_factor {resampling_factor}"
    self._frame = int(frame)
    self._n_env = int(n_env)
    self._gain = float(gain)
    self.gated_params = 1
    N = self._frame
    k = torch.arange(N, dtype=torch.float32)
    # orthonormal DCT-II basis weights: c_0 = sqrt(1/N), c_k = sqrt(2/N)
    c = torch.full((N,), math.sqrt(2.0 / N))
    c[0] = math.sqrt(1.0 / N)
    # inverse DCT (DCT-III): x[n] = sum_k c_k X[k] cos(pi k (2n + 1) / 2N)
    self.register_buffer('_idct', c[None, :] * torch.cos(math.pi * k[None, :] * (2 * k[:, None] + 1) / (2 * N)))  # [n, k]
    self.register_buffer('_k', k)
    self.register_buffer('_c', c)
    # envelope: n_env values at log-spaced coefficients, linearly interpolated -> [k, n_env]
    u = torch.log1p(k) / math.log(N) * (self._n_env - 1)
    lo = u.floor().clamp(max=self._n_env - 2).long()
    frac = u - lo.float()
    W = torch.zeros(N, self._n_env)
    W[torch.arange(N), lo] = 1.0 - frac
    W[torch.arange(N), lo + 1] = frac
    self.register_buffer('_env_w', W)

  @property
  def n_params(self):
    return 2 + self._n_env

  @property
  def jit_name(self):
    return "ClickSynth"

  def forward(self, params: torch.Tensor) -> torch.Tensor:
    """
    Args:
      - params: torch.Tensor[batch_size, 2 + n_env, n_ctrl], decoder outputs in (0, 2]
    Returns:
      - signal: torch.Tensor[batch_size, 1, n_ctrl * resampling_factor]
    """
    rf = int(self._resampling_factor)
    N = self._frame
    m = N // rf
    B, n_ctrl = params.shape[0], params.shape[-1]
    pad = (m - n_ctrl % m) % m
    if pad > 0:
      params = F.pad(params, [0, pad], mode='replicate')
    n_frames = params.shape[-1] // m
    p = params.reshape(B, params.shape[1], n_frames, m).mean(-1)                 # [B, P, frames]
    amp = p[:, 0, :] * self._gain                                                  # [B, frames]
    pos = (p[:, 1, :] * 0.5).clamp(0.0, 1.0) * (N - 1)                             # [B, frames], samples
    env = torch.matmul(p[:, 2:, :].transpose(1, 2), self._env_w.t())             # [B, frames, k]
    # an impulse at `pos` in the DCT domain: c_k cos(pi k (2 pos + 1) / 2N), coloured by the envelope
    X = self._c * torch.cos(math.pi * self._k * (2 * pos.unsqueeze(-1) + 1) / (2 * N)) * env
    x = torch.matmul(X, self._idct.t())
    x = x * amp.unsqueeze(-1)                                                      # [B, frames, N]
    return x.reshape(B, 1, n_frames * N)[:, :, :n_ctrl * rf]
