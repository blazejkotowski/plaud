import math
from typing import List, Optional

import torch
import torch.nn.functional as F

from .synths import BaseSynth, register_synth
from .stft_synth import Harmoniser, limit_mask


@register_synth
class SineBankSynth(BaseSynth):
  """
  Oscillators on a fixed pitch grid, step_cents apart from f_lo to f_hi, one level per oscillator per control frame,
  linear between frames; fixed random start phases. The steady-tone half of the universal synth (2026-10-26), with an
  StftSynth (no tonal locking) for noise and onsets: the drone's stacks of partials a few Hz apart (detuned unisons)
  are below any STFT's resolution that still makes a sharp hit, and the STFT synth renders them as a noise plateau;
  oscillators 10 cents apart hold them (model-free proof: experiments/tonal/universal_fit.py, journal 2026-10-25).

  A frame is one rotation per oscillator times a fixed [2K, hop] table of cos / sin(w n): two matrix products per
  frame (the two ends of the level ramp), no per-sample trig. Offline, frame t's levels sit at sample t * hop, as the
  StftSynth's frame centres; streaming has no lookahead, so the ramp ends there and the output is stream_delay samples
  late (>= hop; set it to the StftSynth's latency, n_fft / 2, to keep the two aligned).

  Bends act on the grid as StftSynth's on its bins (stretch, warp, roll map each oscillator's frequency to a source
  frequency), so tones and noise move together; harmonise snaps the oscillators' power to the held notes (Harmoniser,
  as StftSynth's bins); limit_components keeps the loudest oscillators. waveshaping_factor is StftSynth's coherence
  knob here too: each oscillator's level is scattered frame by frame, |sqrt(1 - w) + sqrt(w) g| with g complex
  Gaussian (mean power kept), so at 1 every sine is a narrow noise band (~ the frame rate wide).

  Arguments:
    - f_lo, f_hi: the grid's range in Hz (oscillators at or above fs / 2 are dropped)
    - step_cents: the grid spacing
    - seed: the start phases
    - stream_delay: samples of streaming delay (-1: hop)
    - tonal_loss_weight: weight of the tonal loss (aux_loss; 0 = off): the oscillators alone against the target's
      spectral peaks (tonal_db above the +-7-bin mean, within tonal_range_db of the frame's loudest) in long windows
      (tonal_ffts), each peak matched by the loudest oscillator output within +-tonal_cents (the grid is up to half
      a step off a partial). The audio loss alone can't bring the oscillators in: where the STFT part already plays a
      partial's energy as noise, a quieter oscillator only changes the mix to second order, under random-phase noise,
      and the drone smoke tests (2026-10-26) sent every oscillator to silence; this gives them a first-order target
    - tonal_median: 1 = a peak is judged against the +-7-bin median instead of the mean: a sine's main lobe no longer
      raises its own reference, while a noise bin needs tonal_db over the median (noisy sets: random noise peaks
      recruit oscillators; 6 dB over the mean passes ~5% of noise maxima)
    - tonal_off_weight: the tonal loss's other half (0 = off): the oscillators pushed down wherever the target has no
      peak (beyond +-2 bins and +-tonal_cents of one), by how far they exceed tonal_off_db under the target there.
      Without it the mixed loss lets the oscillators play noise (harbour's water: 95-99% oscillators), whose attacks
      are 5 ms ramps of random-phase sines instead of the STFT part's coherent onsets
  Params per control frame: one amplitude per oscillator.
  """

  def __init__(self, f_lo: float = 30.0, f_hi: float = 6000.0, step_cents: float = 10.0, seed: int = 0,
               stream_delay: int = -1, tonal_loss_weight: float = 0.0, tonal_ffts: List[int] = [32768, 8192],
               tonal_db: float = 6.0, tonal_range_db: float = 50.0, tonal_cents: float = 5.0, tonal_median: int = 0,
               tonal_off_weight: float = 0.0, tonal_off_db: float = -10.0, fs: int = 48000, resampling_factor: int = 256, streaming: bool = False,
               device: str = 'cuda'):
    super().__init__(fs=fs, resampling_factor=resampling_factor)
    self._hop = int(resampling_factor)
    self._f_lo = float(f_lo)
    self._step = float(step_cents)
    n = int(math.floor(1200.0 * math.log2(float(f_hi) / float(f_lo)) / float(step_cents))) + 1
    # built on the CPU (training sets CUDA as the default device; the seeded generator is a CPU one)
    f = float(f_lo) * 2.0 ** (torch.arange(n, dtype=torch.float64, device='cpu') * float(step_cents) / 1200.0)
    f = f[f < fs / 2.0]
    self._K = int(f.shape[0])
    self._delay = max(int(stream_delay), self._hop) if stream_delay >= 0 else self._hop
    self._streaming = streaming
    w = 2.0 * math.pi * f / float(fs)                                           # rad per sample
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    self.register_buffer('_freqs', f, persistent=False)
    self.register_buffer('_inc', (w * float(self._hop)) % (2.0 * math.pi), persistent=False)   # phase per frame
    self.register_buffer('_phi0', torch.rand(self._K, generator=g, dtype=torch.float64, device='cpu') * 2.0 * math.pi, persistent=False)
    n_ = torch.arange(self._hop, dtype=torch.float64, device='cpu')
    self.register_buffer('_table', torch.cat([torch.cos(w[:, None] * n_[None]), torch.sin(w[:, None] * n_[None])], 0).float(),
                         persistent=False)                                       # [2K, hop]
    self.register_buffer('_ramp', (torch.arange(self._hop, dtype=torch.float32, device='cpu') / float(self._hop)).view(1, 1, -1),
                         persistent=False)
    # streaming state: the phase at the next frame's start, the last frame's levels, the delay line
    self.register_buffer('_theta', torch.zeros(0, 0, dtype=torch.float64, device='cpu'), persistent=False)
    self.register_buffer('_a_prev', torch.zeros(0, 0, device='cpu'), persistent=False)
    self.register_buffer('_fifo', torch.zeros(0, 0, device='cpu'), persistent=False)
    self.tonal_loss_weight = float(tonal_loss_weight)
    self._tonal_ffts = [int(v) for v in tonal_ffts]
    self._tonal_ratio = 10.0 ** (float(tonal_db) / 10.0)
    self._tonal_floor = 10.0 ** (-float(tonal_range_db) / 20.0)
    self._tonal_cents = float(tonal_cents)
    self._tonal_median = int(tonal_median)
    self.tonal_off_weight = float(tonal_off_weight)
    self._tonal_off = 10.0 ** (float(tonal_off_db) / 20.0)
    self.register_buffer('_last_y', torch.zeros(0, 0, device='cpu'), persistent=False)   # for aux_loss
    self._harmoniser = Harmoniser(f)

  @property
  def n_params(self):
    return self._K

  @property
  def jit_name(self):
    return "SineBankSynth"

  @property
  def streaming(self):
    return self._streaming

  @streaming.setter
  def streaming(self, value: bool):
    self._streaming = value

  @property
  def latency(self) -> int:
    """Samples of delay when streaming (offline output is aligned with the analysis)."""
    return self._delay

  def _bend(self, a: torch.Tensor, spectral_roll: float, spectral_stretch: float, spectral_warp: float) -> torch.Tensor:
    """Each oscillator takes the level at its source frequency (linear between grid points, 0 off the grid)."""
    f = self._freqs
    top = float(self._fs) / 2.0
    if spectral_roll != 0.0:
      f = torch.remainder(f - max(0.0, min(spectral_roll, 1.0)) * top, top)
    if spectral_warp != 0.0:
      f = top * torch.pow(f / top, 1.0 / (2.0 ** max(-2.0, min(spectral_warp, 2.0))))
    if spectral_stretch != 0.0:
      f = f / (2.0 ** max(-2.0, min(spectral_stretch, 2.0)))
    K = self._K
    j = 1200.0 * torch.log2(torch.clamp(f, min=1.0e-3) / self._f_lo) / self._step
    inside = ((j >= 0.0) & (j <= float(K - 1))).to(a.dtype).view(1, K, 1)
    j = torch.clamp(j, 0.0, float(K - 1))
    i0 = torch.floor(j)
    frac = (j - i0).to(a.dtype).view(1, K, 1)
    i0l = i0.long()
    i1l = torch.clamp(i0l + 1, 0, K - 1)
    a0 = a.index_select(1, i0l)
    return (a0 + (a.index_select(1, i1l) - a0) * frac) * inside

  def forward(self, parameters: torch.Tensor, limit_components: float = 0.0, waveshaping_factor: float = 0.0,
              limit_mode: int = 0, spectral_roll: float = 0.0, spectral_stretch: float = 0.0,
              spectral_warp: float = 0.0, harmonise_amount: float = 0.0, harmonise_notes: int = 0,
              harmonise_focus: float = 0.0, partial_merge: bool = True,
              harmonise_cents: Optional[List[float]] = None) -> torch.Tensor:
    """
    Args:
      - parameters: torch.Tensor[batch_size, n_oscillators, n_frames], amplitudes
    Returns:
      - signal: torch.Tensor[batch_size, 1, n_frames * hop]
    """
    a = parameters
    if spectral_roll != 0.0 or spectral_stretch != 0.0 or spectral_warp != 0.0:
      a = self._bend(a, spectral_roll, spectral_stretch, spectral_warp)
    a = self._harmoniser(a, harmonise_amount, harmonise_notes, harmonise_focus, harmonise_cents)
    if limit_components > 0.0:
      a = a * limit_mask(a, limit_components, limit_mode)
    scatter = max(0.0, min(waveshaping_factor, 1.0))
    if scatter > 0.0:
      g = torch.randn(a.shape[0], a.shape[1], a.shape[2], 2, device=a.device, dtype=a.dtype) * math.sqrt(0.5 * scatter)
      a = a * torch.sqrt((math.sqrt(1.0 - scatter) + g[..., 0]) ** 2 + g[..., 1] ** 2)
    B, K, T = a.shape
    hop = self._hop
    two_pi = 2.0 * math.pi
    t = torch.arange(T, device=a.device, dtype=torch.float64).view(1, 1, T)
    inc = self._inc.view(1, K, 1)
    if self._streaming:
      if self._theta.shape[0] != B:
        self._theta = self._phi0.view(1, K).repeat(B, 1)
        self._a_prev = torch.zeros(B, K, device=a.device, dtype=a.dtype)
        self._fifo = torch.zeros(B, self._delay - hop, device=a.device, dtype=a.dtype)
      theta = torch.remainder(self._theta.unsqueeze(-1) + t * inc, two_pi)
      a0 = torch.cat([self._a_prev.unsqueeze(-1), a[:, :, :-1]], 2)             # the ramp ends on each frame
      a1 = a
      self._theta = torch.remainder(self._theta + float(T) * self._inc.view(1, K), two_pi)
      self._a_prev = a[:, :, -1].detach()
    else:
      # training draws new start phases every chunk: the levels must work whatever the oscillators' relative phases,
      # as they will at any point of a stream
      phi = torch.rand(K, device=a.device, dtype=torch.float64) * two_pi if self.training else self._phi0
      theta = torch.remainder(phi.view(1, K, 1) + t * inc, two_pi)
      a0 = a                                                                    # the ramp starts on each frame
      a1 = torch.cat([a[:, :, 1:], a[:, :, -1:]], 2)
    s = torch.sin(theta).to(a.dtype)
    c = torch.cos(theta).to(a.dtype)
    y0 = torch.matmul(torch.cat([a0 * s, a0 * c], 1).transpose(1, 2), self._table)   # [B, T, hop]
    y1 = torch.matmul(torch.cat([a1 * s, a1 * c], 1).transpose(1, 2), self._table)
    y = (y0 + (y1 - y0) * self._ramp).reshape(B, T * hop)
    if not self._streaming:
      self._last_y = y
    if self._streaming and self._delay > hop:
      full = torch.cat([self._fifo, y], 1)
      self._fifo = full[:, T * hop:]
      y = full[:, :T * hop]
    return y.unsqueeze(1)

  @torch.jit.ignore
  def aux_loss(self, target: torch.Tensor) -> torch.Tensor:
    """The tonal loss (see tonal_loss_weight): log-magnitude L1 of the oscillators' last output against the target
    (target [B, 1, n] or [B, n]) on the target's spectral peaks."""
    if (self.tonal_loss_weight == 0.0 and self.tonal_off_weight == 0.0) or self._last_y.numel() == 0:
      return torch.zeros((), device=target.device)
    x = target.reshape(-1, target.shape[-1]).float()
    y = self._last_y.reshape(-1, self._last_y.shape[-1]).float()
    n = min(x.shape[-1], y.shape[-1])
    x, y = x[:, :n], y[:, :n]
    f_top = float(self._freqs[-1]) * 2.0 ** (self._tonal_cents / 1200.0)
    total = torch.zeros((), device=x.device)
    for N in self._tonal_ffts:
      w = torch.hann_window(N, device=x.device)
      X = torch.stft(x, N, N // 4, window=w, return_complex=True).abs() / w.sum()       # [B, bins, frames]
      O = torch.stft(y, N, N // 4, window=w, return_complex=True).abs() / w.sum()
      B, nb, T = X.shape
      flat = lambda v: v.transpose(1, 2).reshape(B * T, 1, nb)
      unflat = lambda v: v.reshape(B, T, nb).transpose(1, 2)
      f = torch.arange(nb, device=x.device, dtype=torch.float32) * (float(self._fs) / N)
      band = ((f >= self._f_lo * 2.0 ** (-self._tonal_cents / 1200.0)) & (f <= f_top)).view(1, -1, 1)
      if self._tonal_median == 1:
        local = unflat(F.pad(flat(X.pow(2)), (7, 7), mode='replicate').unfold(-1, 15, 1).median(-1).values)
      else:
        local = unflat(F.avg_pool1d(flat(X.pow(2)), 15, 1, 7, count_include_pad=False))
      left = torch.cat([torch.zeros_like(X[:, :1]), X[:, :-1]], 1)
      right = torch.cat([X[:, 1:], torch.zeros_like(X[:, :1])], 1)
      peak = (X >= left) & (X > right) & (X.pow(2) > self._tonal_ratio * local) \
             & (X > self._tonal_floor * X.amax(1, keepdim=True)) & band
      # the oscillators' output within +-tonal_cents of each bin (at least the neighbours)
      r = torch.clamp(torch.ceil(f * (2.0 ** (self._tonal_cents / 1200.0) - 1.0) * N / float(self._fs)), min=1.0).long()
      Op = torch.zeros_like(O)
      for rv in torch.unique(r[band.view(-1)]).tolist():
        Op = torch.where((r == rv).view(1, -1, 1), unflat(F.max_pool1d(flat(O), 2 * rv + 1, 1, rv)), Op)
      eps = 1.0e-4 * X.amax(dim=(1, 2), keepdim=True) + 1.0e-6
      m = peak.to(X.dtype)
      total = total + self.tonal_loss_weight * ((torch.log(Op + eps) - torch.log(X + eps)).abs() * m).sum() / m.sum().clamp(min=1.0)
      if self.tonal_off_weight > 0.0:
        near = unflat(F.max_pool1d(flat(m), 5, 1, 2))                             # a peak's main lobe
        for rv in torch.unique(r[band.view(-1)]).tolist():
          if rv > 2:
            near = torch.where((r == rv).view(1, -1, 1), torch.maximum(near, unflat(F.max_pool1d(flat(m), 2 * rv + 1, 1, rv))), near)
        off = (1.0 - near) * band.to(X.dtype) * (X > self._tonal_floor * X.amax(1, keepdim=True)).to(X.dtype)
        over = F.relu(torch.log(O + eps) - torch.log(self._tonal_off * X + eps))
        total = total + self.tonal_off_weight * (over * off).sum() / off.sum().clamp(min=1.0)
    return total / float(len(self._tonal_ffts))
