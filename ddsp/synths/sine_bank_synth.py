import math
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from .synths import BaseSynth, register_synth
from .stft_synth import Harmoniser, bend_in_range, limit_mask, range_mask_frames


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

  Bends act on the oscillators' levels as StftSynth's on its bins, so tones and noise move together. Stretch maps each
  oscillator's frequency to a source frequency (f / 2^stretch, 0 off the grid). The others act within the bend range
  (bend_range_lo / hi in Hz: the oscillators in [lo, hi], default the whole bank): warp, then roll, by oscillator index
  (see bend_in_range: roll turns the range among itself, roll 1 = one turn; warp is a power curve on the position in the
  range, edges fixed); harmonise snaps the oscillators' power to the held notes (Harmoniser, as StftSynth's bins) and Shape
  acts on the range only, through a mask ramped over 6 oscillators (60 cents) inside each edge, which follows a moving
  edge across the call's frames when streaming. Then limit_components keeps the loudest oscillators.
  waveshaping_factor is the shape knob ('Shape'): the sine morphs toward a square wave as in the earlier synths
  (lerp(sin, tanh(g sin), w), drive g = 20 w / (1 - w)), kept at the same RMS, so the loudness holds. The shaped period
  is played from its Fourier series, odd harmonics 1..9 (one more matrix product per harmonic: ~5x the oscillator cost
  while the knob is up), each oscillator's harmonics only below 0.45 fs; the knob at 0 is the plain sine bank. With a
  bend range, each oscillator's harmonic weights are the plain sine's and the shaped sine's mixed by its mask value,
  at the same power, and only the oscillators in the range play harmonics.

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
    # shape knob: the harmonics of the shaped sine, as (oscillator, harmonic) pairs, h = 1 first (the plain bank), the
    # oscillators with h f < 0.45 fs; one table for all of them
    hs = [1, 3, 5, 7, 9]
    pi_, ph_, pid_ = [], [], []
    for hid, h in enumerate(hs):
      sel = torch.nonzero(f * h < 0.45 * float(fs)).view(-1)
      pi_.append(sel); ph_.append(torch.full_like(sel, h)); pid_.append(torch.full_like(sel, hid))
    pair_idx, pair_h, pair_hid = torch.cat(pi_), torch.cat(ph_), torch.cat(pid_)
    wp = w[pair_idx] * pair_h.to(torch.float64)
    self.register_buffer('_pair_idx', pair_idx, persistent=False)
    self.register_buffer('_pair_h', pair_h.to(torch.float64), persistent=False)
    self.register_buffer('_pair_hid', pair_hid, persistent=False)
    self.register_buffer('_table_ws', torch.cat([torch.cos(wp[:, None] * n_[None]), torch.sin(wp[:, None] * n_[None])], 0).float(),
                         persistent=False)                                       # [2P, hop]
    self.register_buffer('_ws_phi', torch.arange(2048, dtype=torch.float32) * (2.0 * math.pi / 2048.0), persistent=False)
    self.register_buffer('_ws_hs', torch.tensor(hs, dtype=torch.float32), persistent=False)
    self.register_buffer('_ws_cf', torch.zeros(pair_idx.shape[0]), persistent=False)
    self._ws_cached: float = -1.0
    self._ws_b1: float = 1.0                                                     # the shaped sine's h = 1 weight
    # bend range: the last streaming call's range (oscillators [a, b)), and the pairs / table playing a range (cached)
    self._rng_prev: List[int] = [-1, -1]
    self._sel_key: List[int] = [-1, -1, -1, -1]
    self.register_buffer('_sel', torch.zeros(0, dtype=torch.long), persistent=False)
    self.register_buffer('_table_sel', torch.zeros(0, 0), persistent=False)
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

  def _stretch(self, a: torch.Tensor, spectral_stretch: float) -> torch.Tensor:
    """Each oscillator takes the level at its source frequency f / 2^stretch (linear between grid points, 0 off the
    grid)."""
    f = self._freqs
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

  def _range(self, lo: float, hi: float) -> Tuple[int, int]:
    """The bend range [lo, hi] Hz as oscillators [a, b) (fs / 2 and above: to the top)."""
    if hi < lo:
      lo, hi = hi, lo
    a = 0
    b = self._K
    if lo > 0.0:
      a = int(torch.searchsorted(self._freqs, torch.full([1], lo, dtype=torch.float64, device=self._freqs.device))[0])
    if hi < float(self._fs) / 2.0:
      b = int(torch.searchsorted(self._freqs, torch.full([1], hi, dtype=torch.float64, device=self._freqs.device),
                                 right=True)[0])
    return a, b

  @torch.jit.export
  def bend_levels(self, a: torch.Tensor, spectral_roll: float, spectral_stretch: float, spectral_warp: float,
                  harmonise_amount: float, harmonise_notes: int, harmonise_focus: float,
                  harmonise_cents: Optional[List[float]], ra: int, rb: int, m: torch.Tensor) -> torch.Tensor:
    """The bends on the levels a [B, K, T]: stretch, then warp and roll within the range's oscillators [ra, rb), then
    harmonise, blended by the range mask m [K, T + 1] (column t + 1 for frame t; empty: the whole bank)."""
    if spectral_stretch != 0.0:
      a = self._stretch(a, spectral_stretch)
    a = bend_in_range(a, ra, rb, spectral_roll, spectral_warp)
    if m.numel() > 0 and harmonise_amount > 0.0 and (harmonise_notes & 4095) != 0:
      mh = m[:, 1:].unsqueeze(0).to(a.dtype)
      h = self._harmoniser(a, harmonise_amount, harmonise_notes, harmonise_focus, harmonise_cents)
      return h * mh + a * (1.0 - mh)
    return self._harmoniser(a, harmonise_amount, harmonise_notes, harmonise_focus, harmonise_cents)

  @torch.jit.export
  def bend_range(self, lo: float, hi: float) -> Tuple[int, int]:
    return self._range(lo, hi)

  def _range_pairs(self, a0: int, b0: int, a: int, b: int):
    """The (oscillator, harmonic) pairs a range plays: every oscillator's h = 1, the other harmonics of the oscillators
    in [a0, b0) or [a, b); and their rows of the table (cached until the range moves)."""
    if self._sel_key != [a0, b0, a, b] or self._sel.device != self._pair_idx.device:
      k = self._pair_idx
      on = (self._pair_h == 1.0) | ((k >= a) & (k < b)) | ((k >= a0) & (k < b0))
      sel = torch.nonzero(on).view(-1)
      P = self._pair_idx.shape[0]
      self._sel = sel
      self._table_sel = self._table_ws.index_select(0, torch.cat([sel, sel + P]))
      self._sel_key = [a0, b0, a, b]

  def _shape_coefs(self, ws: float) -> torch.Tensor:
    """The shaped sine's harmonic weights per pair (cached until the knob moves): the sine coefficients of
    lerp(sin x, tanh(g sin x), ws), g = 20 ws / (1 - ws), for h = 1, 3, .. 9, scaled to the power of a unit sine
    (sum b_h^2 = 1: the same RMS, so the loudness holds)."""
    if ws != self._ws_cached:
      g = (ws / (1.0 - ws + 1.0e-6)) * 20.0
      x = torch.sin(self._ws_phi)
      wv = (1.0 - ws) * x + ws * torch.tanh(g * x)
      b = (wv.view(1, -1) * torch.sin(self._ws_hs.view(-1, 1) * self._ws_phi.view(1, -1))).mean(1) * 2.0
      b = b / torch.sqrt((b * b).sum() + 1.0e-12)
      self._ws_cf = b.index_select(0, self._pair_hid)
      self._ws_b1 = float(b[0])
      self._ws_cached = ws
    return self._ws_cf

  def forward(self, parameters: torch.Tensor, limit_components: float = 0.0, waveshaping_factor: float = 0.0,
              limit_mode: int = 0, spectral_roll: float = 0.0, spectral_stretch: float = 0.0,
              spectral_warp: float = 0.0, harmonise_amount: float = 0.0, harmonise_notes: int = 0,
              harmonise_focus: float = 0.0, partial_merge: bool = True,
              harmonise_cents: Optional[List[float]] = None, bend_range_lo: float = 0.0,
              bend_range_hi: float = 24000.0) -> torch.Tensor:
    """
    Args:
      - parameters: torch.Tensor[batch_size, n_oscillators, n_frames], amplitudes
      - bend_range_lo, bend_range_hi: the bend range in Hz (default: the whole bank; fs / 2 and above: to the top)
    Returns:
      - signal: torch.Tensor[batch_size, 1, n_frames * hop]
    """
    a = parameters
    K = self._K
    ra, rb = self._range(bend_range_lo, bend_range_hi)
    ra0, rb0 = ra, rb
    if self._streaming:
      if self._rng_prev[0] >= 0:
        ra0, rb0 = self._rng_prev[0], self._rng_prev[1]
      self._rng_prev = [ra, rb]
    # the range's mask is trivial (all ones, still): Shape and harmonise as without a range, bit for bit
    whole = ra == 0 and rb == K and ra0 == ra and rb0 == rb
    m = torch.ones(0, 0)
    if not whole:
      m = range_mask_frames(K, ra0, rb0, ra, rb, 6, a.shape[2], a.device)              # [K, T + 1]
    a = self.bend_levels(a, spectral_roll, spectral_stretch, spectral_warp, harmonise_amount, harmonise_notes,
                         harmonise_focus, harmonise_cents, ra, rb, m)
    if limit_components > 0.0:
      a = a * limit_mask(a, limit_components, limit_mode)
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
    ws = max(0.0, min(waveshaping_factor, 1.0))
    if ws > 0.0 and not whole and not (ra >= rb and ra0 >= rb0):
      # Shape on the range only: pair (k, h) plays a_k c_kh, c_k the plain sine's weights (1 on h = 1) and the shaped
      # ones b_h mixed by the oscillator's mask m_k, at unit power: |(1 - m) e_1 + m b|^2 = (1 - m)^2 + 2 m (1 - m) b_1 + m^2
      cf = self._shape_coefs(ws)
      self._range_pairs(ra0, rb0, ra, rb)
      sel = self._sel
      pidx = self._pair_idx.index_select(0, sel)
      ph = self._pair_h.index_select(0, sel)
      mp = m.index_select(0, pidx)                                                       # [P', T + 1]
      b1 = self._ws_b1
      c = (torch.where((ph == 1.0).view(-1, 1), 1.0 - mp, torch.zeros_like(mp)) + mp * cf.index_select(0, sel).view(-1, 1)) \
          / torch.sqrt((1.0 - mp) ** 2 + 2.0 * b1 * mp * (1.0 - mp) + mp * mp)
      c = c.to(a.dtype)
      th = torch.remainder(theta.index_select(1, pidx) * ph.view(1, -1, 1), two_pi)
      a0 = a0.index_select(1, pidx) * c[:, :T].unsqueeze(0)
      a1 = a1.index_select(1, pidx) * c[:, 1:].unsqueeze(0)
      table = self._table_sel
    elif ws > 0.0 and whole:
      # the shaped period's harmonics: pair (k, h) plays amplitude a_k b_h at h times oscillator k's phase and frequency
      cf = self._shape_coefs(ws)
      th = torch.remainder(theta.index_select(1, self._pair_idx) * self._pair_h.view(1, -1, 1), two_pi)
      a0 = a0.index_select(1, self._pair_idx) * cf.view(1, -1, 1).to(a.dtype)
      a1 = a1.index_select(1, self._pair_idx) * cf.view(1, -1, 1).to(a.dtype)
      table = self._table_ws
    else:
      th = theta
      table = self._table
    s = torch.sin(th).to(a.dtype)
    c = torch.cos(th).to(a.dtype)
    y0 = torch.matmul(torch.cat([a0 * s, a0 * c], 1).transpose(1, 2), table)   # [B, T, hop]
    y1 = torch.matmul(torch.cat([a1 * s, a1 * c], 1).transpose(1, 2), table)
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
