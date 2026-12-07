import math
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from .synths import BaseSynth, register_synth


def limit_mask(x: torch.Tensor, limit_components: float, limit_mode: int) -> torch.Tensor:
  """limit_components: the mask keeping int(N * (1 - limit_components)) of the N components of x [B, N, T]: the loudest
  (mode 0), evenly spaced (1), the lowest (2), the highest (3), the loudest peaks (4), at random (5)."""
  N = x.shape[1]
  k = int(N * (1.0 - limit_components) + 0.5)
  if k < 1:
    k = 1
  if k >= N:
    return torch.ones(1, 1, 1, device=x.device, dtype=x.dtype)
  if limit_mode == 1:
    idx = torch.linspace(0.0, float(N - 1), k, device=x.device).round().long()
    return torch.zeros(N, device=x.device, dtype=x.dtype).index_fill(0, idx, 1.0).view(1, N, 1)
  elif limit_mode == 2:
    m = torch.zeros(1, N, 1, device=x.device, dtype=x.dtype)
    m[:, :k, :] = 1.0
    return m
  elif limit_mode == 3:
    m = torch.zeros(1, N, 1, device=x.device, dtype=x.dtype)
    m[:, N - k:, :] = 1.0
    return m
  elif limit_mode == 4:
    a = x.abs()
    left = torch.zeros_like(a); right = torch.zeros_like(a)
    left[:, 1:, :] = a[:, :-1, :]
    right[:, :-1, :] = a[:, 1:, :]
    is_peak = (a >= left) & (a >= right)
    score = torch.where(is_peak, a, torch.full_like(a, -1.0))
    _, idx = torch.topk(score, k, dim=1)
    m = torch.zeros_like(a)
    m.scatter_(1, idx, 1.0)
    return m * is_peak.to(x.dtype)
  elif limit_mode == 5:
    return (torch.rand(x.shape[0], N, x.shape[2], device=x.device) < float(k) / float(N)).to(x.dtype)
  else:
    _, idx = torch.topk(x.abs(), k, dim=1)
    m = torch.zeros_like(x)
    m.scatter_(1, idx, 1.0)
    return m


def gather_interp(x: torch.Tensor, src: torch.Tensor, wrap: bool) -> torch.Tensor:
  """x [B, N, T] read at the fractional component indices src [N], linear between neighbours: wrapping around the N
  components (wrap) or clamped to them."""
  N = x.shape[1]
  if wrap:
    s = src % float(N)
    i0 = torch.floor(s)
    frac = (s - i0).to(x.dtype).view(1, N, 1)
    i0l = i0.long() % N
    i1l = (i0l + 1) % N
  else:
    s = torch.clamp(src, 0.0, float(N - 1))
    i0 = torch.floor(s)
    frac = (s - i0).to(x.dtype).view(1, N, 1)
    i0l = i0.long()
    i1l = torch.clamp(i0l + 1, 0, N - 1)
  a0 = x.index_select(1, i0l)
  a1 = x.index_select(1, i1l)
  return a0 + (a1 - a0) * frac


def bend_in_range(x: torch.Tensor, a: int, b: int, roll: float, warp: float) -> torch.Tensor:
  """The bend range's warp, then roll, on the components [a, b) of x [B, N, T] (K' = b - a; nothing moves outside, and
  nothing at all with K' < 2). Warp: output a + i reads a + u' (K' - 1), u' = u ^ (1 / 2^warp), u = i / (K' - 1), so
  both edges stay. Roll: output a + i reads a + ((i - roll K') mod K'), wrapping within the range: roll 1 is one turn."""
  Kp = b - a
  if Kp < 2 or (roll == 0.0 and warp == 0.0):
    return x
  N = x.shape[1]
  full = a == 0 and b == N
  y = x if full else x[:, a:b]
  i = torch.arange(Kp, device=x.device, dtype=torch.float64)
  if warp != 0.0:
    gamma = 2.0 ** max(-2.0, min(warp, 2.0))
    y = gather_interp(y, float(Kp - 1) * torch.pow(i / float(Kp - 1), 1.0 / gamma), False)
  if roll != 0.0:
    y = gather_interp(y, i - max(0.0, min(roll, 1.0)) * float(Kp), True)
  if full:
    return y
  return torch.cat([x[:, :a], y, x[:, b:]], 1)


def range_mask(n: int, a: int, b: int, ramp: int, device: torch.device) -> torch.Tensor:
  """[n]: 1 on the components [a, b), 0 outside, ramped over `ramp` components inside each edge that is not the end
  of all n (so the whole range is all ones)."""
  k = torch.arange(n, device=device, dtype=torch.float32)
  m = ((k >= float(a)) & (k < float(b))).to(torch.float32)
  if a > 0:
    m = torch.minimum(m, torch.clamp((k - float(a) + 1.0) / float(ramp), 0.0, 1.0))
  if b < n:
    m = torch.minimum(m, torch.clamp((float(b) - k) / float(ramp), 0.0, 1.0))
  return m


def range_mask_frames(n: int, a0: int, b0: int, a: int, b: int, ramp: int, T: int,
                      device: torch.device) -> torch.Tensor:
  """[n, T + 1]: the range mask from the previous call's range [a0, b0) (column 0, the frame before the call) to this
  call's [a, b) (column T), linear across the call's frames, so a moving edge doesn't click."""
  m = range_mask(n, a, b, ramp, device)
  if a0 == a and b0 == b:
    return m.view(n, 1).expand(n, T + 1)
  m0 = range_mask(n, a0, b0, ramp, device)
  r = torch.arange(T + 1, device=device, dtype=torch.float32) / float(max(T, 1))
  return m0.view(n, 1) + (m - m0).view(n, 1) * r.view(1, T + 1)


class Harmoniser(torch.nn.Module):
  """Harmonise for a fixed set of components (bins, oscillators) at frequencies freqs: snap them to the pitch classes
  in `notes` (bit k = pitch class k, C = 0), each detuned by cents[k], as BendableNoiseBandSynth does its bands:
  every component between f_lo and f_hi sends `amount` of its power (components add incoherently) to the component
  nearest its nearest allowed note, spread over a Gaussian of up to +-0.35 semitone at a soft focus (0; 1 = laser).
  Components are only as fine as their spacing: an STFT bin is wider than a semitone below ~800 Hz (1024 points,
  48 kHz), so there only the stretches between notes empty; a 10-cent grid takes the detune to 10 cents."""

  def __init__(self, freqs: torch.Tensor, f_lo: float = 30.0, f_hi: float = 12000.0):
    super().__init__()
    f = freqs.float()
    self.register_buffer('_pitch', 69.0 + 12.0 * torch.log2(torch.clamp(f, min=1.0) / 440.0), persistent=False)
    self.register_buffer('_keep', (f >= f_lo) & (f <= f_hi), persistent=False)
    self.register_buffer('_idx', torch.zeros(0, 1, dtype=torch.long), persistent=False)
    self.register_buffer('_w', torch.zeros(0, 1), persistent=False)
    self.register_buffer('_M', torch.zeros(0, 0), persistent=False)              # [N, N]: moved = M @ power
    self._notes: int = -1
    self._focus: float = -1.0
    self._cents: List[float] = [0.0] * 12

  def _build(self, notes: int, focus: float, cents: List[float]):
    pitch = self._pitch
    N = pitch.shape[0]
    dev = pitch.device
    bits = torch.tensor([(notes >> k) & 1 for k in range(12)], device=dev)
    detune = torch.tensor(cents, dtype=torch.float32, device=dev) / 100.0
    midi = torch.arange(12, 136, device=dev)
    allowed = bits[midi % 12] == 1
    targets = midi[allowed].float() + detune[midi[allowed] % 12]                 # [M] allowed (detuned) pitches
    which = torch.argmin(torch.abs(pitch.unsqueeze(1) - targets.unsqueeze(0)), dim=1)
    nearest_note = targets[which]
    note_comp = torch.argmin(torch.abs(targets.unsqueeze(1) - pitch.unsqueeze(0)), dim=1)
    own = torch.arange(N, device=dev)
    dest = torch.where(self._keep, note_comp[which], own)
    width = 0.35 * (1.0 - max(0.0, min(focus, 1.0)))
    if width < 1.0e-3:
      idx = dest.unsqueeze(1)
      w = torch.ones(N, 1, device=dev)
    else:
      offsets = torch.arange(-16, 17, device=dev)
      idx = torch.clamp(dest.unsqueeze(1) + offsets.unsqueeze(0), 0, N - 1)                         # [N, 33]
      w = torch.exp(-0.5 * ((pitch[idx] - nearest_note.unsqueeze(1)) / width) ** 2)
      w[:, 16] = 1.0
      w = w / w.sum(dim=1, keepdim=True)
      stay = torch.zeros_like(w)
      stay[:, 16] = 1.0
      idx = torch.where(self._keep.unsqueeze(1), idx, own.unsqueeze(1).expand(N, 33))
      w = torch.where(self._keep.unsqueeze(1), w, stay)
    self._idx = idx
    self._w = w
    rows = idx.reshape(-1)
    cols = own.unsqueeze(1).expand(N, idx.shape[1]).reshape(-1)
    self._M = torch.zeros(N, N, device=dev).index_put_((rows, cols), w.reshape(-1), accumulate=True)
    self._notes = notes
    self._focus = focus
    self._cents = cents

  def forward(self, x: torch.Tensor, amount: float, notes: int, focus: float,
              cents: Optional[List[float]] = None) -> torch.Tensor:
    """x [B, N, T] amplitudes; amount 0 or no notes = x unchanged."""
    amount = max(0.0, min(amount, 1.0))
    notes = notes & 4095
    if amount <= 0.0 or notes == 0:
      return x
    c = [0.0] * 12
    if cents is not None and len(cents) == 12:
      c = [max(-100.0, min(float(v), 100.0)) for v in cents]
    changed = notes != self._notes or abs(focus - self._focus) > 1.0e-4 or self._idx.shape[0] != x.shape[1]
    for k in range(12):
      if abs(c[k] - self._cents[k]) > 1.0e-3:
        changed = True
    if changed:
      self._build(notes, focus, c)
    P = x * x
    moved = torch.matmul(self._M.to(P.dtype), P)
    return torch.sqrt(torch.clamp((1.0 - amount) * P + amount * moved, min=0.0))


@register_synth
class StftSynth(BaseSynth):
  """
  Spectral-magnitude synth: the decoder gives one STFT frame of bin magnitudes per control frame (hop =
  resampling_factor); the phase is never learned but rebuilt from the magnitudes by phase gradient integration
  (RTPGHI, Prusa & Holighaus 2017), then an inverse STFT with overlap-add. Random-phase noise bands can't make a
  coherent attack; this can, and it stays coherent after a bend because the phase is recomputed from the bent
  magnitudes.

  Phase (no lookahead, so training and streaming do the same thing). For a Gaussian-like window and the phase taken
  at each frame's centre: dphi/dt = ds/dw / lam + 2 pi w and dphi/dw = -lam ds/dt (s = log magnitude, t in samples,
  w in cycles/sample, lam = 0.25645 n_fft^2 for Hann). RTPGHI integrates loudest-first with a heap, which is
  sequential per bin. Here it is vectorised over bins: every spectral peak takes its phase from the previous frame
  (time direction), and every other bin is locked to its peak through the frequency direction ('locked'), or, in
  'anchor' mode, onset frames integrate the whole frame from its loudest peak so a broadband attack is one coherent
  click. Mode 'random' gives the noise-band equivalent. The decoder can't predict the random fine structure of noise,
  so its magnitudes are smooth, and smooth magnitudes locked together buzz at the frame rate: 'hybrid' keeps the
  coherent phase only where a sound starts (the magnitude rising by rise_db around a bin) or on a tonal peak (tonal_db
  above its surroundings, with its main lobe), and gives every other bin random phase, louder by sqrt(n_fft / hop)
  because random phases overlap-add incoherently.

  Bends work on the bin vector at control rate, as in BendableNoiseBandSynth (roll, stretch, warp, harmonise, limiting);
  warp, roll and harmonise act within the bend range (bend_range_lo / hi, see forward);
  `waveshaping_factor` is the shape knob ('Shape'): a level-compensated saturation of the output (see _saturate); it was
  a phase scramble (share of random phase, 0 coherent .. 1 noise) until 2026-10-26, nearly inaudible and up to 1.8x too loud.

  Arguments:
    - n_fft: int, window length (Hann); resampling_factor is the hop and must divide n_fft
    - phase: 'locked', 'anchor' or 'random'
    - tol: bins quieter than tol * the frame's loudest get random phase
    - tonal_hi_db / tonal_hi_hz: hybrid, above tonal_hi_hz only peaks tonal_hi_db above their surround are tonal (off
      when < 0). At 2 dB everywhere the decoder's static ripples above 2 kHz lock into a comb of steady lines over
      what is diffuse noise in the original: the "heavy synthetic block" of the drone model
    - mag_loss_weight: weight of the loss on the predicted magnitudes against the target's STFT (aux_loss)
    - mag_eps: its log epsilon (the hiss floor sits near 1e-5); mag_weighting: 'flat' or 'log' (per octave)
    - hf_boost: the bins above hf_hz weigh this much more in the magnitude loss (1 = off)
    - sc_whiten: 1 = spectral convergence on the spectrum whitened by the target's own long-term level, so every
      region counts by its relative error rather than its energy (0 = off: the loud lows take most of it)
  Params per control frame: n_fft // 2 + 1 bin magnitudes, in units of the window sum (a sine of amplitude A ~ A/2).
  """

  def __init__(self, n_fft: int = 1024, phase: str = 'locked', tol: float = 1.0e-5, onset_db: float = 6.0,
               rise_db: float = 3.0, tonal_db: float = 8.0, onset_hold: int = 3, median_gain: float = 1.0,
               peak_freq: int = 0, tonal_hi_db: float = -1.0, tonal_hi_hz: float = 2000.0,
               mag_loss_weight: float = 1.0, tex_loss_weight: float = 0.0, mag_eps: float = 1.0e-5, mag_weighting: str = 'flat',
               hf_boost: float = 1.0, hf_hz: float = 2000.0, sc_whiten: int = 0, fs: int = 48000, resampling_factor: int = 256,
               streaming: bool = False, device: str = 'cuda'):
    super().__init__(fs=fs, resampling_factor=resampling_factor)
    assert n_fft % resampling_factor == 0, f"hop {resampling_factor} must divide n_fft {n_fft}"
    self._n_fft = int(n_fft)
    self._hop = int(resampling_factor)
    self._K = self._n_fft // 2 + 1
    self._phase_mode = {'random': 0, 'locked': 1, 'anchor': 2, 'hybrid': 3}[phase]
    self._tol = float(tol)
    self._onset = float(onset_db) / 20.0 * math.log(10.0)                       # log-magnitude rise of an onset bin
    self._rise = float(rise_db) / 20.0 * math.log(10.0)                         # hybrid: a local rise this big is an onset
    self._tonal = float(tonal_db) / 20.0 * math.log(10.0)                       # hybrid: a peak this far above its surround is tonal
    # hybrid: above tonal_hi_hz a peak must stand tonal_hi_db above its surround instead (< 0: tonal_db everywhere)
    self._tonal_hi = float(tonal_hi_db) / 20.0 * math.log(10.0) if tonal_hi_db >= 0.0 else -1.0
    self._tonal_hi_hz = float(tonal_hi_hz)
    self._hold = int(onset_hold)                                                # hybrid: frames an onset bin stays coherent after
    # random phase overlap-adds incoherently: hop / n_fft of the power a consistent signal gets
    self._incoherent_gain = math.sqrt(float(n_fft) / float(resampling_factor))
    # a log-magnitude loss fits the median of a noisy bin's magnitude; random-phase bins should play its RMS: x1.201
    # for Rayleigh-distributed magnitudes (sqrt(1 / ln 2)). Applied to the random-phase bins only (1 = off).
    self._median_gain = float(median_gain)
    # 1: a peak's phase advances at its parabola-interpolated frequency (log magnitude, as for Hann) instead of the
    # Gaussian log-slope estimate, which is biased on the decoder's smooth peaks
    self._peak_freq = int(peak_freq)
    self._lam = 0.25645 * float(self._n_fft) ** 2
    self._streaming = streaming
    self.mag_loss_weight = float(mag_loss_weight)
    # texture: a log-magnitude L1 fits the mean of a bin's fluctuating magnitude, so the decoder plays a static,
    # smoothed spectrum (heard as phasy on the drone). This matches each loud bin's mean frame-to-frame log-magnitude
    # change to the target's: the amount of fluctuation, not its exact values (0 = off)
    self.tex_loss_weight = float(tex_loss_weight)
    self._mag_eps = float(mag_eps)
    # 'log': each bin weighted by 1 / its frequency (from 50 Hz), so every octave counts the same (the bins below
    # 200 Hz are 4 of 513 but carry the kick and the rumble); 'flat': every bin the same
    f = torch.arange(n_fft // 2 + 1, dtype=torch.float32) * fs / n_fft
    wb = 1.0 / torch.clamp(f, min=50.0) if mag_weighting == 'log' else torch.ones_like(f)
    wb = torch.where(f >= hf_hz, wb * float(hf_boost), wb)
    self._sc_whiten = int(sc_whiten)
    self.register_buffer('_mag_w', (wb / wb.mean()).view(1, -1, 1), persistent=False)
    N = self._n_fft
    w = torch.hann_window(N, periodic=True)
    self.register_buffer('_window', w, persistent=False)
    self._wsum = float(w.sum())
    self._wss = float((w * w).sum()) / float(self._hop)                           # overlap-added w^2 (constant)
    k = torch.arange(self._K, dtype=torch.float32)
    self.register_buffer('_band_idx', k.clone(), persistent=False)
    self.register_buffer('_bin_omega', (2.0 * math.pi * k / N).view(1, -1, 1), persistent=False)
    # streaming state: previous frame's log magnitudes and phases, and the overlap-add tail
    self.register_buffer('_s_prev', torch.zeros(0, 0), persistent=False)
    self.register_buffer('_phi_prev', torch.zeros(0, 0), persistent=False)
    self.register_buffer('_tail', torch.zeros(0, 0), persistent=False)
    self.register_buffer('_rise_prev', torch.zeros(0, 0, 0), persistent=False)   # hybrid: the last onset_hold frames' onsets
    self.register_buffer('_last_mag', torch.zeros(0, 0, 0), persistent=False)       # for aux_loss
    self._rng_prev: List[int] = [-1, -1]                                          # streaming: the last call's bend range (bins)
    self._harmoniser = Harmoniser(k * float(fs) / float(N))

  @property
  def n_params(self):
    return self._K

  @property
  def jit_name(self):
    return "StftSynth"

  @property
  def streaming(self):
    return self._streaming

  @streaming.setter
  def streaming(self, value: bool):
    self._streaming = value

  @property
  def latency(self) -> int:
    """Samples of delay when streaming (offline output is aligned with the analysis)."""
    return self._n_fft // 2

  # ── bends (as BendableNoiseBandSynth, on the bin vector) ──
  def _gather_interp(self, x: torch.Tensor, src: torch.Tensor, wrap: bool) -> torch.Tensor:
    return gather_interp(x, src, wrap)

  def _limit_mask(self, x: torch.Tensor, limit_components: float, limit_mode: int) -> torch.Tensor:
    return limit_mask(x, limit_components, limit_mode)

  def _apply_spectral(self, x: torch.Tensor, spectral_roll: float, spectral_stretch: float,
                      spectral_warp: float, a: int, b: int) -> torch.Tensor:
    """Stretch (all bins), then warp and roll within the bend range's bins [a, b) (see bend_in_range)."""
    if spectral_stretch != 0.0:
      scale = 2.0 ** max(-2.0, min(spectral_stretch, 2.0))
      x = self._gather_interp(x, self._band_idx / scale, False)
    return bend_in_range(x, a, b, spectral_roll, spectral_warp)

  @torch.jit.export
  def bend_range(self, lo: float, hi: float) -> Tuple[int, int]:
    return self._range(lo, hi)

  @torch.jit.export
  def bend_mags(self, x: torch.Tensor, spectral_roll: float, spectral_stretch: float, spectral_warp: float,
                lo: float, hi: float) -> torch.Tensor:
    """Stretch, warp and roll on bin magnitudes x [B, K, T] with the bend range [lo, hi] Hz (for checks)."""
    ra, rb = self._range(lo, hi)
    return self._apply_spectral(x, spectral_roll, spectral_stretch, spectral_warp, ra, rb)

  def _range(self, lo: float, hi: float) -> Tuple[int, int]:
    """The bend range [lo, hi] Hz as bins [a, b): ceil(lo / bin_hz) to floor(hi / bin_hz) inclusive (fs / 2 and above:
    to the top)."""
    if hi < lo:
      lo, hi = hi, lo
    bin_hz = float(self._fs) / float(self._n_fft)
    K = self._K
    a = 0
    b = K
    if lo > 0.0:
      a = min(int(math.ceil(lo / bin_hz)), K)
    if hi < float(self._fs) / 2.0:
      b = min(max(int(math.floor(hi / bin_hz)) + 1, 0), K)
    if b < a:
      b = a
    return a, b

  # ── phase ──
  def _phase(self, mag: torch.Tensor, s_prev: torch.Tensor, phi_prev: torch.Tensor,
             rise_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """mag [B, K, T] -> (phase, magnitude gain) [B, K, T], continuing from the previous frame's log magnitude and
    phase [B, K]."""
    B, K, T = mag.shape
    N = float(self._n_fft)
    hop = float(self._hop)
    s = torch.log(mag + 1.0e-9)
    s_all = torch.cat([s_prev.unsqueeze(-1), s], dim=2)                          # [B, K, T+1]
    dsw = torch.zeros_like(s_all)
    dsw[:, 1:-1, :] = (s_all[:, 2:, :] - s_all[:, :-2, :]) * (N / 2.0)
    dt = dsw / self._lam + self._bin_omega                                      # rad per sample
    D = hop * 0.5 * (dt[:, :, :-1] + dt[:, :, 1:])                              # time step, [B, K, T]
    dst = (s_all[:, :, 1:] - s_all[:, :, :-1]) / hop
    dw = -self._lam * dst                                                       # rad per cycle/sample
    step = (dw[:, 1:, :] + dw[:, :-1, :]) / (2.0 * N)
    C = torch.cat([torch.zeros_like(step[:, :1, :]), torch.cumsum(step, dim=1)], dim=1)    # [B, K, T]

    left = torch.cat([torch.full_like(s[:, :1, :], -1.0e9), s[:, :-1, :]], dim=1)
    right = torch.cat([s[:, 1:, :], torch.full_like(s[:, :1, :], -1.0e9)], dim=1)
    loud = mag > self._tol * mag.amax(dim=1, keepdim=True)
    is_peak = (s >= left) & (s > right) & loud
    idx = torch.arange(K, device=mag.device).view(1, K, 1).expand(B, K, T)
    lp = torch.cummax(torch.where(is_peak, idx, torch.full_like(idx, -1)), dim=1).values
    rp = torch.flip(torch.cummin(torch.flip(torch.where(is_peak, idx, torch.full_like(idx, K)), [1]), dim=1).values, [1])
    dl = torch.where(lp >= 0, idx - lp, torch.full_like(idx, 1 << 30))
    dr = torch.where(rp < K, rp - idx, torch.full_like(idx, 1 << 30))
    peak = torch.where(dl <= dr, lp, rp)
    has_peak = (lp >= 0) | (rp < K)
    peak = torch.where(has_peak, peak, idx).clamp(0, K - 1)
    if self._phase_mode == 2:
      # onset frames: lock every bin to the frame's loudest bin, so the attack is coherent across the spectrum
      rise = ((dst * hop) * loud.to(s.dtype)).sum(1) / loud.to(s.dtype).sum(1).clamp(min=1.0)      # [B, T]
      top = torch.argmax(s, dim=1, keepdim=True).expand(B, K, T)
      peak = torch.where((rise > self._onset).unsqueeze(1), top, peak)
    coherent = loud
    gain = torch.ones_like(mag)
    if self._phase_mode == 3:
      rise = F.avg_pool1d((s_all[:, :, 1:] - s_all[:, :, :-1]).transpose(1, 2).reshape(B * T, 1, K), 17, 1, 8,
                          count_include_pad=False).reshape(B, T, K).transpose(1, 2)
      surround = F.avg_pool1d(s.transpose(1, 2).reshape(B * T, 1, K), 13, 1, 6,
                              count_include_pad=False).reshape(B, T, K).transpose(1, 2)
      if self._tonal_hi >= 0.0:
        hi = (self._band_idx.view(1, -1, 1) * (float(self._fs) / N)) >= self._tonal_hi_hz
        thr = torch.where(hi, torch.full_like(s, self._tonal_hi), torch.full_like(s, self._tonal))
        tonal = (is_peak & (s - surround > thr)).to(s.dtype)
      else:
        tonal = (is_peak & (s - surround > self._tonal)).to(s.dtype)
      tonal = F.max_pool1d(tonal.transpose(1, 2).reshape(B * T, 1, K), 5, 1, 2).reshape(B, T, K).transpose(1, 2) > 0.5
      onset = (rise > self._rise).to(s.dtype)
      if self._hold > 0:
        # an onset bin stays coherent while the frames overlapping it play: a coherent frame among random-phase
        # neighbours overlap-adds incoherently and loses its level
        past = rise_prev if rise_prev.shape[0] == B else torch.zeros(B, K, self._hold, device=mag.device, dtype=s.dtype)
        full = torch.cat([past, onset], 2)
        if self._streaming:
          self._rise_prev = full[:, :, full.shape[2] - self._hold:]
        onset = F.max_pool1d(full, self._hold + 1, 1)[:, :, full.shape[2] - self._hold - T:]
      coherent = loud & ((onset > 0.5) | tonal)
      gain = torch.where(coherent, gain, gain * (self._incoherent_gain * self._median_gain))
    if self._peak_freq == 1:
      s_all_l = torch.cat([s_all[:, :1, :], s_all[:, :-1, :]], dim=1)
      s_all_r = torch.cat([s_all[:, 1:, :], s_all[:, -1:, :]], dim=1)
      den = s_all_l - 2.0 * s_all + s_all_r
      delta = torch.where(den < -1.0e-6, 0.5 * (s_all_l - s_all_r) / den, torch.zeros_like(den)).clamp(-0.5, 0.5)
      dtq = 2.0 * math.pi * (self._band_idx.view(1, -1, 1) + delta) / N
      peak_all = torch.cat([is_peak[:, :, :1], is_peak], dim=2)
      dt = torch.where(peak_all, dtq, dt)
      D = hop * 0.5 * (dt[:, :, :-1] + dt[:, :, 1:])
    Cp = torch.gather(C, 1, peak)
    E = C - Cp
    noise = (torch.rand_like(mag) * 2.0 - 1.0) * math.pi
    phi = torch.empty_like(mag)
    cur = phi_prev
    for t in range(T):
      anchor = torch.gather(cur + D[:, :, t], 1, peak[:, :, t])
      cur = torch.where(coherent[:, :, t], anchor + E[:, :, t], noise[:, :, t])
      cur = torch.remainder(cur + math.pi, 2.0 * math.pi) - math.pi            # wrapped: float32 holds over hours
      phi[:, :, t] = cur
    return phi, gain

  def forward(self, parameters: torch.Tensor, limit_components: float = 0.0, waveshaping_factor: float = 0.0,
              limit_mode: int = 0, spectral_roll: float = 0.0, spectral_stretch: float = 0.0,
              spectral_warp: float = 0.0, harmonise_amount: float = 0.0, harmonise_notes: int = 0,
              harmonise_focus: float = 0.0, partial_merge: bool = True,
              harmonise_cents: Optional[List[float]] = None, bend_range_lo: float = 0.0,
              bend_range_hi: float = 24000.0) -> torch.Tensor:
    """
    Args:
      - parameters: torch.Tensor[batch_size, n_fft // 2 + 1, n_frames], bin magnitudes
      - bend_range_lo, bend_range_hi: the bend range in Hz (fs / 2 and above: to the top): warp and roll move the bins in
        it among themselves, harmonise acts on them only (ramped over 2 bins inside each edge, the edges moving across
        the call's frames when streaming); stretch, limiting and Shape (a saturation of the output) ignore it
    Returns:
      - signal: torch.Tensor[batch_size, 1, n_frames * hop]
    """
    mag = parameters
    if not self._streaming:
      self._last_mag = mag
    ra, rb = self._range(bend_range_lo, bend_range_hi)
    ra0, rb0 = ra, rb
    if self._streaming:
      if self._rng_prev[0] >= 0:
        ra0, rb0 = self._rng_prev[0], self._rng_prev[1]
      self._rng_prev = [ra, rb]
    mag = self._apply_spectral(mag, spectral_roll, spectral_stretch, spectral_warp, ra, rb)
    if harmonise_amount > 0.0 and (harmonise_notes & 4095) != 0 and not (ra == 0 and rb == self._K and ra0 == ra and rb0 == rb):
      m = range_mask_frames(self._K, ra0, rb0, ra, rb, 2, mag.shape[2], mag.device)[:, 1:].unsqueeze(0).to(mag.dtype)
      h = self._harmoniser(mag, harmonise_amount, harmonise_notes, harmonise_focus, harmonise_cents)
      mag = h * m + mag * (1.0 - m)
    else:
      mag = self._harmoniser(mag, harmonise_amount, harmonise_notes, harmonise_focus, harmonise_cents)
    if limit_components > 0.0:
      mag = mag * self._limit_mask(mag, limit_components, limit_mode)
    B, K, T = mag.shape
    N, hop = self._n_fft, self._hop
    if self._streaming and self._s_prev.shape[0] == B:
      s_prev, phi_prev = self._s_prev, self._phi_prev
    else:
      s_prev = torch.full((B, K), math.log(1.0e-9), device=mag.device, dtype=mag.dtype)
      phi_prev = torch.zeros(B, K, device=mag.device, dtype=mag.dtype)
    with torch.no_grad():
      gain = torch.ones_like(mag)
      if self._phase_mode == 0:
        phi = (torch.rand_like(mag) * 2.0 - 1.0) * math.pi
        gain = gain * (self._incoherent_gain * self._median_gain)
      else:
        phi, gain = self._phase(mag.detach(), s_prev, phi_prev, self._rise_prev if self._streaming else torch.zeros(0, 0, 0))
    if self._streaming:
      self._s_prev = torch.log(mag[:, :, -1].detach() + 1.0e-9)
      self._phi_prev = phi[:, :, -1]
    X = torch.polar(mag * gain * self._wsum, phi)                                      # [B, K, T]
    frames = torch.fft.irfft(X.transpose(1, 2), n=N, dim=-1)                    # [B, T, N], centre at index 0
    frames = torch.roll(frames, N // 2, dims=-1) * (self._window / self._wss)
    # overlap-add: frame t covers [t*hop, t*hop + N) of the buffer
    y = F.fold(frames.transpose(1, 2), output_size=(1, (T - 1) * hop + N), kernel_size=(1, N), stride=(1, hop))
    y = y.reshape(B, (T - 1) * hop + N)
    if self._streaming:
      if self._tail.shape[0] == B:
        y[:, :N - hop] = y[:, :N - hop] + self._tail
      self._tail = y[:, T * hop:].detach()
      out = y[:, :T * hop]
    else:
      # offline: frame t is centred on sample t*hop, as in the analysis
      out = y[:, N // 2:N // 2 + T * hop]
      if out.shape[-1] < T * hop:
        out = F.pad(out, [0, T * hop - out.shape[-1]])
    if waveshaping_factor > 0.0:
      out = self._saturate(out, max(0.0, min(waveshaping_factor, 1.0)))
    return out.unsqueeze(1)

  def _saturate(self, y: torch.Tensor, ws: float) -> torch.Tensor:
    """The shape knob on the output: lerp(u, tanh(g u), ws), g = 20 ws / (1 - ws), on u = y / (3 e) with e the signal's own
    level (the block RMS, linear between control frames), so the saturation is the same on a quiet tail and a loud hit;
    then each block's RMS is brought back to its pre-shaping value (loudness held). The noise gets clipped and grainy, a
    sine-like peak squared."""
    B, n = y.shape
    hop = self._hop
    T = n // hop
    if T == 0:
      return y
    blocks = y[:, :T * hop].reshape(B, T, hop)
    e = torch.sqrt((blocks * blocks).mean(-1) + 1.0e-12)                              # [B, T]
    e_s = F.interpolate(e.unsqueeze(1), scale_factor=float(hop), mode='linear')       # [B, 1, T * hop]
    e_s = e_s.reshape(B, T * hop)
    u = y[:, :T * hop] / (3.0 * e_s)
    g = (ws / (1.0 - ws + 1.0e-6)) * 20.0
    w = (u + ws * (torch.tanh(g * u) - u)) * (3.0 * e_s)
    r = torch.sqrt((w.reshape(B, T, hop) ** 2).mean(-1) + 1.0e-12)
    gain = torch.clamp(e / r, 0.05, 20.0)
    gain_s = F.interpolate(gain.unsqueeze(1), scale_factor=float(hop), mode='linear').reshape(B, T * hop)
    out = w * gain_s
    if n > T * hop:
      out = torch.cat([out, y[:, T * hop:]], 1)
    return out

  @torch.jit.ignore
  def analyse(self, audio: torch.Tensor) -> torch.Tensor:
    """audio [B, n] -> bin magnitudes [B, K, n // hop] in this synth's units, frames centred on t*hop."""
    T = audio.shape[-1] // self._hop
    X = torch.stft(audio, self._n_fft, self._hop, window=self._window, center=True, pad_mode='constant',
                   return_complex=True)
    return X.abs()[:, :, :T] / self._wsum

  @torch.jit.ignore
  def aux_loss(self, target: torch.Tensor) -> torch.Tensor:
    """The magnitude loss: log-magnitude L1 + spectral convergence of the last predicted magnitudes against the
    target's STFT (target [B, 1, n] or [B, n])."""
    if self.mag_loss_weight == 0.0 and self.tex_loss_weight == 0.0:
      return torch.zeros((), device=target.device)                                # off (universal synth: the audio loss only)
    mag = self._last_mag
    tgt = self.analyse(target.reshape(-1, target.shape[-1]).float())
    T = min(mag.shape[-1], tgt.shape[-1])
    mag, tgt = mag[..., :T].float(), tgt[..., :T]
    eps = self._mag_eps
    w = self._mag_w
    log_l1 = ((torch.log(mag + eps) - torch.log(tgt + eps)).abs() * w).mean()
    # the denominator is floored at a -80 dB magnitude in every bin: a near-silent batch (mutes, quiet passages)
    # otherwise divides by ~0, and the spike drives the decoder into silence, where its sigmoid has no gradient left
    floor = 1.0e-4 * math.sqrt(float(tgt.numel()))
    if self._sc_whiten == 1:
      # each bin scaled by the target's RMS over the batch and frames, smoothed over +-8 bins (~third octaves up high)
      lvl = F.avg_pool1d(tgt.pow(2).mean(dim=(0, 2)).view(1, 1, -1), 17, 1, 8, count_include_pad=False).view(1, -1, 1)
      # bins 60 dB under the loudest count as if at that, and never under the -80 dB floor of the plain form: a muted
      # batch (RandomMute) has no level at all, and dividing by it sent the decoder to silence
      lvl = torch.clamp(torch.maximum(lvl, 1.0e-6 * lvl.amax()), min=1.0e-8)
      v = w.sqrt() / torch.sqrt(lvl)
      v = v / v.mean()                                                            # a level-less (muted) batch: the plain form
      sc = torch.linalg.norm((tgt - mag) * v) / torch.sqrt(torch.linalg.norm(tgt * v) ** 2 + floor ** 2)
    else:
      sc = torch.linalg.norm((tgt - mag) * w.sqrt()) / torch.sqrt(torch.linalg.norm(tgt * w.sqrt()) ** 2 + floor ** 2)
    loss = self.mag_loss_weight * (log_l1 + sc)
    if self.tex_loss_weight > 0.0:
      lp, lt = torch.log(mag + eps), torch.log(tgt + eps)
      loud = (tgt > 3.0e-3 * tgt.amax(dim=1, keepdim=True))[..., 1:].float()      # within 50 dB of the frame max
      n = loud.sum(-1).clamp(min=1.0)
      fp = ((lp[..., 1:] - lp[..., :-1]).abs() * loud).sum(-1) / n                # [B, K]
      ft = ((lt[..., 1:] - lt[..., :-1]).abs() * loud).sum(-1) / n
      has = (loud.sum(-1) > 0).float()
      loss = loss + self.tex_loss_weight * ((fp - ft).abs() * has * w[..., 0]).sum() / has.sum().clamp(min=1.0)
    return loss
