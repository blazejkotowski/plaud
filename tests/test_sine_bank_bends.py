"""SineBankSynth / StftSynth bends: roll and warp by index within the bend range, Shape and harmonise masked by it.

check_synths(sine_bank, stft) runs the level / bin checks on any pair of synths, the exported models' included
(experiments/factory_univ/bend_check.py)."""
import math

import numpy as np
import torch

from ddsp.synths.sine_bank_synth import SineBankSynth
from ddsp.synths.stft_synth import StftSynth, bend_in_range, range_mask_frames

FS = 48000
HOP = 256


def make(streaming=False):
  sb = SineBankSynth(fs=FS, resampling_factor=HOP, streaming=streaming, device='cpu').eval()
  st = StftSynth(n_fft=1024, phase='hybrid', fs=FS, resampling_factor=HOP, streaming=streaming, device='cpu').eval()
  return sb, st


def levels(sb, x, roll=0.0, warp=0.0, stretch=0.0, lo=0.0, hi=24000.0, harm=0.0, notes=0):
  """The bent levels of x [1, K, T], as forward computes them (offline: a still range)."""
  ra, rb = sb.bend_range(lo, hi)
  K = x.shape[1]
  m = torch.ones(0, 0)
  if not (ra == 0 and rb == K):
    m = range_mask_frames(K, ra, rb, ra, rb, 6, x.shape[2], x.device)
  return sb.bend_levels(x, roll, stretch, warp, harm, notes, 0.0, None, ra, rb, m)


def spike(K, idx, T=2):
  x = torch.zeros(1, K, T)
  for i in idx:
    x[0, i] = 1.0
  return x


def check_synths(sb, st):
  """The roll / warp / range checks on the levels and bins of a SineBankSynth and an StftSynth (n_fft 1024).
  Returns a list of (name, ok, detail)."""
  out = []
  K = int(sb._K)                                                   # (also on a scripted synth)
  assert K == 918
  # whole bank: oscillator 100, roll 0.5 -> 559, roll 0.9 -> 8 (8.2), level sum kept
  x = spike(K, [100])
  y = levels(sb, x, roll=0.5)[0, :, 0]
  out.append(('roll 0.5 whole: 100 -> 559', bool(abs(float(y[559]) - 1.0) < 1e-6 and abs(float(y.sum()) - 1.0) < 1e-6),
              f'y[559]={float(y[559]):.4f} sum={float(y.sum()):.6f}'))
  y = levels(sb, x, roll=0.9)[0, :, 0]
  out.append(('roll 0.9 whole: 100 -> 8', bool(int(torch.argmax(y)) == 8 and abs(float(y.sum()) - 1.0) < 1e-5
                                              and abs(float(y[8]) - 0.8) < 1e-3 and abs(float(y[9]) - 0.2) < 1e-3),
              f'y[8]={float(y[8]):.4f} y[9]={float(y[9]):.4f} sum={float(y.sum()):.6f}'))
  # range 200 Hz - 2 kHz: oscillators 329..727 (K' = 399)
  ra, rb = sb.bend_range(200.0, 2000.0)
  out.append(('range 200-2000 = 329..727', (ra, rb) == (329, 728), f'{ra}..{rb - 1}'))
  x = spike(K, [50, 400, 800])
  y = levels(sb, x, roll=0.5, lo=200.0, hi=2000.0)[0, :, 0]
  ok = (abs(float(y[50]) - 1) < 1e-6 and abs(float(y[800]) - 1) < 1e-6 and abs(float(y[599]) - 0.5) < 1e-5
        and abs(float(y[600]) - 0.5) < 1e-5 and abs(float(y.sum()) - 3.0) < 1e-5)
  out.append(('roll 0.5 range: 50, 800 stay; 400 -> 599.5', bool(ok),
              f'y[599]={float(y[599]):.4f} y[600]={float(y[600]):.4f}'))
  y = levels(sb, x, roll=0.9, lo=200.0, hi=2000.0)[0, :, 0]
  ok = abs(float(y[360]) - 0.9) < 1e-3 and abs(float(y[361]) - 0.1) < 1e-3 and float(y[50]) == 1.0 and float(y[800]) == 1.0
  out.append(('roll 0.9 range: 400 -> 360.1', bool(ok), f'y[360]={float(y[360]):.4f} y[361]={float(y[361]):.4f}'))
  # noise bins: range = bins 5..42; bin 20 -> 39 at roll 0.5
  ba, bb = st.bend_range(200.0, 2000.0)
  xb = spike(int(st._K), [3, 20, 100])
  yb = st.bend_mags(xb, 0.5, 0.0, 0.0, 200.0, 2000.0)[0, :, 0]
  ok = (ba, bb) == (5, 43) and abs(float(yb[39]) - 1) < 1e-6 and float(yb[3]) == 1.0 and float(yb[100]) == 1.0
  out.append(('noise roll 0.5 range: bins 5..42, 20 -> 39', bool(ok), f'bins {ba}..{bb - 1}, y[39]={float(yb[39]):.4f}'))
  # warp in range: edges stay, order kept, warp 0 = no change
  x = torch.zeros(1, K, 1)
  x[0, :, 0] = torch.arange(K, dtype=torch.float32)              # each level = its own index: the map itself
  ok = True
  det = []
  for w in (-2.0, -1.0, -0.3, 0.3, 1.0, 2.0):
    y = levels(sb, x, warp=w, lo=200.0, hi=2000.0)[0, :, 0]
    edges = abs(float(y[329]) - 329) < 1e-3 and abs(float(y[727]) - 727) < 1e-3
    mono = bool((y[329:728][1:] - y[329:728][:-1] >= -1e-4).all())
    outside = torch.equal(y[:329], x[0, :329, 0]) and torch.equal(y[728:], x[0, 728:, 0])
    ok = ok and edges and mono and outside
    det.append(f'{w:+.1f}: mid {float(y[528]):.1f}')
  y0 = levels(sb, x, warp=0.0, lo=200.0, hi=2000.0)
  ok = ok and torch.equal(y0, x)
  out.append(('warp range: edges 329 / 727 fixed, monotonic, outside unchanged, warp 0 = identity', bool(ok), ', '.join(det)))
  # noise warp in range: edges fixed
  xb = torch.zeros(1, int(st._K), 1)
  xb[0, :, 0] = torch.arange(int(st._K), dtype=torch.float32)
  yb = st.bend_mags(xb, 0.0, 0.0, 1.0, 200.0, 2000.0)[0, :, 0]
  ok = abs(float(yb[5]) - 5) < 1e-4 and abs(float(yb[42]) - 42) < 1e-4 and bool((yb[5:43][1:] - yb[5:43][:-1] >= 0).all())
  out.append(('noise warp range: bins 5 / 42 fixed, monotonic', bool(ok), f'bin 20 reads {float(yb[20]):.2f}'))
  # harmonise in range: outside unchanged
  g = torch.Generator().manual_seed(0)
  x = torch.rand(1, K, 4, generator=g) * 0.01
  y = levels(sb, x, lo=200.0, hi=2000.0, harm=1.0, notes=0b000010010001)
  ok = torch.equal(y[:, :329], x[:, :329]) and torch.equal(y[:, 728:], x[:, 728:]) and not torch.allclose(y[:, 340:700], x[:, 340:700])
  out.append(('harmonise range: outside unchanged, inside harmonised', bool(ok), ''))
  return out


def amp_at(y, f, fs=FS):
  """Amplitude of the sinusoid at f Hz in y (Hann-windowed projection)."""
  n = y.shape[-1]
  w = np.hanning(n)
  t = np.arange(n) / fs
  return 2.0 * abs(np.sum(y * w * np.exp(-2j * np.pi * f * t))) / w.sum()


def render(sb, x, **kw):
  torch.manual_seed(0)
  return sb(x, **kw)[0, 0].detach().numpy()


def test_level_checks():
  sb, st = make()
  for name, ok, det in check_synths(sb, st):
    assert ok, f'{name}: {det}'


def test_bend_in_range_small():
  x = torch.rand(1, 10, 3)
  assert torch.equal(bend_in_range(x, 4, 5, 0.5, 1.0), x)          # one component in range: nothing moves
  assert torch.equal(bend_in_range(x, 4, 4, 0.5, 1.0), x)


def test_shape_in_range():
  """Shape 0.8, range 200 Hz - 2 kHz: outside as unshaped, inside as the whole-bank Shape, each oscillator's level kept."""
  sb, _ = make()
  K = sb.n_params
  T = 200
  x = torch.zeros(1, K, T)
  x[0, [50, 800]] = 0.1
  x_in = torch.zeros(1, K, T)
  x_in[0, 400] = 0.1
  y = render(sb, x + x_in, waveshaping_factor=0.8, bend_range_lo=200.0, bend_range_hi=2000.0)
  ref = render(sb, x) + render(sb, x_in, waveshaping_factor=0.8)
  assert np.abs(y - ref).max() < 1e-5 * np.abs(ref).max() + 1e-7
  # an oscillator on the ramp (mask 3/6): its level is the plain one's
  xe = torch.zeros(1, K, T)
  xe[0, 331] = 0.1
  ye = render(sb, xe, waveshaping_factor=0.8, bend_range_lo=200.0, bend_range_hi=2000.0)
  y0 = render(sb, xe)
  assert abs(np.sqrt((ye ** 2).mean()) / np.sqrt((y0 ** 2).mean()) - 1.0) < 0.01
  f = float(sb._freqs[331])
  assert amp_at(ye, 3 * f) > 0.1 * amp_at(ye, f)                     # partly shaped
  # empty range: the plain bank
  y = render(sb, x + x_in, waveshaping_factor=0.8, bend_range_lo=7000.0, bend_range_hi=8000.0)
  assert np.array_equal(y, render(sb, x + x_in))


def test_default_range_bit_exact():
  """The default range takes the code paths without a range: shape and harmonise unchanged (bit for bit, checked
  against the pre-range code in the journal's run; here: an explicit whole range equals the default)."""
  sb, _ = make()
  g = torch.Generator().manual_seed(1)
  x = torch.rand(1, sb.n_params, 20, generator=g) ** 4 * 0.02
  for kw in (dict(), dict(waveshaping_factor=0.6), dict(harmonise_amount=0.8, harmonise_notes=145)):
    a = render(sb, x, **kw)
    b = render(sb, x, bend_range_lo=0.0, bend_range_hi=24000.0, **kw)
    c = render(sb, x, bend_range_lo=10.0, bend_range_hi=7000.0, **kw)   # beyond the bank's ends: the whole bank
    assert np.array_equal(a, b) and np.array_equal(a, c)


def stream(sb, x, buf_frames=2, **sweeps):
  """Stream x [1, K, T] in calls of buf_frames frames; sweeps: name -> function of the call's position 0..1."""
  sb._streaming = True
  T = x.shape[2]
  ys = []
  n = T // buf_frames
  for i in range(n):
    kw = {k: f(i / max(n - 1, 1)) for k, f in sweeps.items()}
    ys.append(sb(x[:, :, i * buf_frames:(i + 1) * buf_frames], **kw)[0, 0])
  return torch.cat(ys).detach().numpy()


def click_level(y, f_min=14000.0, n=256):
  """The loudest 5 ms block's energy above f_min (Hann blocks, half overlap) over the mean block energy: a click is
  broadband, while every level below puts nothing up there (oscillators under 1.3 kHz, 9th harmonic under 12 kHz)."""
  w = np.hanning(n)
  blocks = np.lib.stride_tricks.sliding_window_view(y, n)[::n // 2] * w
  P = np.abs(np.fft.rfft(blocks, axis=1)) ** 2
  hf = P[:, np.fft.rfftfreq(n, 1.0 / FS) >= f_min].sum(1)
  return float(hf.max() / (P.sum(1).mean() + 1e-20))


def stream_levels(K, T):
  """Slowly moving levels on 8 oscillators spread over 100 Hz - 1.3 kHz (sparse, so a jump would stand out)."""
  idx = [209, 260, 330, 390, 450, 500, 560, 640]
  t = torch.arange(T, dtype=torch.float32) / T
  x = torch.zeros(1, K, T)
  for j, k in enumerate(idx):
    x[0, k] = 0.05 * (0.6 + 0.4 * torch.sin(2 * math.pi * (t * (1 + j % 3) + j / 7.0)))
  return x


def const(v):
  return lambda u: v


def streamed_sweeps(seconds=10.0, synth=None):
  """The three 10 s streamed sweeps (roll 0 -> 1, warp -2 -> 2, an edge 100 Hz -> 3 kHz at Shape 0.8), buffer 512:
  finiteness, and the click level (click_level) of the sweep and the largest of static renders at its settings.
  synth: a function giving a fresh SineBankSynth (default: make). Returns (name, finite, click, static click)."""
  synth = synth if synth is not None else (lambda: make()[0])
  K = int(synth()._K)
  T = int(seconds * FS / HOP)
  x = stream_levels(K, T)
  res = []
  for name, key, f, extra, statics in (
      ('roll 0 -> 1', 'spectral_roll', lambda u: u, {}, [0.0, 0.25, 0.5, 0.75, 1.0]),
      ('warp -2 -> 2', 'spectral_warp', lambda u: -2.0 + 4.0 * u, {}, [-2.0, -1.0, 0.0, 1.0, 2.0]),
      ('edge 100 Hz -> 3 kHz, Shape 0.8', 'bend_range_lo', lambda u: 100.0 + 2900.0 * u,
       {'waveshaping_factor': 0.8}, [100.0, 1000.0, 3000.0])):
    sweeps = {key: f}
    sweeps.update({k: const(v) for k, v in extra.items()})
    y = stream(synth(), x, **sweeps)
    ref = 0.0
    for v in statics:
      kw = dict(extra)
      kw[key] = v
      ref = max(ref, click_level(stream(synth(), x, **{k: const(vv) for k, vv in kw.items()})))
    res.append((name, bool(np.isfinite(y).all()), click_level(y), ref))
  return res


def test_streamed_sweeps():
  for name, finite, click, ref in streamed_sweeps():
    assert finite, name
    # roll / warp sweeps only change which levels are read each call: ~1e-7 (-69 dB); the edge drag without its ramps
    # across frames reaches 1.4e-4 (checked by hand), with them it stays at the static renders' level (~2e-10)
    assert click < 3.0 * ref + 1e-5, f'{name}: click level {click:.2e} (static {ref:.2e})'
