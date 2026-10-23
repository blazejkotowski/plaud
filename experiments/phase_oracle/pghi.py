"""STFT magnitude -> audio with phase from the magnitude alone: real-time phase gradient heap integration (RTPGHI,
Prusa & Holighaus 2017, "Phase vocoder done right"), plus random phase for comparison (what noise bands do).

The phase is referenced to each frame's centre, so for a Gaussian window exp(-pi t^2 / lam)
  dphi/dt     = (1/lam) ds/dw + 2 pi w      (rad per sample)
  dphi/dw     = -lam ds/dt                  (rad per cycle/sample)
with s = log|X|, t in samples, w in cycles per sample; a Hann window of length N is treated as a Gaussian with
lam = 0.25645 N^2. Each frame is integrated from the previous one's phases and from its own neighbouring bins, the
loudest first; lookahead 0 (backward time difference, streams frame by frame) or 1 (centred, one hop more latency).
"""

import heapq

import numpy as np


def stft(x, n_fft, hop):
  w = np.hanning(n_fft + 1)[:-1]
  xp = np.pad(x, (n_fft // 2, n_fft // 2 + hop))
  n = (len(x) + hop - 1) // hop + 1
  fr = np.stack([xp[i * hop:i * hop + n_fft] * w for i in range(n)])
  return np.fft.rfft(np.fft.ifftshift(fr, axes=1), axis=1)                    # [frames, bins], phase at frame centre


def istft(X, n_fft, hop, length):
  w = np.hanning(n_fft + 1)[:-1]
  fr = np.fft.fftshift(np.fft.irfft(X, n=n_fft, axis=1), axes=1) * w
  y = np.zeros((len(X) - 1) * hop + n_fft); ws = np.zeros_like(y)
  for i, f in enumerate(fr):
    y[i * hop:i * hop + n_fft] += f; ws[i * hop:i * hop + n_fft] += w * w
  y = y / np.maximum(ws, 1e-8)
  return y[n_fft // 2:n_fft // 2 + length]


def rtpghi(mag, n_fft, hop, lookahead=1, tol=1e-5, seed=0):
  rng = np.random.default_rng(seed)
  T, K = mag.shape
  lam = 0.25645 * n_fft ** 2
  s = np.log(mag + 1e-12)
  k = np.arange(K)
  ds_w = np.zeros_like(s)
  ds_w[:, 1:-1] = (s[:, 2:] - s[:, :-2]) * n_fft / 2                          # per cycle/sample
  dt = ds_w / lam + 2 * np.pi * k / n_fft                                       # dphi/dt, rad per sample
  ds_t = np.zeros_like(s)
  if lookahead:
    ds_t[1:-1] = (s[2:] - s[:-2]) / (2 * hop); ds_t[-1] = (s[-1] - s[-2]) / hop
  else:
    ds_t[1:] = (s[1:] - s[:-1]) / hop
  dw = -lam * ds_t                                                              # dphi/dw, rad per cycle/sample
  phi = np.zeros((T, K))
  prev_ok = np.zeros(K, bool)
  for n in range(T):
    m = mag[n]
    big = m > tol * max(m.max(), mag[n - 1].max() if n else 0.0, 1e-12)
    todo = big.copy()
    p = rng.uniform(-np.pi, np.pi, K)
    heap = [(-s[n - 1, j], 0, j) for j in np.flatnonzero(prev_ok)] if n else []
    heapq.heapify(heap)
    while todo.any():
      if not heap:
        j = int(np.argmax(np.where(todo, m, -1.0)))
        p[j] = phi[n - 1, j] + hop * (dt[n - 1, j] + dt[n, j]) / 2 if n else 0.0
        todo[j] = False
        heapq.heappush(heap, (-s[n, j], 1, j))
        continue
      _, cur, j = heapq.heappop(heap)
      if not cur:
        if todo[j]:
          p[j] = phi[n - 1, j] + hop * (dt[n - 1, j] + dt[n, j]) / 2
          todo[j] = False
          heapq.heappush(heap, (-s[n, j], 1, j))
      else:
        for jj, sg in ((j + 1, 1.0), (j - 1, -1.0)):
          if 0 <= jj < K and todo[jj]:
            p[jj] = p[j] + sg * (dw[n, j] + dw[n, jj]) / (2 * n_fft)
            todo[jj] = False
            heapq.heappush(heap, (-s[n, jj], 1, jj))
    phi[n] = p
    prev_ok = big
  return phi


def resynth(mag, n_fft, hop, length, phase="pghi", lookahead=1, scramble=0.0, seed=0):
  """phase: 'pghi' or 'random'; scramble in [0, 1] adds that share of a random phase on top (the coherence knob)."""
  rng = np.random.default_rng(seed + 1)
  if phase == "random":
    phi = rng.uniform(-np.pi, np.pi, mag.shape)
  else:
    phi = rtpghi(mag, n_fft, hop, lookahead=lookahead, seed=seed)
    if scramble > 0:
      phi = phi + scramble * rng.uniform(-np.pi, np.pi, mag.shape)
  return istft(mag * np.exp(1j * phi), n_fft, hop, length)


def warp(mag, ratio):
  """Move every frequency by `ratio` (0.75 = down a fourth), interpolating the magnitudes along the bins."""
  K = mag.shape[1]
  src = np.arange(K) / ratio
  return np.stack([np.interp(src, np.arange(K), f, right=0.0) for f in mag])
