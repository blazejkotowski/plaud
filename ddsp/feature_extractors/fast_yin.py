import math

import torch
import torch.nn.functional as F


def fast_yin(x: torch.Tensor, fs: int, fmin: float = 60.0, fmax: float = 1000.0, frame: int = 1024, hop: int = 160,
             sr: int = 16000, thr: float = 0.15, chunk: int = 20000):
  """Vectorised YIN (de Cheveigne & Kawahara 2002) in torch (sinres, 2026-11-20): x [n] at fs -> f0 Hz [T] (100 frames
  per second at the defaults), voiced [T], aperiodicity [T]. Resampled to sr; difference function via FFT; cumulative
  mean normalisation; the first lag under thr after the minimum search window (else the global minimum, unvoiced);
  parabolic interpolation of the lag. One pass, on whatever device x is."""
  if fs != sr:
    x = torch.from_numpy(__import__('librosa').resample(x.detach().cpu().double().numpy(), orig_sr=fs, target_sr=sr)).to(x.device)
  x = x.double()
  tmin, tmax = int(sr / fmax), min(int(sr / fmin), frame // 2 - 1)
  pad = F.pad(x[None, None], (frame // 2, frame // 2), mode='reflect')[0, 0]
  fr = pad.unfold(0, frame, hop)                                                  # [T, frame]
  f0s, vs, aps = [], [], []
  W = frame // 2
  for c in range(0, fr.shape[0], chunk):
    a = fr[c:c + chunk]
    # difference d(tau) = sum_{j<W} (a_j - a_{j+tau})^2 via energies and the cross-correlation (FFT)
    nfft = 2 ** int(math.ceil(math.log2(frame + W)))
    A = torch.fft.rfft(a, nfft); B = torch.fft.rfft(a[:, :W], nfft)
    r = torch.fft.irfft(A * B.conj(), nfft)[:, :W]                                 # r(tau) = sum_j a_j a_{j+tau}
    e = torch.cumsum(F.pad(a * a, (1, 0)), 1)
    tau = torch.arange(W, device=a.device)
    e0 = e[:, W] - e[:, 0]
    et = e[:, tau + W] - e[:, tau]
    d = e0[:, None] + et - 2 * r                                                   # [T, W]
    d[:, 0] = 0
    cm = d[:, 1:] * torch.arange(1, W, device=a.device, dtype=d.dtype) / torch.cumsum(d[:, 1:], 1).clamp_min(1e-12)
    cm = F.pad(cm, (1, 0), value=1.0)                                              # cmndf, [T, W]
    seg = cm[:, tmin:tmax + 1]
    below = seg < thr
    # first local minimum under the threshold: first index under thr, then walk to the local minimum after it
    first = torch.where(below.any(1), below.float().argmax(1), seg.argmin(1))
    idx = first.clone()
    for _ in range(int(sr / fmin)):                                                # descend to the local minimum
      nxt = torch.clamp(idx + 1, max=seg.shape[1] - 1)
      better = seg.gather(1, nxt[:, None])[:, 0] < seg.gather(1, idx[:, None])[:, 0]
      if not bool(better.any()):
        break
      idx = torch.where(better, nxt, idx)
    t0 = idx + tmin
    tl = torch.clamp(t0 - 1, min=1); tr = torch.clamp(t0 + 1, max=W - 1)
    yl, y0, yr = cm.gather(1, tl[:, None])[:, 0], cm.gather(1, t0[:, None])[:, 0], cm.gather(1, tr[:, None])[:, 0]
    den = yl - 2 * y0 + yr
    dl = torch.where(den.abs() > 1e-12, 0.5 * (yl - yr) / den, torch.zeros_like(den)).clamp(-1, 1)
    f0s.append(sr / (t0.double() + dl)); aps.append(y0); vs.append(below.any(1) & (y0 < thr))
  return torch.cat(f0s), torch.cat(vs), torch.cat(aps)
