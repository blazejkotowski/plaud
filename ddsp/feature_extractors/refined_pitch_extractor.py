import math

import numpy as np
import torch
import torch.nn.functional as F

from .base_extractor import BaseExtractor


class RefinedPitchExtractor(BaseExtractor):
  """f0 in units of the SineBankSynth grid: s = 1200 log2(f0 / f_lo) / step_cents (sinres, 2026-11-20). Voicing and a
  coarse f0 from librosa.pyin (0.1 semitone), refined by yin's parabolic interpolation wherever yin is within 60 cents
  of pyin (pyin alone quantises to 10 cents; pyin at 0.01 semitone calls real speech unvoiced). Unvoiced frames take
  the log-linear interpolation of their voiced neighbours. Not normalised: the template decoder needs the absolute
  position (the decoder scales the column for its MLPs)."""

  def __init__(self, f_lo: float = 30.0, step_cents: float = 10.0, fmin: float = 60.0, fmax: float = 1000.0,
               scale: float = 1.0, method: str = 'pyin', *args, **kwargs):
    super().__init__()
    self._f_lo, self._step, self._fmin, self._fmax = float(f_lo), float(step_cents), float(fmin), float(fmax)
    self._scale = float(scale)   # 1 = oscillator units (template decoder); 1 / n_osc = a plain control in [0, 1]
    self._method = str(method)   # 'pyin' (pyin voicing + yin refinement) or 'fast' (vectorised torch YIN, fast_yin.py)

  def _track(self, x: np.ndarray, fs: int) -> np.ndarray:
    if self._method == 'fast':
      from .fast_yin import fast_yin
      f, v, _ = fast_yin(torch.from_numpy(np.asarray(x, np.float64)), fs, fmin=self._fmin, fmax=self._fmax, thr=0.3)  # CPU: 486x real time
      f, v = f.cpu().numpy(), v.cpu().numpy()
      n = len(f); t = np.arange(n)
      good = v & np.isfinite(f)
      # octave errors: a voiced frame more than ~700 cents from the running median (15 voiced frames) of voiced log f0
      # is dropped (it would otherwise anchor the interpolation of its unvoiced neighbours)
      if good.sum() > 15:
        from scipy.ndimage import median_filter
        idx = np.where(good)[0]; lv = np.log(f[idx])
        med = median_filter(lv, size=15, mode='nearest')
        keep = np.abs(lv - med) < 0.4
        good = np.zeros(n, bool); good[idx[keep]] = True
      lf = np.interp(t, t[good], np.log(f[good])) if good.any() else np.full(n, math.log(150.0))
      return self._scale * 1200.0 * (lf / math.log(2.0) - math.log2(self._f_lo)) / self._step
    import librosa
    y = librosa.resample(x.astype(np.float64), orig_sr=fs, target_sr=16000)
    f0, vf, _ = librosa.pyin(y, fmin=self._fmin, fmax=self._fmax, sr=16000, frame_length=1024, hop_length=160)
    fy = librosa.yin(y, fmin=self._fmin, fmax=self._fmax, sr=16000, frame_length=1024, hop_length=160)
    n = min(len(f0), len(fy)); f0, fy, vf = f0[:n], fy[:n], vf[:n]
    ok = np.isfinite(f0) & (np.abs(1200 * np.log2(fy / np.where(np.isfinite(f0), f0, 1.0))) < 60)
    f = np.where(ok, fy, f0)
    good = np.isfinite(f) & vf
    t = np.arange(n)
    lf = np.interp(t, t[good], np.log(f[good])) if good.any() else np.full(n, math.log(150.0))
    return self._scale * 1200.0 * (lf / math.log(2.0) - math.log2(self._f_lo)) / self._step   # [n], 100 frames / s

  def _calculate(self, audio: torch.Tensor, fs: int) -> torch.Tensor:
    squeeze = audio.ndim == 1
    a = audio.unsqueeze(0) if squeeze else audio
    out = []
    for row in a.detach().cpu().numpy():
      # on the CPU, as LibrosaFeatureExtractor (the dataset concatenates the features before moving them; training sets
      # CUDA as the default device, so the device must be explicit)
      s = torch.tensor(self._track(row, fs), dtype=torch.float32, device='cpu')
      out.append(F.interpolate(s.view(1, 1, -1), size=row.shape[-1], mode='linear', align_corners=False).view(-1, 1))
    res = torch.stack(out)
    return res[0] if squeeze else res
