"""Steady lines above 2 kHz on the rendered audio. Spectrograms (2-8 kHz) show the heavy clips as a dense comb of thin
steady lines (tones and notches that never move) over the diffuse noise the original has there. Per 2 s segment: the
time-averaged log spectrum (2048-point, hop 256) minus its local mean (+-8 bins), over 2-8 kHz:

  comb   RMS of that residual, dB (diffuse noise averages out to ~0.5 dB; a static comb survives)
  lines  bins more than 3 dB above the local mean in the averaged spectrum, % of bins

Averaged over the segments of each passage.

  python experiments/tonal/combdepth.py               (the judged clips, p00-p03)
"""

import os
import sys

import numpy as np
import scipy.ndimage as nd
import scipy.signal as ss
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
R, S = os.path.join(HERE, "results"), os.path.join(ROOT, "experiments/stft/results")
CLIPS = [("airy", "orig", f"{S}/drone_sampled_stft_sharp2048/mags/{{}}_orig.wav"),
         ("airy", "ref", f"{R}/airy_ref/{{}}_recon.wav"), ("airy", "hi_orig", f"{R}/airy_hi_orig/{{}}_recon.wav"),
         ("airy", "top_orig", f"{R}/airy_top_orig/{{}}_recon.wav"), ("airy", "fine_orig", f"{R}/airy_fine_orig/{{}}_recon.wav"),
         ("heavy", "e213", f"{S}/drone_sampled_stft_sharp2048/final_t2/{{}}_recon.wav"),
         ("heavy", "eq", f"{R}/airy_eq/{{}}_recon.wav"), ("heavy", "lo_orig", f"{R}/airy_lo_orig/{{}}_recon.wav"),
         ("heavy", "mid_orig", f"{R}/airy_mid_orig/{{}}_recon.wav"), ("heavy", "env_orig", f"{R}/airy_env_orig/{{}}_recon.wav"),
         ("heavy", "noise", f"{R}/noisedetail_2000_t2/{{}}_recon.wav"), ("heavy", "shimmer3", f"{R}/shimmer_s3_w0.17/{{}}_recon.wav"),
         ("heavy", "madv1", f"{S}/drone_sampled_stft_sharp2048_madv1/t2/{{}}_recon.wav"),
         ("?", "e213_t8", f"{S}/drone_sampled_stft_sharp2048/final_t8/{{}}_recon.wav"),
         ("?", "e213_random", f"{S}/drone_sampled_stft_sharp2048/final_random/{{}}_recon.wav"),
         ("?", "fine_shift4", f"{R}/fine_shift4/{{}}_recon.wav")]


def comb(x, fs, lo=2000.0, hi=8000.0, seg_s=2.0):
  f, _, Z = ss.stft(x, fs, nperseg=2048, noverlap=2048 - 256)
  L = 10 * np.log10(np.abs(Z) ** 2 + 1e-14)
  k = (f >= lo) & (f < hi)
  n = int(seg_s * fs / 256)
  c, l = [], []
  for s in range(0, L.shape[1] - n + 1, n):
    m = L[:, s:s + n].mean(1)
    r = (m - nd.uniform_filter1d(m, 17, mode="nearest"))[k]
    c.append(np.sqrt((r ** 2).mean())); l.append(100 * (r > 3).mean())
  return float(np.mean(c)), float(np.mean(l))


def main():
  ps = ["p00", "p01", "p02", "p03"]
  print(f"{'comb dB / lines %':24s}" + "".join(f"{p:>14s}" for p in ps))
  res = {}
  for g, name, path in CLIPS:
    row = []
    for p in ps:
      if not os.path.exists(path.format(p)):
        row.append(" " * 14); continue
      x, fs = sf.read(path.format(p), dtype="float64")
      v = comb(x if x.ndim == 1 else x.mean(1), fs)
      res[(g, name, p)] = v
      row.append(f"{v[0]:7.2f} /{v[1]:4.1f}")
    print(f"{g:6s} {name:17s}" + "".join(row))
  for p in ["p00", "p02"]:
    a = [v[0] for (g, _, pp), v in res.items() if g == "airy" and pp == p]
    h = [v[0] for (g, _, pp), v in res.items() if g == "heavy" and pp == p]
    print(f"{p}: airy comb {min(a):.2f}-{max(a):.2f}, heavy {min(h):.2f}-{max(h):.2f} -> "
          + ("SEPARATES" if max(a) < min(h) else "overlaps"))


if __name__ == "__main__":
  main()
