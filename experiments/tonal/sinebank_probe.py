"""Reproduction of what a sine-bank synth could do with the decoder's inputs (after the resolution ladder: "maybe a bit
better, not fully"; partial_motion.py: averaging at 8192 leaves the partials resolved but static, while the original's
dense partials keep moving, much of it beating between close neighbours). Per passage:

  partials   peaks of the 65536-point time-mean spectrum over 30-6000 Hz, within 60 dB of the loudest and 8 dB over the
             local median, frequency by parabolic interpolation
  amplitudes complex demodulation of the original at each partial (Hann 65536 = 1.37 s, first null 1.46 Hz), at hop 256
  residual   the original minus the partials resynthesised with their true complex amplitudes (noise and the rest)

The reproduction keeps the partial frequencies but replaces each amplitude by its mean over the K frames with the
nearest decoder inputs (as condmean_probe.py) with a fixed random phase per partial, so any beating comes from the
frequencies alone; the residual is the 2048 conditional mean rendered with hybrid phase (as the earlier reproduction).
oracle = the partials with their true amplitudes and phases + the true residual (= the original, a transparency check).

  python experiments/tonal/sinebank_probe.py [K]
"""

import os
import sys

import librosa
import numpy as np
import scipy.signal as ss
import soundfile as sf
import torch
from omegaconf import OmegaConf
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from ddsp import DDSP  # noqa: E402
from ddsp.interfaces import build_control_space  # noqa: E402
from ddsp.synths.stft_synth import StftSynth  # noqa: E402

RUN = "drone_sampled_stft_sharp2048"
MAGS = os.path.join(ROOT, f"experiments/stft/results/{RUN}/mags")
L, HOP = 65536, 256


def find_partials(x, fs):
  f, _, Z = ss.stft(x, fs, nperseg=L, noverlap=L - L // 8)
  P = 10 * np.log10((np.abs(Z) ** 2).mean(1) + 1e-30)
  med = ss.medfilt(P, 401)
  k = np.where((f > 30) & (f < 6000))[0]
  pk = [i for i in k if P[i] > P[i - 1] and P[i] >= P[i + 1] and P[i] > med[i] + 8]
  pk = [i for i in pk if P[i] > P[pk].max() - 60]
  out = []
  for i in pk:
    a, b, c = P[i - 1], P[i], P[i + 1]
    d = 0.5 * (a - c) / (a - 2 * b + c)
    out.append((i + d) * fs / L)
  return np.array(out)


def demod(x, fs, freqs):
  """complex amplitude per partial at hop HOP: c_k(t) = (x e^{-j w t}) * hann / sum(hann); a sine of amplitude a gives a/2."""
  n = len(x)
  t = np.arange(n) / fs
  w = np.hanning(L); w /= w.sum()
  W = np.fft.rfft(w, n + L)
  frames = np.arange(0, n, HOP)
  C = np.zeros((len(freqs), len(frames)), dtype=complex)
  for j, fk in enumerate(freqs):
    z = x * np.exp(-2j * np.pi * fk * t)
    zr = np.fft.irfft(np.fft.rfft(z.real, n + L) * W, n + L)[L // 2:L // 2 + n]
    zi = np.fft.irfft(np.fft.rfft(z.imag, n + L) * W, n + L)[L // 2:L // 2 + n]
    C[j] = (zr + 1j * zi)[frames]
  return C, frames


def synth(C, freqs, fs, n, frames):
  t = np.arange(n) / fs
  y = np.zeros(n)
  for j, fk in enumerate(freqs):
    c = np.interp(np.arange(n), frames, C[j].real) + 1j * np.interp(np.arange(n), frames, C[j].imag)
    y += 2 * np.real(c * np.exp(2j * np.pi * fk * t))
  return y


def main():
  K = int(sys.argv[1]) if len(sys.argv) > 1 else 32
  cfg = OmegaConf.load(os.path.join(ROOT, f"configs/research_stft/{RUN}.yaml"))
  model = DDSP.load_from_checkpoint(os.path.join(ROOT, f"training/research/synth/stft_{RUN}/last-v1.ckpt"),
                                    control_space=build_control_space(cfg.model.control_space), map_location="cpu",
                                    weights_only=False, device="cpu").eval()
  syn = StftSynth(n_fft=2048, phase="hybrid", tonal_db=2.0, median_gain=1.1, device="cpu")
  rng = np.random.default_rng(0)
  out, orc = os.path.join(HERE, "results", f"sinebank_k{K}"), os.path.join(HERE, "results", "sinebank_oracle")
  os.makedirs(out, exist_ok=True); os.makedirs(orc, exist_ok=True)
  for p in ["p00", "p01", "p02", "p03"]:
    x, fs = sf.read(os.path.join(MAGS, f"{p}_orig.wav"), dtype="float64")
    x = x if x.ndim == 1 else x.mean(1)
    n = len(x)
    freqs = find_partials(x, fs)
    C, frames = demod(x, fs, freqs)
    part = synth(C, freqs, fs, n, frames)
    res = x - part
    # the decoder's inputs per frame (hop 256), as condmean_probe.py
    rms = librosa.feature.rms(y=x.astype(np.float32), frame_length=1024, hop_length=HOP)[0]
    cen = librosa.feature.spectral_centroid(y=x.astype(np.float32), sr=fs, n_fft=1024, hop_length=HOP)[0]
    with torch.no_grad():
      mu = model.encoder(torch.from_numpy(x.astype(np.float32))[None])[0][0].numpy()
    T = min(len(frames), len(rms), len(cen), mu.shape[0])
    Fz = np.column_stack([np.log(rms[:T] + 1e-6), cen[:T], mu[:T]])
    Fz = (Fz - Fz.mean(0)) / (Fz.std(0) + 1e-9)
    _, idx = cKDTree(Fz).query(Fz, k=K)
    A = np.abs(C[:, :T])[:, idx].mean(2)                                            # mean amplitude over neighbours
    A = np.concatenate([A, np.repeat(A[:, -1:], len(frames) - T, 1)], 1)
    Cr = A * np.exp(1j * rng.uniform(0, 2 * np.pi, (len(freqs), 1)))
    part_r = synth(Cr, freqs, fs, n, frames)
    # the residual's conditional mean, rendered as the earlier reproduction
    R = syn.analyse(torch.from_numpy(res.astype(np.float32))[None])[0].numpy() ** 2
    Tr = min(R.shape[1], T)
    _, idx2 = cKDTree(Fz[:Tr]).query(Fz[:Tr], k=K)
    mr = np.sqrt(R[:, idx2].mean(2))
    torch.manual_seed(0)
    with torch.no_grad():
      res_r = syn(torch.from_numpy(mr).float()[None])[0, 0].numpy().astype(np.float64)
    y = part_r + np.pad(res_r, (0, max(0, n - len(res_r))))[:n]
    for d, v in [(out, y), (orc, part + res)]:
      sf.write(os.path.join(d, f"{p}_orig.wav"), x, fs, subtype="PCM_16")
      sf.write(os.path.join(d, f"{p}_recon.wav"), np.clip(v, -1, 1), fs, subtype="PCM_16")
    e = lambda a: float(np.mean(a ** 2))
    print(f"{p}: {len(freqs)} partials, they carry {100 * (1 - e(res) / e(x)):.0f}% of the energy; "
          f"closest pair {np.diff(np.sort(freqs)).min():.2f} Hz", flush=True)


if __name__ == "__main__":
  main()
