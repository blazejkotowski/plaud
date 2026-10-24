"""Perceptual probes for the 2048 drone's "phasy" artefact: the original with one candidate fault added at a time, for
the user to match against the model's render. Each probe dir holds pNN_orig.wav (the model's render, the reference
the user listens to) and pNN_recon.wav (the probe), so make_bench.py can build the page.

  control  the original, unchanged
  phase    the original's magnitudes through StftSynth's phase rebuild (2048, hybrid, 2 dB): is it the phase rebuild?
  mags     the decoder's magnitudes with the original's phase: is it the magnitudes?
  drift    every partial's frequency off by a slow random offset (~0.3 s, 9 Hz RMS): chorus-like
  warble   the same, fast (~15 ms, 8 Hz RMS)
  vert     each bin's phase offset by a constant random angle: the textbook phase-vocoder phasiness (each bin keeps its
           frequency, the bins of one partial lose their relation)
  flanger  the original mixed 50/50 with a copy delayed 1-4 ms, swept at 0.25 Hz: comb filtering

  python experiments/tonal/probes.py          (needs eval_passages --dump-mag in .../drone_sampled_stft_sharp2048/mags)
"""

import os
import sys

import numpy as np
import scipy.ndimage as nd
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from ddsp.synths.stft_synth import StftSynth  # noqa: E402

RES = os.path.join(ROOT, "experiments/stft/results/drone_sampled_stft_sharp2048")
REF, MAGS = os.path.join(RES, "final_t2"), os.path.join(RES, "mags")
OUT = os.path.join(HERE, "results", "probes")
PASSAGES = ["p00", "p02"]
N, HOP = 2048, 256


def stft(x):
  return torch.stft(torch.from_numpy(x)[None], N, HOP, window=torch.hann_window(N), center=True, return_complex=True)[0]


def istft(X, n):
  return torch.istft(X[None], N, HOP, window=torch.hann_window(N), center=True, length=n)[0].numpy()


def freq_offset(X, rms_hz, t_corr_frames, rng, fs):
  """Shift each partial's frequency by a smooth random offset: integrate it into the phase. Smoothed over 3 bins so
  the bins of one partial move together."""
  K, T = X.shape
  d = nd.gaussian_filter(rng.standard_normal((K, T)), (1.5, t_corr_frames))
  d *= rms_hz / d.std()
  phi = np.cumsum(2 * np.pi * d * HOP / fs, axis=1)
  return X * torch.from_numpy(np.exp(1j * phi)).to(X.dtype)


def main():
  rng = np.random.default_rng(0)
  syn = StftSynth(n_fft=N, phase="hybrid", median_gain=1.1, tonal_db=2.0, device="cpu")
  for p in PASSAGES:
    x, fs = sf.read(os.path.join(REF, f"{p}_orig.wav"), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    ref, _ = sf.read(os.path.join(REF, f"{p}_recon.wav"), dtype="float32")
    n = len(x)
    X = stft(x)
    probes = {"control": x}
    torch.manual_seed(0)
    with torch.no_grad():
      probes["phase"] = syn(syn.analyse(torch.from_numpy(x)[None]))[0, 0].numpy()[:n]
    m = torch.from_numpy(np.load(os.path.join(MAGS, f"{p}_mag.npy")).reshape(N // 2 + 1, -1)) * syn._wsum
    T = min(m.shape[1], X.shape[1])
    Xm = torch.zeros_like(X)
    Xm[:, :T] = torch.polar(m[:, :T].float(), X[:, :T].angle())
    probes["mags"] = istft(Xm, n)
    probes["drift"] = istft(freq_offset(X, 9.0, 0.3 * fs / HOP, rng, fs), n)
    probes["warble"] = istft(freq_offset(X, 8.0, 0.015 * fs / HOP, rng, fs), n)
    probes["vert"] = istft(X * torch.from_numpy(np.exp(1j * rng.uniform(-np.pi, np.pi, (X.shape[0], 1)))).to(X.dtype), n)
    t = np.arange(n) / fs
    delay = (2.5e-3 + 1.5e-3 * np.sin(2 * np.pi * 0.25 * t)) * fs
    probes["flanger"] = 0.5 * x + 0.5 * np.interp(np.arange(n) - delay, np.arange(n), x)
    rms = lambda a: np.sqrt(np.mean(a ** 2)) + 1e-12
    for name, y in probes.items():
      d = os.path.join(OUT, name)
      os.makedirs(d, exist_ok=True)
      y = y[:n] * rms(x) / rms(y[:n])
      sf.write(os.path.join(d, f"{p}_orig.wav"), ref[:n], fs, subtype="PCM_16")
      sf.write(os.path.join(d, f"{p}_recon.wav"), np.clip(y, -1, 1), fs, subtype="PCM_16")
    print(p, "->", ", ".join(probes))


if __name__ == "__main__":
  main()
