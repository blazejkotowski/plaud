"""Playback probe for the "heavy synthetic block": above 2 kHz the user hears the original's fine detail as the fix
(airy_probe2.py fine_orig). The decoder plays each noise-like bin as a smooth, frozen magnitude with a fresh random
phase every frame (frame-to-frame correlation of the detail 0.99 vs the original's 0.83, finestats.py), an inconsistent
STFT. Here the bins that hybrid phase would randomise, above LO Hz, take the complex STFT of real white noise instead
(unit RMS per bin, times the decoder's magnitude and median_gain): a consistent noise realisation with the original's
kind of detail. Tonal peaks and onsets keep their phase; e213 dumped mags, hybrid at TONAL_DB.

  python experiments/tonal/noise_detail.py [LO_HZ] [TONAL_DB]
"""

import math
import os
import sys

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from ddsp.synths.stft_synth import StftSynth  # noqa: E402

MAGS = os.path.join(ROOT, "experiments/stft/results/drone_sampled_stft_sharp2048/mags")


def render(syn, mag, lo_hz, gen):
  B, K, T = mag.shape
  N, hop = syn._n_fft, syn._hop
  phi, gain = syn._phase(mag, torch.full((B, K), math.log(1.0e-9)), torch.zeros(B, K), torch.zeros(0, 0, 0))
  X = torch.polar(mag * gain * syn._wsum, phi)
  noise = torch.randn((T + 8) * hop, generator=gen)
  Z = torch.stft(noise, N, hop, window=syn._window, center=True, pad_mode='constant', return_complex=True)[:, 4:4 + T]
  Z = Z / Z.abs().pow(2).mean().sqrt()
  f = torch.arange(K) * syn._fs / N
  sel = (gain > 1.0) & (f >= lo_hz).view(1, K, 1)                                  # randomised bins above lo_hz
  X = torch.where(sel, mag * syn._median_gain * syn._wsum * Z[None], X)
  frames = torch.roll(torch.fft.irfft(X.transpose(1, 2), n=N, dim=-1), N // 2, dims=-1) * (syn._window / syn._wss)
  y = F.fold(frames.transpose(1, 2), output_size=(1, (T - 1) * hop + N), kernel_size=(1, N), stride=(1, hop))
  return y.reshape(B, -1)[:, N // 2:N // 2 + T * hop][0].numpy(), sel.float().mean().item()


def main():
  lo = float(sys.argv[1]) if len(sys.argv) > 1 else 2000.0
  tdb = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
  syn = StftSynth(n_fft=2048, phase="hybrid", tonal_db=tdb, median_gain=1.1, device="cpu")
  out = os.path.join(HERE, "results", f"noisedetail_{lo:g}_t{tdb:g}")
  os.makedirs(out, exist_ok=True)
  gen = torch.Generator().manual_seed(0)
  for p in ["p00", "p01", "p02", "p03"]:
    m = torch.from_numpy(np.load(os.path.join(MAGS, f"{p}_mag.npy")).reshape(1025, -1)).float()[None]
    x, fs = sf.read(os.path.join(MAGS, f"{p}_orig.wav"), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    torch.manual_seed(0)
    with torch.no_grad():
      y, frac = render(syn, m, lo, gen)
      ref = syn(m)[0, 0].numpy()
    rms = lambda a: float(np.sqrt(np.mean(a[:len(x)] ** 2)))
    sf.write(os.path.join(out, f"{p}_orig.wav"), x, fs, subtype="PCM_16")
    sf.write(os.path.join(out, f"{p}_recon.wav"), np.clip(y[:len(x)], -1, 1), fs, subtype="PCM_16")
    print(f"{p}: {100 * frac:.0f}% of bins replaced, level {20 * math.log10(rms(y) / rms(ref)):+.2f} dB vs the plain render", flush=True)


if __name__ == "__main__":
  main()
