"""Short test for the fix (2026-10-25): a sine bank on a FIXED pitch grid, as a trainable synth would have, instead of
each passage's own partial frequencies. As swell_probe.py "static" (amplitudes averaged over the K frames with the
nearest decoder inputs, fixed random phases, the same 2048 conditional-mean residual), but every partial is moved to
the nearest point of a grid of STEP cents from 30 Hz; partials landing on one grid point add in power.

  python experiments/tonal/gridbank_probe.py [STEP_CENTS] [K]
"""

import os
import sys

import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import sinebank_probe as sb  # noqa: E402
import librosa  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from ddsp import DDSP  # noqa: E402
from ddsp.interfaces import build_control_space  # noqa: E402
from ddsp.synths.stft_synth import StftSynth  # noqa: E402


def main():
  step = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
  K = int(sys.argv[2]) if len(sys.argv) > 2 else 32
  cfg = OmegaConf.load(os.path.join(ROOT, f"configs/research_stft/{sb.RUN}.yaml"))
  model = DDSP.load_from_checkpoint(os.path.join(ROOT, f"training/research/synth/stft_{sb.RUN}/last-v1.ckpt"),
                                    control_space=build_control_space(cfg.model.control_space), map_location="cpu",
                                    weights_only=False, device="cpu").eval()
  syn = StftSynth(n_fft=2048, phase="hybrid", tonal_db=2.0, median_gain=1.1, device="cpu")
  rng = np.random.default_rng(0)
  out = os.path.join(HERE, "results", f"gridbank_{step:g}c")
  os.makedirs(out, exist_ok=True)
  for p in ["p00", "p01", "p02", "p03"]:
    x, fs = sf.read(os.path.join(sb.MAGS, f"{p}_orig.wav"), dtype="float64")
    x = x if x.ndim == 1 else x.mean(1)
    n = len(x)
    freqs = sb.find_partials(x, fs)
    C, frames = sb.demod(x, fs, freqs)
    res = x - sb.synth(C, freqs, fs, n, frames)
    rms = librosa.feature.rms(y=x.astype(np.float32), frame_length=1024, hop_length=sb.HOP)[0]
    cen = librosa.feature.spectral_centroid(y=x.astype(np.float32), sr=fs, n_fft=1024, hop_length=sb.HOP)[0]
    with torch.no_grad():
      mu = model.encoder(torch.from_numpy(x.astype(np.float32))[None])[0][0].numpy()
    T = min(len(frames), len(rms), len(cen), mu.shape[0])
    Fz = np.column_stack([np.log(rms[:T] + 1e-6), cen[:T], mu[:T]])
    Fz = (Fz - Fz.mean(0)) / (Fz.std(0) + 1e-9)
    _, idx = cKDTree(Fz).query(Fz, k=K)
    Aa = np.sqrt((np.abs(C[:, :T]) ** 2)[:, idx].mean(2))
    g = np.round(1200 * np.log2(freqs / 30.0) / step)                               # grid index of each partial
    gu, inv = np.unique(g, return_inverse=True)
    Ag = np.sqrt(np.stack([(Aa[inv == j] ** 2).sum(0) for j in range(len(gu))]))
    fg = 30.0 * 2 ** (gu * step / 1200)
    R = syn.analyse(torch.from_numpy(res.astype(np.float32))[None])[0].numpy() ** 2
    Tr = min(R.shape[1], T)
    _, idx2 = cKDTree(Fz[:Tr]).query(Fz[:Tr], k=K)
    torch.manual_seed(0)
    with torch.no_grad():
      res_r = syn(torch.from_numpy(np.sqrt(R[:, idx2].mean(2))).float()[None])[0, 0].numpy().astype(np.float64)
    res_r = np.pad(res_r, (0, max(0, n - len(res_r))))[:n]
    A = np.concatenate([Ag, np.repeat(Ag[:, -1:], len(frames) - T, 1)], 1)
    y = sb.synth(A * np.exp(1j * rng.uniform(0, 2 * np.pi, (len(fg), 1))), fg, fs, n, frames) + res_r
    sf.write(os.path.join(out, f"{p}_orig.wav"), x, fs, subtype="PCM_16")
    sf.write(os.path.join(out, f"{p}_recon.wav"), np.clip(y, -1, 1), fs, subtype="PCM_16")
    print(f"{p}: {len(freqs)} partials on {len(gu)} grid points (grid {step:g} cents: "
          f"{int(1200 * np.log2(6000 / 30) / step)} oscillators 30 Hz-6 kHz)", flush=True)


if __name__ == "__main__":
  main()
