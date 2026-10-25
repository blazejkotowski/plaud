"""Does a partials + noise split hurt noisy sounds? (User, 2026-10-25, on the grid sine bank for the drone: "it's kinda
fine but I'm pretty sure that more noisy sounds won't really work with this idea".) Model-free, as the drone
reproductions, on another StftSynth set's passages:

  stft     the set's own representation: the original's STFT power (its n_fft, hop 256) averaged over the K frames with
           the nearest decoder inputs (log rms, centroid, that model's latent means), hybrid playback (median gain 1.1)
  split    partials found as for the drone (sinebank_probe.find_partials) as sine oscillators with the same averaged
           levels and fixed random phases, plus the rest through the same averaged STFT path

If split adds whistling (narrow noise turned into steady sines), the idea is wrong for noisy sounds.

  python experiments/tonal/split_probe.py RUN ORIG_DIR [K]      (ORIG_DIR holds pNN_orig.wav)
"""

import os
import sys

import librosa
import numpy as np
import soundfile as sf
import torch
from omegaconf import OmegaConf
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import sinebank_probe as sb  # noqa: E402
from ddsp import DDSP  # noqa: E402
from ddsp.interfaces import build_control_space  # noqa: E402
from ddsp.synths.stft_synth import StftSynth  # noqa: E402


def main():
  run, orig_dir = sys.argv[1], sys.argv[2]
  K = int(sys.argv[3]) if len(sys.argv) > 3 else 32
  cfg = OmegaConf.load(os.path.join(ROOT, f"configs/research_stft/{run}.yaml"))
  n_fft = int(next(s for s in cfg.model.synths if s.type == "StftSynth").params.n_fft)
  model = DDSP.load_from_checkpoint(os.path.join(ROOT, f"training/research/synth/stft_{run}/last.ckpt"),
                                    control_space=build_control_space(cfg.model.control_space), map_location="cpu",
                                    weights_only=False, device="cpu").eval()
  syn = StftSynth(n_fft=n_fft, phase="hybrid", median_gain=1.1, device="cpu")
  rng = np.random.default_rng(0)
  outs = {m: os.path.join(HERE, "results", f"split_{run}_{m}") for m in ["stft", "split"]}
  for d in outs.values():
    os.makedirs(d, exist_ok=True)

  def condmean(sig, idx):
    P = syn.analyse(torch.from_numpy(sig.astype(np.float32))[None])[0].numpy() ** 2
    T = min(P.shape[1], len(idx))
    torch.manual_seed(0)
    with torch.no_grad():
      y = syn(torch.from_numpy(np.sqrt(P[:, idx[:T]].mean(2))).float()[None])[0, 0].numpy().astype(np.float64)
    return np.pad(y, (0, max(0, len(sig) - len(y))))[:len(sig)]

  for p in ["p00", "p01", "p02", "p03"]:
    x, fs = sf.read(os.path.join(orig_dir, f"{p}_orig.wav"), dtype="float64")
    x = x if x.ndim == 1 else x.mean(1)
    n = len(x)
    rms = librosa.feature.rms(y=x.astype(np.float32), frame_length=1024, hop_length=sb.HOP)[0]
    cen = librosa.feature.spectral_centroid(y=x.astype(np.float32), sr=fs, n_fft=1024, hop_length=sb.HOP)[0]
    with torch.no_grad():
      mu = model.encoder(torch.from_numpy(x.astype(np.float32))[None])[0][0].numpy()
    T = min(len(rms), len(cen), mu.shape[0])
    Fz = np.column_stack([np.log(rms[:T] + 1e-6), cen[:T], mu[:T]])
    Fz = (Fz - Fz.mean(0)) / (Fz.std(0) + 1e-9)
    _, idx = cKDTree(Fz).query(Fz, k=K)
    freqs = sb.find_partials(x, fs)
    C, frames = sb.demod(x, fs, freqs)
    part = sb.synth(C, freqs, fs, n, frames)
    Tc = min(T, C.shape[1])
    A = np.sqrt((np.abs(C[:, :Tc]) ** 2)[:, idx[:Tc] % Tc].mean(2))
    A = np.concatenate([A, np.repeat(A[:, -1:], len(frames) - Tc, 1)], 1)
    part_r = sb.synth(A * np.exp(1j * rng.uniform(0, 2 * np.pi, (len(freqs), 1))), freqs, fs, n, frames)
    ys = {"stft": condmean(x, idx), "split": part_r + condmean(x - part, idx)}
    for m, y in ys.items():
      g = np.sqrt(np.mean(x ** 2) / max(np.mean(y ** 2), 1e-20))                       # level-matched to the original
      sf.write(os.path.join(outs[m], f"{p}_orig.wav"), x, fs, subtype="PCM_16")
      sf.write(os.path.join(outs[m], f"{p}_recon.wav"), np.clip(g * y, -1, 1), fs, subtype="PCM_16")
    e = lambda a: float(np.mean(a ** 2))
    print(f"{run} {p}: {len(freqs)} partials take {100 * (1 - e(x - part) / e(x)):.0f}% of the energy", flush=True)


if __name__ == "__main__":
  main()
