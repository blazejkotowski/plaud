"""Reproduce the p00 / p02 failure from the original, without assuming a band: what any regression on the decoder's
inputs can know. For each frame, the original's STFT power is averaged over the K frames (all four passages pooled)
whose decoder inputs are nearest: loudness (rms) and spectral centroid (librosa, 1024 / 256, z-scored) and the 2048
drone e213 encoder's 2 latent means. That conditional mean is rendered with the model's playback (hybrid, 2 dB). If
the inputs leave p00 / p02 under-determined, this sounds like the model there, and p01 / p03 stay fine.

  python experiments/tonal/condmean_probe.py [K] [same|all] [N_FFT]    (same: neighbours from the same passage only;
      N_FFT: the STFT the mean is taken in and rendered from, default 2048 as the model; hop 256 always)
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
sys.path.insert(0, ROOT)
from ddsp import DDSP  # noqa: E402
from ddsp.interfaces import build_control_space  # noqa: E402
from ddsp.synths.stft_synth import StftSynth  # noqa: E402

RUN = "drone_sampled_stft_sharp2048"
MAGS = os.path.join(ROOT, f"experiments/stft/results/{RUN}/mags")
PS = ["p00", "p01", "p02", "p03"]


def main():
  K = int(sys.argv[1]) if len(sys.argv) > 1 else 32
  same_only = len(sys.argv) > 2 and sys.argv[2] == "same"
  N = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
  cfg = OmegaConf.load(os.path.join(ROOT, f"configs/research_stft/{RUN}.yaml"))
  model = DDSP.load_from_checkpoint(os.path.join(ROOT, f"training/research/synth/stft_{RUN}/last-v1.ckpt"),
                                    control_space=build_control_space(cfg.model.control_space), map_location="cpu",
                                    weights_only=False, device="cpu").eval()
  syn = StftSynth(n_fft=N, phase="hybrid", tonal_db=2.0, median_gain=1.1, device="cpu")
  xs, Ps, F = {}, {}, []
  for p in PS:
    x, fs = sf.read(os.path.join(MAGS, f"{p}_orig.wav"), dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    o = syn.analyse(torch.from_numpy(x)[None])[0].numpy()
    rms = librosa.feature.rms(y=x, frame_length=1024, hop_length=256)[0]
    cen = librosa.feature.spectral_centroid(y=x, sr=fs, n_fft=1024, hop_length=256)[0]
    with torch.no_grad():
      mu, _ = model.encoder(torch.from_numpy(x)[None])
    mu = mu[0].numpy()
    T = min(o.shape[1], len(rms), len(cen), mu.shape[0])
    xs[p], Ps[p] = x, o[:, :T] ** 2
    F.append(np.column_stack([np.log(rms[:T] + 1e-6), cen[:T], mu[:T]]))
  allF = np.concatenate(F)
  allF = (allF - allF.mean(0)) / (allF.std(0) + 1e-9)
  allP = np.concatenate([Ps[p] for p in PS], 1)
  tree = cKDTree(allF)
  out = os.path.join(HERE, "results", f"condmean_k{K}" + ("_same" if same_only else "") + (f"_n{N}" if N != 2048 else ""))
  os.makedirs(out, exist_ok=True)
  start = 0
  for p in PS:
    T = Ps[p].shape[1]
    if same_only:
      _, idx = cKDTree(allF[start:start + T]).query(allF[start:start + T], k=K)
      idx = idx + start
    else:
      _, idx = tree.query(allF[start:start + T], k=K)
    m = np.sqrt(allP[:, idx].mean(2))                                              # [bins, T]
    start += T
    torch.manual_seed(0)
    with torch.no_grad():
      y = syn(torch.from_numpy(m).float()[None])[0, 0].numpy()[:len(xs[p])]
    sf.write(os.path.join(out, f"{p}_orig.wav"), xs[p], fs, subtype="PCM_16")
    sf.write(os.path.join(out, f"{p}_recon.wav"), np.clip(y, -1, 1), fs, subtype="PCM_16")
    same = np.mean([np.isin(idx[:, j] // 1, np.arange(start - T, start)).mean() for j in range(K)])
    print(f"{p}: {100 * same:.0f}% of neighbours from the same passage", flush=True)


if __name__ == "__main__":
  main()
