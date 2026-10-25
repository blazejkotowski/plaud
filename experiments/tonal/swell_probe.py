"""Part 2 of the diagnosis (partial_motion.py, sinebank_probe.py): on p00 / p02 each partial swells and fades on its own
over seconds (amplitude, not pitch), which the decoder's inputs don't predict, so averaging over them leaves a static
drone. Three sine-bank renders that differ only in the partial amplitudes, all with the same frequencies, a fixed
random phase per partial and the same residual (the 2048 conditional mean of what the partials leave, hybrid phase):

  avg     the amplitude averaged over the K frames with the nearest decoder inputs (what any model can know)
  true    the original's own slow amplitude (complex demodulation, 1.37 s Hann)
  swell   avg x an independent random slow swell per partial, with the original's depth and rate: log(true / avg) per
          partial has an RMS and a spectrum; the swell is Gaussian noise shaped to that spectrum (averaged over the
          partials) and scaled to that RMS, its mean power removed

  python experiments/tonal/swell_probe.py [K]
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
  K = int(sys.argv[1]) if len(sys.argv) > 1 else 32
  cfg = OmegaConf.load(os.path.join(ROOT, f"configs/research_stft/{sb.RUN}.yaml"))
  model = DDSP.load_from_checkpoint(os.path.join(ROOT, f"training/research/synth/stft_{sb.RUN}/last-v1.ckpt"),
                                    control_space=build_control_space(cfg.model.control_space), map_location="cpu",
                                    weights_only=False, device="cpu").eval()
  syn = StftSynth(n_fft=2048, phase="hybrid", tonal_db=2.0, median_gain=1.1, device="cpu")
  rng = np.random.default_rng(0)
  outs = {m: os.path.join(HERE, "results", f"swell_{m}") for m in ["avg", "true", "swell"]}
  for d in outs.values():
    os.makedirs(d, exist_ok=True)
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
    At = np.abs(C[:, :T])
    Aa = np.sqrt((At ** 2)[:, idx].mean(2))
    # the swell the averaging removed: its depth and spectrum (energy-weighted over partials)
    w = (At ** 2).mean(1); w = w / w.sum()
    d = np.log(At + 1e-12) - np.log(Aa + 1e-12)
    d = d - d.mean(1, keepdims=True)
    sigma = float(np.sqrt(np.dot(w, (d ** 2).mean(1))))
    S = np.dot(w, np.abs(np.fft.rfft(d, axis=1)) ** 2)
    g = np.fft.irfft(np.fft.rfft(rng.standard_normal((len(freqs), T)), axis=1) * np.sqrt(S / S.mean()), T, axis=1)
    g = g / g.std(1, keepdims=True) * sigma
    As = Aa * np.exp(g - sigma ** 2)                                                # E[exp(2g)] = exp(2 sigma^2): power kept
    R = syn.analyse(torch.from_numpy(res.astype(np.float32))[None])[0].numpy() ** 2
    Tr = min(R.shape[1], T)
    _, idx2 = cKDTree(Fz[:Tr]).query(Fz[:Tr], k=K)
    torch.manual_seed(0)
    with torch.no_grad():
      res_r = syn(torch.from_numpy(np.sqrt(R[:, idx2].mean(2))).float()[None])[0, 0].numpy().astype(np.float64)
    res_r = np.pad(res_r, (0, max(0, n - len(res_r))))[:n]
    phase = np.exp(1j * rng.uniform(0, 2 * np.pi, (len(freqs), 1)))
    pad = lambda A: np.concatenate([A, np.repeat(A[:, -1:], len(frames) - T, 1)], 1)
    for m, A in [("avg", Aa), ("true", At), ("swell", As)]:
      y = sb.synth(pad(A) * phase, freqs, fs, n, frames) + res_r
      sf.write(os.path.join(outs[m], f"{p}_orig.wav"), x, fs, subtype="PCM_16")
      sf.write(os.path.join(outs[m], f"{p}_recon.wav"), np.clip(y, -1, 1), fs, subtype="PCM_16")
    f = np.fft.rfftfreq(T, sb.HOP / fs)
    print(f"{p}: swell removed by averaging {20 / np.log(10) * sigma:.1f} dB RMS, half its power below "
          f"{f[np.searchsorted(np.cumsum(S) / S.sum(), 0.5)]:.2f} Hz", flush=True)


if __name__ == "__main__":
  main()
