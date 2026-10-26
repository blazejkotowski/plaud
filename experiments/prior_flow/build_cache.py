"""Control-trajectory cache for the flow prior: what decode() takes, frame by frame, for the whole training set.

Every file of the config's dataset is encoded in 40 s chunks with the model's encoder (mean latents, smoothed as
in training) and its features (loudness, centroid) are brought to the control rate, as PriorDataset does; the cache
keeps one [T, n_features + latent_size] trajectory per file, so windows never straddle two files.

  python experiments/prior_flow/build_cache.py CONFIG CKPT OUT.pt
"""

import math
import sys

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from ddsp import DDSP, AudioFeatureDataset
from ddsp.interfaces import build_control_space


@torch.no_grad()
def main():
  cfg_path, ckpt, out = sys.argv[1:4]
  dev = "cuda" if torch.cuda.is_available() else "cpu"
  cfg = OmegaConf.load(cfg_path)
  fs, rf = int(cfg.audio.fs), int(cfg.model.resampling_factor)
  cs = build_control_space(cfg.model.control_space)
  model = DDSP.load_from_checkpoint(ckpt, control_space=cs, map_location=dev, weights_only=False, device=dev).to(dev).eval()
  model.encoder.streaming = False
  data = AudioFeatureDataset(dataset_path=cfg.data.dataset_path, n_signal=int(fs * float(cfg.audio.chunk_duration_s)),
                             sampling_rate=fs, resampling_factor=rf, control_space=cs, n_channels=int(cfg.audio.n_channels),
                             device="cpu")
  chunk = fs * 40
  trajs, pos = [], 0
  for n in data.file_lengths():
    parts = []
    for i in range(math.ceil(n / chunk)):
      a = data._audio[:, pos + i * chunk: pos + min(n, (i + 1) * chunk)].to(dev)
      if a.shape[-1] < 4 * rf:
        continue
      f = data._features[pos + i * chunk: pos + min(n, (i + 1) * chunk)].to(dev)
      mu, _ = model.encoder(a.unsqueeze(0))
      z = model._smooth_latents(mu).squeeze(0)                                    # [Tz, L]
      f = F.interpolate(f.t().unsqueeze(0), scale_factor=1 / rf, mode="linear", align_corners=False)[0].t()
      T = min(len(f), len(z))
      parts.append(torch.cat([f[:T], z[:T]], -1).cpu())
    pos += n
    if parts:
      trajs.append(torch.cat(parts))
  X = torch.cat(trajs)
  names = [fl.name for fl in cs.fields] if hasattr(cs, "fields") else []
  torch.save(dict(trajs=trajs, mean=X.mean(0), std=X.std(0), fs=fs, rf=rf, config=cfg_path, ckpt=ckpt,
                  n_features=int(model.feature_dim), names=names), out)
  print(f"{out}: {len(trajs)} files, {len(X)} frames ({len(X) * rf / fs / 60:.1f} min), D={X.shape[1]}, "
        f"mean {X.mean(0).tolist()}, std {X.std(0).tolist()}")


if __name__ == "__main__":
  main()
