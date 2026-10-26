"""How a universal-synth checkpoint (SineBankSynth + StftSynth) splits each passage between its two synths: the
oscillators' share of the energy, their loudest level and both parts' RMS, on the first four passages of the set's
excerpt list (encoder means, as eval_passages.py).

  python experiments/stft/univ_split.py CONFIG CKPT [CKPT ...]
"""

import glob
import json
import math
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

from ddsp import DDSP, AudioFeatureDataset
from ddsp.interfaces import build_control_space
from experiments.datasize.eval_recon import chunks


def main():
  cfg = OmegaConf.load(sys.argv[1])
  fs, rf = int(cfg.audio.fs), int(cfg.model.resampling_factor)
  cs = build_control_space(cfg.model.control_space)
  data = AudioFeatureDataset(dataset_path=cfg.data.dataset_path, n_signal=int(fs * float(cfg.audio.chunk_duration_s)),
                             sampling_rate=fs, resampling_factor=rf, control_space=cs, n_channels=1, device="cpu")
  files = glob.glob(os.path.join(cfg.data.dataset_path, "**", "*.wav"), recursive=True)
  starts = np.cumsum([0] + list(data.file_lengths()))
  file_start = {os.path.realpath(f): int(s) for f, s in zip(files, starts)}
  st = os.path.basename(sys.argv[1]).split("_stft")[0]
  ex = json.load(open(f"/mnt/mariadata/datasets/research/datasize/{st}/excerpts.json"))
  n = int(ex["excerpt_s"] * fs)
  for ck in sys.argv[2:]:
    m = DDSP.load_from_checkpoint(ck, control_space=cs, map_location="cpu", weights_only=False, device="cpu").eval()
    m.encoder.reparametrize = lambda mean, scale: (mean, torch.tensor(0.0))
    synthesize = m._synthesize
    got = {}

    def keep(p, **k):
      got["p"] = p
      return synthesize(p, **k)

    m._synthesize = keep
    print(os.path.relpath(ck))
    for i, e in enumerate(ex["excerpts"][:4]):
      a, f = chunks(data, file_start[os.path.realpath(e["file"])] + int(e["start"]), 1, n, rf)
      with torch.no_grad():
        m._autoencode(a, f, None)
        p = got["p"].reshape(-1, got["p"].shape[-2], got["p"].shape[-1])
        K = m.synths[0].n_params
        eb = float(m.synths[0](p[:, :K]).pow(2).mean())
        es = float(m.synths[1](p[:, K:]).pow(2).mean())
      print(f"  p{i:02d} oscillators {100 * eb / (eb + es):5.1f}% of the energy (loudest {float(p[:, :K].max()):.4f}; "
            f"rms oscillators {math.sqrt(eb):.4f}, stft {math.sqrt(es):.4f})")


if __name__ == "__main__":
  main()
