"""Seed a universal-synth run (SineBankSynth + StftSynth 1024) from a trained StftSynth checkpoint: the encoder and
the decoder trunk as they are; in the decoder's output layer, the oscillator rows start silent (weights 0, every
oscillator at amplitude 1e-4, -54 dBFS all together) and the STFT rows come from the old model's (a 2048-point model
gives every other bin, the same frequencies at 1024, raised by sqrt(2) for noise's level per bin at half the window).
Adam keeps its state except for the output layer; LR 1e-4, plateau scheduler and timer reset.

STFT_DB lowers the STFT rows by that many dB. Seeded at its own level, the STFT part already plays every partial (as
the blur) and the oscillators all went to silence in 3 min (drone smoke, 2026-10-26): with the STFT's random-phase
energy on a partial's bins, an oscillator far quieter than it gets only a second-order, noisy gradient. The proof
started the STFT part 8.7 dB under the original.

  python experiments/stft/seed_univ.py SRC.ckpt RUN [STFT_DB] [OUT_DIR]
writes OUT_DIR (default training/research/synth/stft_RUN)/last.ckpt (refuses to overwrite).
"""

import math
import os
import sys

import torch
from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from ddsp.synths import SineBankSynth  # noqa: E402


def main():
  src, run = sys.argv[1], sys.argv[2]
  cfg = OmegaConf.load(os.path.join(ROOT, f"configs/research_stft/{run}.yaml"))
  stft_db = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
  out = os.path.join(sys.argv[4] if len(sys.argv) > 4 else os.path.join(ROOT, f"training/research/synth/stft_{run}"), "last.ckpt")
  assert not os.path.exists(out), f"{out} exists"
  syn = {s.type: dict(s.params) for s in cfg.model.synths}
  bank = SineBankSynth(**syn["SineBankSynth"], fs=int(cfg.audio.fs), resampling_factor=int(cfg.model.resampling_factor), device="cpu")
  K_stft = int(syn["StftSynth"]["n_fft"]) // 2 + 1

  c = torch.load(src, map_location="cpu", weights_only=False)
  sd = c["state_dict"]
  W, b = sd["decoder.output_params.weight"], sd["decoder.output_params.bias"]
  K_old = W.shape[0]
  step = (K_old - 1) // (K_stft - 1)
  assert (K_stft - 1) * step == K_old - 1, f"{K_old} bins don't map onto {K_stft}"
  lift = math.log(math.sqrt(step) * 10.0 ** (stft_db / 20.0)) / math.log(10.0)   # the output is 2 sigmoid(x)^ln10: x ~ log p / ln 10
  silent = math.log(0.5e-4) / math.log(10.0)                                # sigmoid(x) for amplitude 1e-4
  silent = math.log(math.exp(silent) / (1.0 - math.exp(silent)))
  sd["decoder.output_params.weight"] = torch.cat([torch.zeros(bank.n_params, W.shape[1]), W[::step]], 0)
  sd["decoder.output_params.bias"] = torch.cat([torch.full((bank.n_params,), silent), b[::step] + lift], 0)

  st = c["optimizer_states"][0]
  drop = [k for k, v in st["state"].items() if "exp_avg" in v and tuple(v["exp_avg"].shape) in {tuple(W.shape), tuple(b.shape)}]
  assert len(drop) == 2, f"output layer's Adam state: {drop}"
  for k in drop:
    del st["state"][k]
  for g in st["param_groups"]:
    g["lr"] = float(cfg.model.learning_rate)
  s = c["lr_schedulers"][0]
  s["_last_lr"] = [float(cfg.model.learning_rate)]; s["best"] = float("inf"); s["num_bad_epochs"] = 0
  c["callbacks"] = {k: v for k, v in c["callbacks"].items() if not k.startswith("ModelCheckpoint")}
  c["callbacks"]["Timer"] = {"time_elapsed": {k: 0 for k in c["callbacks"]["Timer"]["time_elapsed"]}}
  hp = c["hyper_parameters"]
  hp["synth_configs"] = [{"class": s.type, "params": {**dict(s.params), "resampling_factor": int(cfg.model.resampling_factor),
                                                      "fs": int(cfg.audio.fs)}} for s in cfg.model.synths]
  hp["losses"] = [OmegaConf.to_container(l) for l in cfg.losses]
  os.makedirs(os.path.dirname(out), exist_ok=True)
  torch.save(c, out)
  print(f"{run}: seeded from {src} (epoch {c['epoch']}); output layer {K_old} -> {bank.n_params} oscillators (bias {silent:.2f}) "
        f"+ {K_stft} bins (every {step}, +{lift:.3f}); Adam state dropped for {drop}")


if __name__ == "__main__":
  main()
