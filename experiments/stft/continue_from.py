"""Start run RUN from another run's checkpoint (same architecture): weights and optimizer state kept; the timer and
checkpoint callbacks reset so the new config's max_time counts from here, and the config's losses and synths recorded
in the hyperparameters.

  python experiments/stft/continue_from.py SRC.ckpt RUN
writes training/research/synth/stft_RUN/last.ckpt (refuses to overwrite). Env CONFIG_DIR (default configs/research_stft),
OUT_DIR (default training/research/synth/stft_) and CONFIG_STEM (default RUN) point it at other runs, e.g. the factory set:
CONFIG_DIR=configs/factory_univ CONFIG_STEM=04_machine_halls_long OUT_DIR=training/factory_univ/synth/ ... SRC.ckpt machine_halls_long
"""

import os
import sys

import torch
from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
  src, run = sys.argv[1], sys.argv[2]
  cfg_dir = os.environ.get("CONFIG_DIR", "configs/research_stft")
  cfg = OmegaConf.load(os.path.join(ROOT, cfg_dir, f"{os.environ.get('CONFIG_STEM', run)}.yaml"))
  out = os.path.join(ROOT, os.environ.get("OUT_DIR", "training/research/synth/stft_") + run, "last.ckpt")
  assert not os.path.exists(out), f"{out} exists"
  c = torch.load(src, map_location="cpu", weights_only=False)
  c["callbacks"] = {k: v for k, v in c["callbacks"].items() if not k.startswith("ModelCheckpoint")}
  if "Timer" in c["callbacks"]:
    c["callbacks"]["Timer"] = {"time_elapsed": {k: 0 for k in c["callbacks"]["Timer"]["time_elapsed"]}}
  s = c["lr_schedulers"][0]
  s["best"] = float("inf"); s["num_bad_epochs"] = 0
  hp = c["hyper_parameters"]
  hp["synth_configs"] = [{"class": v.type, "params": {**dict(v.params), "resampling_factor": int(cfg.model.resampling_factor),
                                                      "fs": int(cfg.audio.fs)}} for v in cfg.model.synths]
  hp["losses"] = [OmegaConf.to_container(l) for l in cfg.losses]
  os.makedirs(os.path.dirname(out), exist_ok=True)
  torch.save(c, out)
  print(f"{run}: from {src} (epoch {c['epoch']}), losses {[l['type'] for l in hp['losses']]}")


if __name__ == "__main__":
  main()
