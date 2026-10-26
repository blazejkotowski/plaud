"""Configs for one factory set with the universal synth (2026-10-26): from the from-scratch recipe
(configs/research_stft/machine_halls_stft_univ_scratch.yaml), with the set's stereo dataset and channel count as in
configs/factory4 (silence regulariser off, RandomMute 0.1 as there). resampling_factor stays 256 (StftSynth 1024).
Writes configs/factory_univ/NN_NAME.yaml (20 min short test, run name NAME) and NN_NAME_long.yaml (2 h, run NAME_long),
trained in training/factory_univ/synth/<run>.

  python experiments/factory_univ/make_config.py NN NAME [--max-time-long 02:00:00]
"""
import argparse
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument("nn"); ap.add_argument("name"); ap.add_argument("--mono", action="store_true")
a = ap.parse_args()
src = open(os.path.join(ROOT, "configs/research_stft/machine_halls_stft_univ_scratch.yaml")).read()
src = re.sub(r"\A(#.*\n)+", "", src)
for suffix, mt in (("", "00:00:20:00"), ("_long", "00:02:00:00")):
  run = a.name + suffix
  s = src.replace("name: stft_machine_halls_stft_univ_scratch", f"name: {run}")
  s = s.replace("training_dir: training/research", "training_dir: training/factory_univ")
  ds = ("factory" if a.mono else "factory_stereo")
  s = s.replace("/mnt/mariadata/datasets/factory/machine_halls/audio", f"/mnt/mariadata/datasets/{ds}/{a.name}/audio")
  s = s.replace("n_channels: 1", "n_channels: 1" if a.mono else "n_channels: 2")
  s = s.replace("max_time: 00:00:20:00", f"max_time: {mt}")
  head = (f"# Factory set {a.name} with the universal synth + flow prior (2026-10-26): the from-scratch recipe\n"
          f"# (SineBankSynth + tonal loss, StftSynth 1024 no locking, LogSCLoss + EnvelopeLoss 0.3), the dataset and channel\n"
          f"# count of configs/factory4 ({'mono' if a.mono else 'stereo'}), silence regulariser off. "
          f"{'20 min short test' if not suffix else '2 h continuation of the short test'}.\n")
  out = os.path.join(ROOT, f"configs/factory_univ/{a.nn}_{run}.yaml")
  open(out, "w").write(head + s); print(out)
