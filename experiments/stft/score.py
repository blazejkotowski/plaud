"""Mean aligned.py scores over p00-p03 for result dirs (each with pNN_orig.wav / pNN_recon.wav), with factory e160 first.

  python experiments/stft/score.py SET DIR [DIR ...]
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "metrics"))
import aligned  # noqa: E402

KEYS = ["attack", "tail_cut", "tail_long", "env20", "dyncorr", "hf20", "floor", "ltas"]
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def mean_scores(d, passages=("p00", "p01", "p02", "p03")):
  v = [[aligned.scores(os.path.join(d, f"{p}_orig.wav"), os.path.join(d, f"{p}_recon.wav"))[k] for k in KEYS] for p in passages]
  return np.mean(v, 0)


if __name__ == "__main__":
  st, dirs = sys.argv[1], sys.argv[2:]
  dirs = [os.path.join(ROOT, "experiments/styles/results", st, "base/e160")] + dirs
  print(f"{'':34s}" + "".join(f"{k:>9s}" for k in KEYS))
  for d in dirs:
    name = "factory e160" if "base/e160" in d else os.path.relpath(d, os.path.join(ROOT, "experiments/stft/results"))
    print(f"{name:34s}" + "".join(f"{x:9.2f}" for x in mean_scores(d)), flush=True)
