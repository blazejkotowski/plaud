"""Metric for the drone failure (2026-10-25 diagnosis): on p00 / p02 the model loses whole partials, flattening them into
a plateau of noise, while on p01 / p03 (heard as fine) it keeps every main partial and only raises the floor between
them. Per passage, the original's partials (linefidelity.py: 65536-point time-mean spectrum, 30-6000 Hz, within 40 dB
of the loudest) are checked in the render. A partial survives if the render has a peak within +-1.5 Hz that is at
most 6 dB below the original's and stands 10 dB over the render's median within +-25 Hz.

  presence   A-weighted energy share of the original's partials that survive, % (thresholds fixed before scoring)

  python experiments/tonal/presence.py LABEL=PATTERN [...]      (PATTERN with {} for the passage)
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from linefidelity import ORIG, PS, a_weight, partials, spectrum  # noqa: E402


DROP, PROM = float(os.environ.get("PR_DROP", 6.0)), float(os.environ.get("PR_PROM", 10.0))   # dB


def presence(f, Po, Pr, idx):
  df = f[1] - f[0]
  near, local = int(round(1.5 / df)), int(round(25 / df))
  w = Po[idx] * a_weight(f[idx]); w = w / w.sum()
  ok = np.zeros(len(idx), dtype=bool)
  Lr, Lo = 10 * np.log10(Pr + 1e-30), 10 * np.log10(Po + 1e-30)
  for j, i in enumerate(idx):
    seg = Lr[i - near:i + near + 1]
    pk = seg.max()
    med = np.median(Lr[i - local:i + local + 1])
    ok[j] = pk >= Lo[i] - DROP and pk >= med + PROM
  return 100 * float(np.dot(w, ok)), ok


def main():
  ref = {p: spectrum(ORIG.format(p)) for p in PS}
  idx = {p: partials(*ref[p]) for p in PS}
  print(f"{'presence %':14s}" + "".join(f"{p:>8s}" for p in PS))
  for arg in sys.argv[1:]:
    label, pat = arg.split("=", 1)
    row = []
    for p in PS:
      if not os.path.exists(pat.format(p)):
        row.append(" " * 8); continue
      f, Po = ref[p]
      _, Pr = spectrum(pat.format(p))
      row.append(f"{presence(f, Po, Pr, idx[p])[0]:8.0f}")
    print(f"{label:14s}" + "".join(row))


if __name__ == "__main__":
  main()
