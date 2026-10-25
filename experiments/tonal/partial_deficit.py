"""The drone metric (2026-10-25 diagnosis, after presence.py failed on p03): for each of the original's partials
(linefidelity.py: 65536-point time-mean spectrum, 30-6000 Hz, within 40 dB of the loudest), how many dB the render is
short at its loudest point within +-10 cents (a sustained partial detuned by a few cents is still right: the model is
4-5 Hz off at 1 kHz on p03, which is heard as fine), capped at 20 dB; A-weighted energy mean over the partials.

  deficit   dB (0 = every partial there at full level; p00 / p02 lose whole partials to a plateau of noise)

  python experiments/tonal/partial_deficit.py LABEL=PATTERN [...]      (PATTERN with {} for the passage)
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from linefidelity import ORIG, PS, a_weight, partials, spectrum  # noqa: E402

CENTS = float(os.environ.get("PD_CENTS", 10.0))


def deficit(f, Po, Pr, idx):
  df = f[1] - f[0]
  Lo, Lr = 10 * np.log10(Po + 1e-30), 10 * np.log10(Pr + 1e-30)
  w = Po[idx] * a_weight(f[idx]); w = w / w.sum()
  d = []
  for i in idx:
    h = max(1, int(round(f[i] * (2 ** (CENTS / 1200) - 1) / df)))
    d.append(np.clip(Lo[i] - Lr[i - h:i + h + 1].max(), 0.0, 20.0))
  return float(np.dot(w, d))


def main():
  ref = {p: spectrum(ORIG.format(p)) for p in PS}
  idx = {p: partials(*ref[p]) for p in PS}
  print(f"{'deficit dB':14s}" + "".join(f"{p:>8s}" for p in PS))
  for arg in sys.argv[1:]:
    label, pat = arg.split("=", 1)
    row = []
    for p in PS:
      if not os.path.exists(pat.format(p)):
        row.append(" " * 8); continue
      f, Po = ref[p]
      _, Pr = spectrum(pat.format(p))
      row.append(f"{deficit(f, Po, Pr, idx[p]):8.1f}")
    print(f"{label:14s}" + "".join(row))


if __name__ == "__main__":
  main()
