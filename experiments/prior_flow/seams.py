"""Seams of a chunked generation: the mean frame-to-frame step (each control dimension standardised over its passage) at
chunk starts, divided by the mean step inside chunks (1 = no seam).

  python experiments/prior_flow/seams.py HOP LABEL=DIR [...]      (DIR with gNN_ctl.npy; HOP = new frames per chunk)
"""
import glob
import sys

import numpy as np

hop = int(sys.argv[1])
for arg in sys.argv[2:]:
  label, d = arg.split("=", 1)
  r = []
  for p in sorted(glob.glob(f"{d}/g*_ctl.npy")):
    x = np.load(p)
    s = np.abs(np.diff((x - x.mean(0)) / (x.std(0) + 1e-9), axis=0))            # step i: frame i -> i + 1
    idx = np.arange(hop - 1, len(s), hop)
    m = np.ones(len(s), bool); m[idx] = False
    r.append(s[idx].mean(0) / s[m].mean(0))
  print(f"  {label:16s} seam ratio per dim: {' '.join(f'{v:5.2f}' for v in np.mean(r, 0))}")
