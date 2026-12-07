"""An export's prior -> decode chain streamed as nn~ runs it (one buffer at a time, batch 1, one CPU thread), fixed
pad controls: cost per buffer size and OUT.wav (16 s at buffer 512, plus 8 s with the pad moved halfway).

  python experiments/prior_flow/stream_export.py MODEL.ts OUT.wav [--x 0.5] [--y 0.5] [--temperature 1] [--seconds 16]
      [--set ode_steps=12 clock_div=4 ...]
"""
import argparse
import time

import numpy as np
import soundfile as sf
import torch

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--x", type=float, default=0.5); ap.add_argument("--y", type=float, default=0.5)
ap.add_argument("--temperature", type=float, default=1.0); ap.add_argument("--seconds", type=float, default=16)
ap.add_argument("--fs", type=int, default=48000); ap.add_argument("--rf", type=int, default=256)
ap.add_argument("--set", nargs="*", default=[], help="attributes, e.g. ode_steps=12 clock_div=4")
ap.add_argument("--rep", type=float, default=0.0, help="the Repetition inlet")
a = ap.parse_args()
torch.set_num_threads(1)
for buf in (512, 1024, 2048):
  m = torch.jit.load(a.model).eval()
  if a.model.endswith('.plaud'):                       # a .plaud: the prior and the synth are its two submodules
    prior, decode = m.prior.forward, m.synth.decode
  else:
    prior, decode = m.prior, m.decode
  for kv in a.set:
    k, v = kv.split("="); getattr(m, f"set_{k}")(float(v))
  fr = buf // a.rf
  n_calls = int(a.seconds * a.fs) // buf
  C = 11                                                                         # LFO 1-4, X, Y, temp, CFG, smoothing, reseed, repetition
  ctl = torch.zeros(1, C, fr); ctl[0, 4] = a.x; ctl[0, 5] = a.y; ctl[0, 6] = a.temperature; ctl[0, 7] = 1.0; ctl[0, 10] = a.rep
  outs, tp, td, worst = [], 0.0, 0.0, 0.0
  with torch.no_grad():
    for i in range(n_calls):
      if i == n_calls // 2:
        ctl[0, 4] = 0.9; ctl[0, 5] = 0.1                                          # move the pad to a corner halfway
      t0 = time.perf_counter(); z = prior(ctl); t1 = time.perf_counter(); y = decode(z); t2 = time.perf_counter()
      if i > 2:
        tp += t1 - t0; td += t2 - t1; worst = max(worst, t2 - t0)
      outs.append(y[0, 0].numpy())
  dur = n_calls * buf / a.fs
  print(f"buffer {buf:5d}: prior {tp / dur * 100:5.1f}% + decode {td / dur * 100:5.1f}% of real time, worst call "
        f"{worst * 1e3:.1f} ms ({worst / (buf / a.fs) * 100:.0f}% of a buffer)", flush=True)
  if buf == 512:
    y = np.concatenate(outs); sf.write(a.out, y, a.fs)
    print(f"  wrote {a.out}: {len(y) / a.fs:.1f} s, peak {np.abs(y).max():.2f}, finite {np.isfinite(y).all()}")
