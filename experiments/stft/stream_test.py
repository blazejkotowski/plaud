"""Stream an exported model as nn~ does: encode() and decode() one buffer at a time, batch 1, one CPU thread.
Reports the real-time factor per buffer size and writes the streamed reconstruction of a passage.

  python experiments/stft/stream_test.py MODEL.ts ORIG.wav OUT.wav [--bend k=v ...]
"""

import sys
import time

import numpy as np
import soundfile as sf
import torch

torch.set_num_threads(1)
m = torch.jit.load(sys.argv[1]).eval()
x, fs = sf.read(sys.argv[2], dtype="float32")
bends = dict(a.split("=") for a in sys.argv[4:])
for k, v in bends.items():
  getattr(m, f"set_{k}")(float(v))
for buf in (512, 1024, 2048, 4096):
  if hasattr(m, "reset_encoder"):
    m.reset_encoder()
  n = len(x) // buf * buf
  out, t_enc, t_dec = [], 0.0, 0.0
  m2 = torch.jit.load(sys.argv[1]).eval()                       # fresh decoder/synth state per buffer size
  for k, v in bends.items():
    getattr(m2, f"set_{k}")(float(v))
  with torch.no_grad():
    for i in range(0, n, buf):
      a = torch.from_numpy(x[i:i + buf]).view(1, 1, -1)
      t0 = time.perf_counter(); z = m2.encode(a); t1 = time.perf_counter()
      y = m2.decode(z); t2 = time.perf_counter()
      t_enc += t1 - t0; t_dec += t2 - t1
      out.append(y[0, 0].numpy())
  dur = n / fs
  print(f"buffer {buf:5d}: encode {t_enc / dur * 100:5.1f}% + decode {t_dec / dur * 100:5.1f}% of real time (1 thread)", flush=True)
  if buf == 2048:
    y = np.concatenate(out)
    sf.write(sys.argv[3], y, fs)
    print(f"  wrote {sys.argv[3]}: {len(y) / fs:.1f} s, peak {np.abs(y).max():.2f}, finite {np.isfinite(y).all()}")
