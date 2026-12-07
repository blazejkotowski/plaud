"""A re-exported model against its old export, and the bends through its own synths:

  python experiments/factory_univ/bend_check.py OLD.ts NEW.ts [--seconds 20] [--sweep-seconds 10] [--json OUT.json]

- one control sequence (the old export's prior, pad at the centre, seeded) decoded by both at buffer 512, one thread,
  every bend at 0: the largest absolute difference
- tests/test_sine_bank_bends.check_synths on the new export's SineBankSynth / StftSynth, and the 10 s streamed sweeps
  (roll, warp, an edge dragged at Shape 0.8) through its SineBankSynth
- decode cost at buffer 512 on the same controls: bends off; roll .3 + warp .5 + Shape .8 + harmonise 1 (C E G) over the
  whole spectrum and with a range of 200 Hz - 2 kHz; Shape .8 alone, whole and in the range
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'tests'))
from test_sine_bank_bends import check_synths, streamed_sweeps   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('old'); ap.add_argument('new')
ap.add_argument('--seconds', type=float, default=20.0)
ap.add_argument('--sweep-seconds', type=float, default=10.0)
ap.add_argument('--json', default=None)
a = ap.parse_args()
torch.set_num_threads(1)
FS, RF, BUF = 48000, 256, 512
fr = BUF // RF
n_calls = int(a.seconds * FS) // BUF

# the controls: the old export's prior, seeded
m = torch.jit.load(a.old).eval()
ctl = torch.zeros(1, 11, fr); ctl[0, 4] = 0.5; ctl[0, 5] = 0.5; ctl[0, 6] = 1.0; ctl[0, 7] = 1.0
torch.manual_seed(0)
with torch.no_grad():
  Z = [m.prior(ctl) for _ in range(n_calls)]


def decode(path, settings):
  m = torch.jit.load(path).eval()
  for k, v in settings.items():
    getattr(m, f'set_{k}')(float(v))
  torch.manual_seed(1)
  ys, t = [], 0.0
  with torch.no_grad():
    for i, z in enumerate(Z):
      t0 = time.perf_counter(); y = m.decode(z); t1 = time.perf_counter()
      if i > 2:
        t += t1 - t0
      ys.append(y)
  return torch.cat(ys, -1)[0].numpy(), t / (n_calls * BUF / FS) * 100.0


res = {'old': a.old, 'new': a.new}
y_old, c_old = decode(a.old, {})
y_new, c_new = decode(a.new, {})
res['roll0_max_abs_diff'] = float(np.abs(y_old - y_new).max())
res['roll0_bit_exact'] = bool(np.array_equal(y_old, y_new))
res['peak'] = float(np.abs(y_new).max())
print(f"roll 0: max |old - new| = {res['roll0_max_abs_diff']:.3g} (bit exact {res['roll0_bit_exact']}), peak {res['peak']:.3f}, "
      f"decode {c_old:.1f}% / {c_new:.1f}%", flush=True)

mn = torch.jit.load(a.new)
synths = dict((c.original_name, c) for c in mn.pretrained.synths.children())
checks = check_synths(synths['SineBankSynth'], synths['StftSynth'])
res['checks'] = [dict(name=n, ok=ok, detail=d) for n, ok, d in checks]
for n, ok, d in checks:
  print(f"  {'ok  ' if ok else 'FAIL'} {n}  {d}")


def fresh_synth():
  return dict((c.original_name, c) for c in torch.jit.load(a.new).pretrained.synths.children())['SineBankSynth']


sw = streamed_sweeps(a.sweep_seconds, fresh_synth)
res['sweeps'] = [dict(name=n, finite=f, click=c, static=r) for n, f, c, r in sw]
for n, f, c, r in sw:
  print(f"  sweep {n}: finite {f}, click level {c:.2e} (static {r:.2e})")

bends = dict(spectral_roll=0.3, spectral_warp=0.5, waveshaping=0.8, harmonise_amount=1.0, harmonise_notes=145)
rng = dict(bend_range_lo=200.0, bend_range_hi=2000.0)
cost = {}
for name, s in (('off', {}), ('four bends, whole', bends), ('four bends, 200-2000 Hz', {**bends, **rng}),
                ('Shape .8, whole', dict(waveshaping=0.8)), ('Shape .8, 200-2000 Hz', dict(waveshaping=0.8, **rng))):
  y, c = decode(a.new, s)
  cost[name] = dict(decode_pct=c, finite=bool(np.isfinite(y).all()))
  print(f"  decode at 512, {name}: {c:.1f}% of real time, finite {np.isfinite(y).all()}", flush=True)
res['decode_cost_512'] = cost
if a.json:
  json.dump(res, open(a.json, 'w'), indent=1)
