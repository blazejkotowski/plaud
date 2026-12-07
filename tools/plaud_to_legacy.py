"""Unpack a .plaud into the files nn~ and the Max for Live device read: <name>.ts, <name>.json, <name>_terrain.png.

nn~ cannot open a .plaud: it appends ".ts" to any path that does not end in it, and it looks for its methods (decode,
prior, encode with their *_params buffers, get_methods / get_attributes) on the top-level module, where a .plaud has
only `synth` and `prior`. The device finds the terrain as <base>_terrain.json or <base>.json next to the .ts.

The .ts written here is the compiled model the .plaud carries (`synth.core`): the same module, methods and weights as
an nn~ export, prior included. The .json is the terrain with the "controls" block (the encode statistics), as the old
exporter wrote it. Needs only torch.

  python plaud_to_legacy.py MODEL.plaud [--out_dir DIR] [--name NAME]
"""
import argparse, json, os, sys

import torch


def unpack(path, out_dir=None, name=None):
  extra = {'model.json': '', 'terrain.json': '', 'terrain_preview.png': ''}
  m = torch.jit.load(path, map_location='cpu', _extra_files=extra).eval()
  if not extra['model.json']:
    raise SystemExit(f'{path}: no model.json, not a PLAUD model')
  meta = json.loads(extra['model.json'])
  if meta.get('format') != 'plaud-model':
    raise SystemExit(f'{path}: format {meta.get("format")!r}')
  out_dir = out_dir or os.path.dirname(os.path.abspath(path))
  name = name or meta['id']
  os.makedirs(out_dir, exist_ok=True)
  base = os.path.join(out_dir, name)
  written = []
  core = m.synth.core
  # the prior's options live on the prior in a .plaud; nn~ keeps them as attributes of the whole model
  if meta.get('prior'):
    for k in ('ode_steps', 'clock_div'):
      if meta['prior'][k]['supported'] and hasattr(core, 'set_' + k):
        getattr(core, 'set_' + k)(getattr(m.prior, 'get_' + k)())
  torch.jit.save(core, base + '.ts')
  written.append(base + '.ts')
  side = json.loads(extra['terrain.json']) if extra['terrain.json'] else {}
  if meta['controls'].get('analysis') is not None:
    side['controls'] = meta['controls']['analysis']
  if side:
    with open(base + '.json', 'w') as f:
      json.dump(side, f)
    written.append(base + '.json')
  if extra['terrain_preview.png']:
    with open(base + '_terrain.png', 'wb') as f:
      f.write(bytes(extra['terrain_preview.png']))
    written.append(base + '_terrain.png')
  return written


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
  ap.add_argument('plaud')
  ap.add_argument('--out_dir', default=None, help='default: next to the .plaud')
  ap.add_argument('--name', default=None, help="file stem (default: the model's id)")
  a = ap.parse_args(argv)
  for p in unpack(a.plaud, a.out_dir, a.name):
    print(p)


if __name__ == '__main__':
  main()
