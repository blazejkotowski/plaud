"""Convert an existing PLAUD export (the old nn~ files: <name>.ts, <name>.json, <name>_terrain.png) into one .plaud file,
without retraining or touching a weight. The compiled model inside the .ts goes into the .plaud as it is; the export
then checks the new file against the old .ts on fixed inputs (decode, encode, prior, bends, reset) and refuses to write
it if any output differs.

  python tools/ts_to_plaud.py OLD.ts [--json OLD.json] [--png OLD_terrain.png] [--out NEW.plaud]
      [--id ID] [--name NAME] [--readme README.txt] [--config CONFIG.yaml] [--synth_ckpt CKPT] [--flow_ckpt FLOW.pt]
      [--prior_ckpt CKPT] [--source_torch VERSION] [--quick]

--flow_ckpt also gives the controls' training ranges (from the flow's control cache); without it they are measured from
two minutes of the prior's own output (model.json says which). New models come out of cli/export.py as .plaud directly;
this is for files exported before the format existed.
"""
import argparse, datetime, json, os, re, sys, time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ddsp import plaud_format as pf  # noqa: E402


def ckpt_info(path):
  info = {'path': os.path.abspath(path), 'sha256': pf._sha256(path)}
  m = re.search(r'e(\d+)\.ckpt$', os.path.basename(os.path.realpath(path)))
  if m: info['epoch'] = int(m.group(1))
  try:
    ck = torch.load(path, map_location='cpu', weights_only=False)
    for k in ('epoch', 'global_step', 'step'):
      if isinstance(ck, dict) and isinstance(ck.get(k), int): info[k] = ck[k]
    for k in ('config', 'ckpt'):
      if isinstance(ck, dict) and isinstance(ck.get(k), str): info[k] = ck[k]
    if isinstance(ck, dict) and isinstance(ck.get('args'), dict):
      info['args'] = {k: v for k, v in ck['args'].items() if isinstance(v, (int, float, str, bool, type(None)))}
  except Exception as e:                               # the provenance is information; a checkpoint that needs the
    info['note'] = f'not opened ({type(e).__name__})'  # training code to unpickle still gets its path and hash
  return info


def config_info(path):
  info = {'path': os.path.abspath(path)}
  try:
    import yaml
    with open(path) as f:
      cfg = yaml.safe_load(f)
    info['experiment'] = (cfg.get('experiment') or {}).get('name')
    info['dataset_path'] = (cfg.get('data') or {}).get('dataset_path')
    info['sha256'] = pf._sha256(path)
  except Exception as e:
    info['note'] = f'not read ({type(e).__name__})'
  return info


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
  ap.add_argument('ts')
  ap.add_argument('--json', default=None, help='the old sidecar (default <base>.json, if it exists)')
  ap.add_argument('--png', default=None, help='the old terrain preview (default <base>_terrain.png, if it exists)')
  ap.add_argument('--out', default=None, help='default: <base>.plaud next to the .ts')
  ap.add_argument('--id', default=None, help='default: the file stem of --out')
  ap.add_argument('--name', default=None, help='display name (default: the id, underscores as spaces)')
  ap.add_argument('--readme', default=None, help='a README whose first line is the description')
  ap.add_argument('--config', default=None)
  ap.add_argument('--synth_ckpt', default=None)
  ap.add_argument('--flow_ckpt', default=None)
  ap.add_argument('--prior_ckpt', default=None)
  ap.add_argument('--source_torch', default=None, help='the torch version that saved the .ts, when known')
  ap.add_argument('--quick', action='store_true', help='shorter verification (8 calls instead of 24)')
  a = ap.parse_args(argv)
  base = os.path.splitext(a.ts)[0]
  a.json = a.json or (base + '.json' if os.path.exists(base + '.json') else None)
  a.png = a.png or (base + '_terrain.png' if os.path.exists(base + '_terrain.png') else None)
  a.out = a.out or base + pf.EXT
  model_id = a.id or os.path.splitext(os.path.basename(a.out))[0]
  torch.set_grad_enabled(False)

  sidecar = json.load(open(a.json)) if a.json else None
  terrain = pf.terrain_only(sidecar)
  png = open(a.png, 'rb').read() if a.png and terrain is not None else None
  core = torch.jit.load(a.ts, map_location='cpu').eval()
  description = None
  if a.readme:
    with open(a.readme) as f:
      description = ' '.join(l.strip() for l in f.read().split('\n')[:2] if l.strip())

  ranges, source = None, None
  if a.flow_ckpt:
    ranges = pf.flow_training_ranges(a.flow_ckpt)
    if ranges is not None: source = 'flow prior training controls (its control cache)'
  if ranges is None and core.prior_model.original_name != 'FakePrior':
    ranges = pf.prior_output_ranges(torch.jit.load(a.ts, map_location='cpu'))
    source = "the prior's own output: 2 min over a 4 x 4 pad grid, other inputs at their defaults"

  prov = {
    'converted_from': {'ts': os.path.abspath(a.ts), 'ts_sha256': pf._sha256(a.ts),
                       'ts_date': datetime.datetime.fromtimestamp(os.path.getmtime(a.ts)).isoformat(timespec='seconds'),
                       'json': os.path.abspath(a.json) if a.json else None,
                       'png': os.path.abspath(a.png) if a.png else None,
                       'ts_saved_with_torch': a.source_torch},
    'exporter': 'tools/ts_to_plaud.py (ddsp/plaud_format.py)',
  }
  if a.config: prov['config'] = config_info(a.config); prov['corpus'] = prov['config'].get('dataset_path')
  if a.synth_ckpt: prov['synth_checkpoint'] = ckpt_info(a.synth_ckpt)
  if a.flow_ckpt: prov['flow_checkpoint'] = ckpt_info(a.flow_ckpt)
  if a.prior_ckpt: prov['prior_checkpoint'] = ckpt_info(a.prior_ckpt)
  meta = pf.describe(core, model_id=model_id, name=a.name or model_id.replace('_', ' '), description=description,
                     sidecar=sidecar, terrain=terrain, has_preview=png is not None, ranges=ranges,
                     ranges_source=source, provenance=prov)
  t = time.time()
  res = pf.write_plaud(core, a.out, meta, terrain=terrain, preview_png=png, reference=a.ts, quick=a.quick)
  res['seconds'] = round(time.time() - t, 1)
  res['out'] = os.path.abspath(a.out)
  res['ts_bytes'] = os.path.getsize(a.ts)
  print(json.dumps(res, indent=1))
  return res


if __name__ == '__main__':
  main()
