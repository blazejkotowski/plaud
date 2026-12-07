"""Validate a PLAUD model file (.plaud) against the format spec (docs/PLAUD_MODEL_FORMAT.md in the PLAUD repository).

Needs only torch: it loads the file with its extra files, checks the format name and schema version, every required key
of model.json and its type, the shapes (controls, components, prior inputs, terrain grids, bend layers) against the
module, then runs one synth call (reset, decode one buffer) and one prior call (reset, one buffer at the defaults).

  python check_plaud.py FILE.plaud [FILE.plaud ...]          exit status 0 if every file passes
  python check_plaud.py --pair SYNTH.plaud PRIOR.plaud        can PRIOR's prior drive SYNTH's synth
"""
import json, math, sys, time

import torch

FORMAT = 'plaud-model'
SUPPORTED = 1                      # the schema version this checker implements; files with a higher one are refused
EXTRA = ('model.json', 'terrain.json', 'terrain_preview.png')

NUM = (int, float)
OPT_NUM = (int, float, type(None))
# model.json: dotted key -> type (a tuple = any of them). Every key here is required in schema 1.
MODEL = {
  'format': str, 'schema_version': int, 'id': str, 'name': str,
  'audio.sample_rate_hz': int, 'audio.channels': int, 'audio.hop_samples': int, 'audio.frame_rate_hz': NUM,
  'controls.count': int, 'controls.frame_rate_hz': NUM, 'controls.list': list,
  'synth.kind': str, 'synth.components': list, 'synth.band_count': int, 'synth.tonal_balance': bool,
  'synth.postnet': bool, 'synth.encode': bool, 'synth.params': list,
  'bend.layers': list, 'bend.ranges_measured': bool,
  'host.decode_frames_per_call.recommended': int, 'host.prior_frames_per_call.recommended': int,
  'host.warmup_calls': int,
  'provenance.torch': str, 'provenance.date': str,
}
CONTROL = {'index': int, 'id': str, 'name': str, 'kind': str, 'default': NUM}
COMPONENT = {'index': int, 'kind': str, 'class': str, 'params_offset': int}
PARAM = {'id': str, 'default': NUM, 'min': OPT_NUM, 'max': OPT_NUM, 'unit': str, 'get': str, 'set': str}
PRIOR = {'kind': str, 'inputs': list, 'input_count': int, 'output_count': int, 'hop_samples': int,
         'frame_rate_hz': NUM, 'output_ids': list, 'ode_steps': dict, 'clock_div': dict}
PRIOR_INPUT = {'index': int, 'id': str, 'name': str, 'role': str, 'min': NUM, 'max': NUM, 'default': NUM}
LAYER = {'id': str, 'part': str, 'label': str, 'module': str, 'weight': str, 'kind': str, 'shape': list}
RANGE_KEYS = ('min', 'p1', 'p5', 'p50', 'p95', 'p99', 'max')
SYNTH_KINDS = ('sine_bank', 'noise_bands', 'noise', 'both', 'other')
PRIOR_KINDS = ('flow', 'discrete', 'mulaw')


def get(d, key):
  for k in key.split('.'):
    if not isinstance(d, dict) or k not in d: raise KeyError(key)
    d = d[k]
  return d


def typed(v, t):
  if t is NUM or t is OPT_NUM or (isinstance(t, tuple) and float in t):
    return isinstance(v, t) and not isinstance(v, bool)
  if t is int: return isinstance(v, int) and not isinstance(v, bool)
  return isinstance(v, t)


def keys(d, spec, where, errs):
  for k, t in spec.items():
    if k not in d or not typed(d[k], t): errs.append(f'{where}.{k}: {d.get(k)!r}, expected {t}')


def walk(m, path):
  for p in path.split('.'):
    m = getattr(m, p)
  return m


def load(path):
  extra = {k: '' for k in EXTRA}
  t = time.perf_counter()
  m = torch.jit.load(path, map_location='cpu', _extra_files=extra).eval()
  return m, extra, time.perf_counter() - t


def check(path):
  errs, notes = [], []
  m, extra, load_s = load(path)
  if not extra['model.json']: return ['missing extra file model.json: not a PLAUD model'], notes
  M = json.loads(extra['model.json'])
  if M.get('format') != FORMAT: return [f'format is {M.get("format")!r}, not {FORMAT!r}'], notes
  sv = M.get('schema_version')
  if not isinstance(sv, int) or sv < 1: return [f'bad schema_version {sv!r}'], notes
  if sv > SUPPORTED: return [f'schema_version {sv} is newer than this checker ({SUPPORTED}): refuse'], notes
  for k, t in MODEL.items():
    try:
      if not typed(get(M, k), t): errs.append(f'model.json {k}: {type(get(M, k)).__name__}, expected {t}')
    except KeyError:
      errs.append(f'model.json: missing {k}')
  for k in ('prior', 'terrain', 'controls.range_source', 'controls.analysis'):
    try: get(M, k)
    except KeyError: errs.append(f'model.json: missing {k} (null allowed)')
  if errs: return errs, notes
  A, C, S = M['audio'], M['controls'], M['synth']
  hop, ch, sr = A['hop_samples'], A['channels'], A['sample_rate_hz']
  if abs(A['frame_rate_hz'] - sr / hop) > 1e-9: errs.append('audio.frame_rate_hz != sample_rate_hz / hop_samples')
  if len(C['list']) != C['count']: errs.append(f'controls.list has {len(C["list"])} entries, count {C["count"]}')
  for i, c in enumerate(C['list']):
    keys(c, CONTROL, f'controls.list[{i}]', errs)
    if c.get('index') != i: errs.append(f'controls.list[{i}].index = {c.get("index")}')
    r = c.get('range')
    if r is not None and (not isinstance(r, dict) or any(not typed(r.get(k), NUM) for k in RANGE_KEYS)):
      errs.append(f'controls.list[{i}].range: {r!r}')
  if S['kind'] not in SYNTH_KINDS: errs.append(f'synth.kind {S["kind"]!r}')
  off = 0
  for i, c in enumerate(S['components']):
    keys(c, COMPONENT, f'synth.components[{i}]', errs)
    if c.get('params_offset') != off: errs.append(f'synth.components[{i}].params_offset {c.get("params_offset")} != {off}')
    n = c.get('count')
    if isinstance(n, int):
      off += n
      if c.get('freqs_hz') is not None and len(c['freqs_hz']) != n: errs.append(f'synth.components[{i}].freqs_hz length')
  if off != S['band_count']: errs.append(f'synth.band_count {S["band_count"]} != sum of component counts {off}')
  for i, p in enumerate(S['params']): keys(p, PARAM, f'synth.params[{i}]', errs)
  P = M['prior']
  if P is not None:
    keys(P, PRIOR, 'prior', errs)
    if P.get('kind') not in PRIOR_KINDS: errs.append(f'prior.kind {P.get("kind")!r}')
    if len(P.get('inputs', [])) != P.get('input_count'): errs.append('prior.inputs length != input_count')
    for i, x in enumerate(P.get('inputs', [])):
      keys(x, PRIOR_INPUT, f'prior.inputs[{i}]', errs)
      if x.get('index') != i: errs.append(f'prior.inputs[{i}].index')
    for k in ('ode_steps', 'clock_div'):
      o = P.get(k, {})
      if not isinstance(o.get('supported'), bool): errs.append(f'prior.{k}.supported')
      elif o['supported'] and any(not typed(o.get(kk), int) for kk in ('default', 'min', 'max')):
        errs.append(f'prior.{k}: default / min / max')
  T = M['terrain']
  terr = json.loads(extra['terrain.json']) if extra['terrain.json'] else None
  if (T is None) != (terr is None): errs.append('model.json terrain and the terrain.json extra file disagree')
  if T is not None and terr is not None:
    R = terr.get('resolution')
    for f in terr.get('feature_names', []):
      g = terr.get('features', {}).get(f)
      if not isinstance(g, list) or len(g) != R or any(len(r) != R for r in g): errs.append(f'terrain feature {f}: not {R}x{R}')
    if 'elevation' in terr and (len(terr['elevation']) != R): errs.append('terrain elevation: wrong size')
    for s in terr.get('styles', []):
      if not (0 <= s.get('x', -1) <= 1 and 0 <= s.get('y', -1) <= 1): errs.append(f'terrain style {s} outside [0,1]^2')
    if T.get('preview') and not extra['terrain_preview.png']: errs.append('terrain.preview named but no PNG in the file')
    if extra['terrain_preview.png'] and bytes(extra['terrain_preview.png'][:8]) != b'\x89PNG\r\n\x1a\n':
      errs.append('terrain_preview.png is not a PNG')
  if errs: return errs, notes
  # the module
  try:
    synth = m.synth
  except AttributeError:
    return ['submodule synth missing'], notes
  for me in ['decode', 'reset', 'params'] + (['encode', 'reset_encoder'] if S['encode'] else []):
    if not hasattr(synth, me): errs.append(f'synth.{me}() missing')
  for p in S['params']:
    if not hasattr(synth, p['get']) or not hasattr(synth, p['set']): errs.append(f'synth.{p["get"]} / {p["set"]} missing')
  if m.schema_version() != sv: errs.append(f'module schema_version() {m.schema_version()} != {sv}')
  if m.has_prior() != (P is not None): errs.append('module has_prior() disagrees with model.json prior')
  if P is not None:
    if not hasattr(m, 'prior'): return errs + ['submodule prior missing'], notes
    for me in ['forward', 'reset'] + [f'{g}_{k}' for k in ('ode_steps', 'clock_div') if P[k]['supported'] for g in ('get', 'set')]:
      if not hasattr(m.prior, me): errs.append(f'prior.{me}() missing')
  for i, L in enumerate(M['bend']['layers']):
    keys(L, LAYER, f'bend.layers[{i}]', errs)
    try:
      w = getattr(walk(m, L['module']), L['weight'])
      if list(w.shape) != L['shape']: errs.append(f'bend layer {L["id"]}: shape {list(w.shape)} != {L["shape"]}')
      if L.get('bias'):
        b = getattr(walk(m, L['module']), L['bias'])
        if list(b.shape) != L.get('bias_shape'): errs.append(f'bend layer {L["id"]}: bias shape')
    except (AttributeError, RuntimeError, KeyError) as e:
      errs.append(f'bend layer {L.get("id")}: not found ({e})')
  if errs: return errs, notes
  n = M['host']['decode_frames_per_call']['recommended']
  with torch.no_grad():
    synth.reset(); torch.manual_seed(0)
    x = torch.zeros(1, C['count'], n)
    for c in C['list']: x[0, c['index']] = c['default']
    y = synth.decode(x)
    if list(y.shape) != [1, ch, n * hop] or not torch.isfinite(y).all():
      errs.append(f'synth.decode: {list(y.shape)}, expected [1, {ch}, {n * hop}] and finite')
    if S['encode']:
      z = synth.encode(torch.zeros(1, ch, n * hop)); synth.reset()
      if list(z.shape) != [1, C['count'], n]: errs.append(f'synth.encode: {list(z.shape)}, expected [1, {C["count"]}, {n}]')
    out = None
    if P is not None:
      m.prior.reset(); torch.manual_seed(0)
      k = M['host']['prior_frames_per_call']['recommended']
      xp = torch.zeros(1, P['input_count'], k)
      for i in P['inputs']: xp[0, i['index']] = i['default']
      out = m.prior(xp)
      if list(out.shape) != [1, P['output_count'], k] or not torch.isfinite(out).all():
        errs.append(f'prior: {list(out.shape)}, expected [1, {P["output_count"]}, {k}] and finite')
      m.prior.reset()
    synth.reset()
  rms = float(y.pow(2).mean().sqrt())
  notes.append(f'{M["id"]} "{M["name"]}": schema {sv}, synth {S["kind"]} ({S["band_count"]} components: '
               + ', '.join(f'{c["kind"]} {c.get("count")}' for c in S['components'])
               + f'), {C["count"]} controls at {C["frame_rate_hz"]:g} Hz, {sr} Hz {ch} ch, prior '
               + (f'{P["kind"]} ({P["input_count"]} inputs)' if P else 'none')
               + f', terrain {"yes" if T else "no"}, {len(M["bend"]["layers"])} bend layers, torch '
               f'{M["provenance"]["torch"]}; load {load_s * 1000:.0f} ms; one decode at the defaults rms {rms:.3g}')
  return errs, notes


def pair(synth_path, prior_path):
  """The pairing check of the spec (same as ddsp/plaud_format.py check_pairing)."""
  _, a, _ = load(synth_path); _, b, _ = load(prior_path)
  sm, pm = json.loads(a['model.json']), json.loads(b['model.json'])
  p = pm.get('prior'); errs, warns = [], []
  if not p: return [f'{prior_path}: no prior'], []
  sc = sm['controls']
  if p['output_count'] != sc['count']: errs.append(f'prior gives {p["output_count"]} controls, synth takes {sc["count"]}')
  elif p['output_ids'] != [c['id'] for c in sc['list']]: errs.append('control order differs')
  if p['hop_samples'] != sm['audio']['hop_samples'] or pm['audio']['sample_rate_hz'] != sm['audio']['sample_rate_hz']:
    errs.append(f'control rate differs: prior {p["frame_rate_hz"]:g} Hz, synth {sc["frame_rate_hz"]:g} Hz')
  if not errs and p.get('output_range'):
    for c, r in zip(sc['list'], p['output_range']):
      t = c.get('range')
      if t and r and (r['p5'] < t['p1'] or r['p95'] > t['p99']):
        warns.append(f'{c["id"]}: prior p5-p95 {r["p5"]:.3g}..{r["p95"]:.3g} outside synth p1-p99 {t["p1"]:.3g}..{t["p99"]:.3g}')
  return errs, warns


def main(argv):
  if argv[:1] == ['--pair'] and len(argv) == 3:
    errs, warns = pair(argv[1], argv[2])
    print(('OK   ' if not errs else 'NO   ') + f'synth of {argv[1]} + prior of {argv[2]}')
    for e in errs: print('     - ' + e)
    for w in warns: print('     ~ ' + w)
    return 1 if errs else 0
  bad = 0
  for p in argv:
    try:
      errs, notes = check(p)
    except Exception as e:                       # a file that does not even load
      errs, notes = [f'{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ""}'], []
    print(('OK   ' if not errs else 'FAIL ') + p)
    for n in notes: print('     ' + n)
    for e in errs: print('     - ' + e)
    bad += bool(errs)
  return 1 if bad else 0


if __name__ == '__main__':
  if len(sys.argv) < 2: sys.exit(__doc__)
  sys.exit(main(sys.argv[1:]))
