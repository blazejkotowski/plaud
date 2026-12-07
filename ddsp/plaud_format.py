"""The PLAUD model format (`.plaud`): one self-contained file per model (spec: docs/PLAUD_MODEL_FORMAT.md; the shared
container rules: docs/MODEL_CONTAINER.md).

A `.plaud` file is a `torch.jit.save` zip with two TorchScript submodules, `synth` and (when the model has one) `prior`,
and its metadata as `_extra_files`: `model.json` (required), `terrain.json` and `terrain_preview.png` (optional).

`synth` wraps the compiled model that nn~ exports used to be (ScriptedDDSP, kept whole as `synth.core`, so
tools/plaud_to_legacy.py can write it back out as the old `.ts`); `prior` wraps the same compiled prior object that the
core holds (`synth.core.prior_model` and `prior.model` are one object, saved once). Each part gets a `reset()` that
clears its streaming state, so a player never has to know which buffers to zero.

  build_container(core)                       the scripted top module for a compiled ScriptedDDSP
  describe(core, ...)                         model.json for it
  write_plaud(core, out, meta, ...)           builds, saves under a temporary name, verifies against the reference,
                                              renames; writes nothing if a check fails
  read_plaud(path)                            (module, model.json dict, terrain dict or None, preview PNG bytes or None)
  check_pairing(synth_meta, prior_meta)       can the prior of one file drive the synth of another
"""
import datetime, hashlib, importlib.util, json, math, os, platform, socket, sys, tempfile, time
from typing import Any, Dict, List, Optional, Tuple

import torch

FORMAT = 'plaud-model'
SCHEMA_VERSION = 1
EXT = '.plaud'
MODEL_JSON = 'model.json'
TERRAIN_JSON = 'terrain.json'
TERRAIN_PNG = 'terrain_preview.png'
EXTRA_FILES = (MODEL_JSON, TERRAIN_JSON, TERRAIN_PNG)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Streaming state of the synth parts, by class: what reset() sets back. 'empty' = the synth re-creates the state on its
# next call (it does so whenever the batch size differs from the state's); 'zero' = zeroed in place; a list = assigned.
# The export refuses a model whose decode or encode changes a buffer that is neither here nor in CACHES, so a new kind of
# state cannot slip through without a reset.
STREAM_STATE = {
  'SineBankSynth': {'_theta': 'empty', '_a_prev': 'empty', '_fifo': 'empty', '_rng_prev': [-1, -1]},
  'StftSynth': {'_s_prev': 'empty', '_phi_prev': 'empty', '_tail': 'empty', '_rise_prev': 'empty', '_rng_prev': [-1, -1]},
  'BendableNoiseBandSynth': {'_merge_smooth': 'empty'},
  'SubbandSineSynth': {'_phases': 'empty', '_phases_initialized': False},   # its sine path (Shape > 0)
  'Decoder': {'_hidden_state': 'zero'},
  'DDSP': {'_tb_energy': 'empty'},                 # tonal_balance's energy follower
}
# Prior state that the prior's own reset_state() reads instead of clearing (the discrete prior starts its new phrase
# from the last pad style played): prior.reset() first puts back the value the file was saved with, so a reset is the
# same as a fresh load.
PRIOR_RESTORE = {'PriorDiscreteWrapper': ('_current_style',)}

# Values derived from the settings and kept between calls only to save work (keyed by the settings that made them):
# never reset, they are not state.
CACHES = {'_sel', '_table_sel', '_ws_cf', '_idx', '_w', '_M', '_last_y', '_last_mag', '_harm_idx', '_harm_w', '_harm_freq'}

# Runtime parameters of decode() (the nn~ attributes): range, unit, meaning. min / max None = not bounded by the code.
SYNTH_PARAMS = {
  'waveshaping': (0.0, 1.0, '', 'Shape: each oscillator morphs toward a square wave, the noise part is saturated; loudness held'),
  'limit_components': (0.0, 1.0, '', 'Simplify: fraction of the components removed (by limit_mode)'),
  'limit_mode': (0.0, 5.0, 'enum', 'which components Simplify removes: 0 loudest kept, 1 density, 2 lower, 3 higher, 4 peaks, 5 stochastic'),
  'spectral_roll': (0.0, 1.0, 'turns', 'turns the spectrum around itself by component index within the bend range; 1 = one full turn'),
  'spectral_stretch': (None, None, '', 'stretch; ignores the bend range; kept so old presets load, not for new interfaces'),
  'spectral_warp': (-2.0, 2.0, '', 'power curve on the position in the bend range, ends fixed; > 0 darker, < 0 brighter'),
  'bend_range_lo': (0.0, None, 'Hz', 'low edge of the bend range (max: audio.sample_rate_hz / 2)'),
  'bend_range_hi': (0.0, None, 'Hz', 'high edge of the bend range (max: audio.sample_rate_hz / 2; at or above it: to the top)'),
  'harmonise_amount': (0.0, 1.0, '', 'snap the components to the held notes'),
  'harmonise_notes': (0.0, 4095.0, 'bitmask', '12-bit pitch-class mask sent as a float (C = 1, C# = 2, ... B = 2048); 0 = off'),
  'harmonise_focus': (0.0, 1.0, '', '0 soft peaks, 1 one component per note'),
  'partial_merge': (0.0, 1.0, 'bool', 'Shape > 0: one retuned sine per spectral peak (1) or one per band (0)'),
  'tonal_balance': (-1.0, 1.0, '', '-1 only the noise part, 0 as trained, +1 only the oscillators; loudness kept (only with synth.kind "both")'),
  'postnet_mix': (0.0, 1.0, '', 'post-net strength, 0 = raw synth (only with synth.postnet)'),
  'noise_amplitude_attenuation': (None, None, '', 'inert: not used by decode()'),
  'sines_amplitude_attenuation': (None, None, '', 'inert: not used by decode()'),
}
for _k in range(12):
  SYNTH_PARAMS[f'harmonise_cents_{_k}'] = (None, None, 'cents', f'harmonise detune of pitch class {_k} (0 = C)')
PRIOR_PARAMS = ('ode_steps', 'clock_div')        # nn~ attributes of the core that belong to the prior

SYNTH_KIND = {'SineBankSynth': 'sine_bank', 'StftSynth': 'noise_stft', 'BendableNoiseBandSynth': 'noise_bands',
              'NoiseBandSynth': 'noise_bands'}
TONAL = {'sine_bank'}
NOISY = {'noise_stft', 'noise_bands'}

# Bend page: (part, path inside the core, weight, bias, label). The first ten that exist in the model are listed.
BEND_CANDIDATES = [
  ('synth', 'pretrained.decoder.input_features_bottleneck.6', 'weight', 'bias', 'decoder: loudness and brightness in'),
  ('synth', 'pretrained.decoder.input_latent_bottleneck.6', 'weight', 'bias', 'decoder: learned controls in'),
  ('synth', 'pretrained.decoder.gru', 'weight_ih_l0', 'bias_ih_l0', 'decoder GRU 1: input'),
  ('synth', 'pretrained.decoder.gru', 'weight_hh_l0', 'bias_hh_l0', 'decoder GRU 1: recurrent'),
  ('synth', 'pretrained.decoder.gru', 'weight_ih_l1', 'bias_ih_l1', 'decoder GRU 2: input'),
  ('synth', 'pretrained.decoder.inter_mlp.3', 'weight', 'bias', 'decoder MLP'),
  ('synth', 'pretrained.decoder.output_params', 'weight', 'bias', 'decoder out: component levels'),
  ('prior', 'flow.in_proj', 'weight', 'bias', 'flow prior: in'),
  ('prior', 'flow.blocks.3.conv1', 'weight', 'bias', 'flow prior: block 4'),
  ('prior', 'flow.blocks.9.conv2', 'weight', 'bias', 'flow prior: block 10'),
  ('prior', 'flow.out_proj', 'weight', 'bias', 'flow prior: out'),
  ('prior', 'compressor.decoder.input_proj', 'weight', 'bias', 'prior decoder: in'),
  ('prior', 'compressor.decoder.up_blocks.1', 'weight', 'bias', 'prior decoder: upsampling 2'),
  ('prior', 'compressor.decoder.output_proj', 'weight', 'bias', 'prior decoder: out'),
]


# ----------------------------------------------------------------------------------------------------------- container

def _has(mod, name):
  return mod._c.hasattr(name)


def _methods(mod):
  return set(mod._c._method_names())


def _child(mod, path):
  for p in path.split('.'):
    if not p: continue
    if not _has(mod, p): return None
    mod = getattr(mod, p)
  return mod


def _synths(core):
  out, i = [], 0
  while _has(core.pretrained.synths, str(i)):
    out.append(getattr(core.pretrained.synths, str(i))); i += 1
  return out


def _signature(mod, name):
  """'(self, float value) -> int' -> ('value: float', 'value', 'int')."""
  sch = mod._c._get_method(name).schema
  args = [a for a in sch.arguments if a.name != 'self']
  py = {'float': 'float', 'int': 'int', 'bool': 'bool', 'Tensor': 'torch.Tensor', 'str': 'str'}
  decl = ', '.join(f'{a.name}: {py.get(str(a.type), str(a.type))}' for a in args)
  call = ', '.join(a.name for a in args)
  ret = str(sch.returns[0].type) if sch.returns else 'None'
  ret = {'NoneType': 'None', 'Tensor': 'torch.Tensor', 'float': 'float', 'int': 'int', 'bool': 'bool',
         'str[]': 'List[str]'}.get(ret, ret)
  return decl, call, ret


def _descendants(mod, prefix=''):
  """(relative path, module) for mod and every submodule below it."""
  yield prefix, mod
  for n, c in mod.named_children():
    yield from _descendants(c, f'{prefix}.{n}' if prefix else n)


def _state_of(part):
  """(relative path, attribute, how) of the streaming state in one synth part (STREAM_STATE, by class)."""
  for rel, mod in _descendants(part):
    for attr, how in STREAM_STATE.get(mod.original_name, {}).items():
      if _has(mod, attr):
        yield rel, mod, attr, how


def _synth_source(core) -> Tuple[str, List[str]]:
  """Python source of the `synth` wrapper for this core, and the reset lines (for the spec / checks)."""
  meths = _methods(core)
  L = ['import torch', 'from typing import List', '', '',
       'class PlaudSynth(torch.nn.Module):',
       '  def __init__(self, core, parts: List[torch.nn.Module]):',
       '    super().__init__()',
       '    self.core = core']
  synths = _synths(core)
  for i in range(len(synths)):
    L.append(f'    self.part_{i} = parts[{i}]')
  L.append('')
  for name in ('decode', 'encode', 'reset_encoder'):
    if name in meths:
      decl, call, ret = _signature(core, name)
      L += ['  @torch.jit.export', f'  def {name}(self{", " + decl if decl else ""}) -> {ret}:',
            f'    return self.core.{name}({call})', '']
  params = sorted(m[4:] for m in meths if m.startswith('get_') and 'set_' + m[4:] in meths
                  and m[4:] not in PRIOR_PARAMS and m not in ('get_methods', 'get_attributes'))
  for p in params:
    for kind in ('get', 'set'):
      decl, call, ret = _signature(core, f'{kind}_{p}')
      L += ['  @torch.jit.export', f'  def {kind}_{p}(self{", " + decl if decl else ""}) -> {ret}:',
            f'    return self.core.{kind}_{p}({call})', '']
  reset = []
  for i, s in enumerate(synths):
    for rel, mod, attr, how in _state_of(s):
      tgt = f'self.part_{i}.{rel + "." if rel else ""}{attr}'
      v = getattr(mod, attr)
      if how == 'empty':
        reset.append(f'{tgt} = torch.zeros({", ".join(["0"] * max(1, v.dim()))}, dtype={v.dtype})')
      elif how == 'zero':
        reset.append(f'{tgt}.zero_()')
      else:
        reset.append(f'{tgt} = {how!r}')
  for path in ('pretrained', 'pretrained.decoder'):
    mod = _child(core, path)
    for attr, how in STREAM_STATE.get(mod.original_name, {}).items():
      if not _has(mod, attr): continue
      v = getattr(mod, attr)
      if how == 'empty':
        reset.append(f'self.core.{path}.{attr} = torch.zeros({", ".join(["0"] * v.dim())}, dtype={v.dtype})')
      else:
        reset.append(f'self.core.{path}.{attr}.zero_()')
  if 'reset_encoder' in meths:
    reset.append('self.core.reset_encoder()')
  L += ['  @torch.jit.export', '  def reset(self):',
        '    """Clears the streaming state (decoder GRU, oscillator phases, overlap tails, encoder history)."""']
  L += ['    ' + r for r in reset] or ['    pass']
  L += ['', '  @torch.jit.export', '  def params(self) -> List[str]:',
        f'    return {params!r}', '']
  return '\n'.join(L) + '\n', reset


def _prior_source(core) -> str:
  pm = core.prior_model
  pmeths = _methods(pm)
  uses_options = 'set_options' in pmeths and 'set_options' in core.prior.code
  has_ode = _has(core, 'ode_steps') and 'get_ode_steps' in _methods(core)
  has_div = _has(core, 'clock_div') and 'get_clock_div' in _methods(core)
  restore = [a for a in PRIOR_RESTORE.get(pm.original_name, ()) if _has(pm, a)]
  L = ['import torch', 'from typing import List, Tuple', '', '',
       'class PlaudPrior(torch.nn.Module):',
       '  def __init__(self, model, ode_steps: float, clock_div: float):',
       '    super().__init__()',
       '    self.model = model',]
  L += [f'    self.register_buffer("_saved{a}", model.{a}.clone())' for a in restore]
  L += [
       '    self.ode_steps: Tuple[float] = (ode_steps,)',
       '    self.clock_div: Tuple[float] = (clock_div,)',
       '',
       '  def forward(self, x: torch.Tensor) -> torch.Tensor:']
  if uses_options:
    L.append('    self.model.set_options(int(self.ode_steps[0]), int(self.clock_div[0]))')
  L += ['    return self.model(x)', '',
        '  @torch.jit.export', '  def reset(self):',
        '    """Clears the streaming state: the next call starts a new phrase (as after loading)."""']
  if 'reset_state' not in pmeths:
    raise SystemExit(f'{pm.original_name}: no reset_state(); a prior without a known reset cannot be packaged')
  L += [f'    self.model.{a}.copy_(self._saved{a})' for a in restore]
  L += ['    self.model.reset_state()', '']
  for p, has in (('ode_steps', has_ode), ('clock_div', has_div)):
    if has:
      L += ['  @torch.jit.export', f'  def get_{p}(self) -> float:', f'    return self.{p}[0]', '',
            '  @torch.jit.export', f'  def set_{p}(self, value: float) -> int:', f'    self.{p} = (value,)',
            '    return 0', '']
  return '\n'.join(L) + '\n'


TOP_SOURCE = '''import torch


class PlaudModel(torch.nn.Module):
  def __init__(self, synth, prior):
    super().__init__()
    self.synth = synth
    if prior is not None:
      self.prior = prior

  @torch.jit.export
  def schema_version(self) -> int:
    return {version}

  @torch.jit.export
  def has_prior(self) -> bool:
    return {has_prior}
'''


def _import_source(src: str, name: str, tmp: str):
  path = os.path.join(tmp, name + '.py')
  with open(path, 'w') as f:
    f.write(src)
  spec = importlib.util.spec_from_file_location(name, path)
  mod = importlib.util.module_from_spec(spec)
  sys.modules[name] = mod
  spec.loader.exec_module(mod)
  return mod


def build_container(core) -> torch.jit.ScriptModule:
  """The `.plaud` top module for a compiled ScriptedDDSP (a loaded `.ts`, or torch.jit.script of one)."""
  has_prior = core.prior_model.original_name not in ('FakePrior',)
  tag = hashlib.sha1(str(time.time()).encode()).hexdigest()[:10]
  with tempfile.TemporaryDirectory() as tmp:
    ssrc, _ = _synth_source(core)
    S = _import_source(ssrc, f'plaud_synth_{tag}', tmp)
    synth = S.PlaudSynth(core, _synths(core))
    prior = None
    if has_prior:
      P = _import_source(_prior_source(core), f'plaud_prior_{tag}', tmp)
      ode = float(core.ode_steps[0]) if _has(core, 'ode_steps') else 0.0
      div = float(core.clock_div[0]) if _has(core, 'clock_div') else 1.0
      prior = P.PlaudPrior(core.prior_model, ode, div)
    T = _import_source(TOP_SOURCE.format(version=SCHEMA_VERSION, has_prior=has_prior), f'plaud_top_{tag}', tmp)
    return torch.jit.script(T.PlaudModel(synth, prior))


# ------------------------------------------------------------------------------------------------------------ metadata

def _f(x):
  return float(x) if x is not None else None


def _round(v, n=6):
  return float(f'{float(v):.{n}g}')


def _ranges(x: torch.Tensor) -> List[Dict[str, float]]:
  """x [C, N] -> per row {min, p1, p5, p50, p95, p99, max}."""
  qs = torch.tensor([0.01, 0.05, 0.5, 0.95, 0.99], dtype=torch.float64)
  out = []
  for r in x.double():
    if r.numel() > 2_000_000:
      r = r[torch.randperm(r.numel(), generator=torch.Generator().manual_seed(0))[:2_000_000]]
    q = torch.quantile(r, qs)
    out.append({'min': _round(r.min()), 'p1': _round(q[0]), 'p5': _round(q[1]), 'p50': _round(q[2]),
                'p95': _round(q[3]), 'p99': _round(q[4]), 'max': _round(r.max())})
  return out


def resolve(rel: Optional[str], anchor: str) -> Optional[str]:
  """A path a training run recorded relative to its working directory (the repository root): as it is, or relative to
  a parent directory of `anchor` (a file it wrote)."""
  if not rel: return None
  if os.path.isabs(rel) or os.path.exists(rel):
    return rel if os.path.exists(rel) else None
  d = os.path.dirname(os.path.abspath(anchor))
  while d != os.path.dirname(d):
    if os.path.exists(os.path.join(d, rel)): return os.path.join(d, rel)
    d = os.path.dirname(d)
  return None


def flow_training_ranges(flow_ckpt: str) -> Optional[torch.Tensor]:
  """The de-standardised training controls [C, N] of a flow prior, from its checkpoint's control cache."""
  ck = torch.load(flow_ckpt, map_location='cpu', weights_only=False)
  cache = resolve((ck.get('args') or {}).get('cache'), flow_ckpt)
  if cache is None:
    return None
  c = torch.load(cache, map_location='cpu', weights_only=False)
  trajs = c['trajs']
  xs = [torch.as_tensor(t).float() for t in (trajs if isinstance(trajs, (list, tuple)) else [trajs])]
  xs = [x if x.shape[0] == len(ck['mean']) else x.T for x in xs]
  return torch.cat(xs, -1)


def prior_output_ranges(core, seconds: float = 120.0, seed: int = 0) -> torch.Tensor:
  """What the prior generates [C, N]: `seconds` of output, the pad walked over a 4 x 4 grid, every other input at its
  default. A measure of the prior, not of the training data: used when the training controls are not at hand."""
  pm = core.prior_model
  pin, hop = int(core.prior_params[0]), int(core.prior_params[3])
  fps = float(core.pretrained.fs) / hop
  layout = prior_inputs(core)
  base = torch.zeros(1, pin, 32)
  for i in layout:
    base[:, i['index']] = i['default']
  n_calls = max(16, int(seconds * fps / 32))
  outs = []
  torch.manual_seed(seed)
  pm.reset_state()
  ix = {i['id']: i['index'] for i in layout}
  with torch.no_grad():
    for k in range(n_calls):
      x = base.clone()
      cell = (k * 16) // n_calls
      if 'style_x' in ix:
        x[:, ix['style_x']] = 0.125 + 0.25 * (cell % 4); x[:, ix['style_y']] = 0.125 + 0.25 * (cell // 4)
      outs.append(core.prior(x)[0])
  pm.reset_state()
  return torch.cat(outs, -1)


def prior_inputs(core) -> List[Dict[str, Any]]:
  """The prior's inputs (channels of its x [1, C, n]), in order, with ranges and defaults."""
  pm = core.prior_model
  name = pm.original_name
  g = lambda a, d=None: pm._c.getattr(a) if _has(pm, a) else d
  L: List[Dict[str, Any]] = []
  lfo = int(g('lfo_in_dim', 0))

  def add(id_, label, lo, hi, default, role, note=''):
    L.append({'index': len(L), 'id': id_, 'name': label, 'role': role, 'min': lo, 'max': hi, 'default': default,
              **({'note': note} if note else {})})

  if name == 'FlowPriorWrapper':
    for k in range(lfo):
      add(f'lfo_{k + 1}', f'LFO {k + 1}', -1.0, 1.0, 0.0, 'lfo', 'inert: the flow prior has no LFO conditioning')
    add('style_x', 'Style X', 0.0, 1.0, 0.5, 'pad', 'read at chunk starts; the pad covers the 5-95% range of training styles')
    add('style_y', 'Style Y', 0.0, 1.0, 0.5, 'pad', 'read at chunk starts')
    add('temperature', 'Temperature', 0.3, 2.0, 1.0, 'temperature', 'scale of the starting noise; 1 = as trained; <= 0 reads as 1')
    add('style_cfg', 'Style CFG', 1.0, 3.0, 1.0, 'cfg', '1 = off (and half the cost); <= 0 reads as 1')
    add('smoothing', 'Smoothing', 0.0, 0.95, 0.0, 'smoothing', 'one-pole low-pass on every output control; clamped to 0.95')
    add('reseed', 'Reseed Trigger', 0.0, 1.0, 0.0, 'trigger', 'rising edge through 0.5: the next chunk starts without the past')
    if int(g('prior_in_channels', 0)) > len(L):
      add('repetition', 'Repetition', 0.0, 1.0, 0.0, 'repetition', "anti-stasis: each chunk pushed away from its context's mean")
  elif name == 'PriorDiscreteWrapper':
    for k in range(lfo):
      cd = int(g('cond_dim', 0))
      add(f'lfo_{k + 1}', f'LFO {k + 1}', -1.0, 1.0, 0.0, 'lfo', '' if k < cd else 'inert: not used by this model')
    if bool(g('use_map', False)):
      st = bool(g('use_style', False))
      add('style_x' if st else 'territory_x', 'Style X' if st else 'Territory X', 0.0, 1.0, 0.5, 'pad')
      add('style_y' if st else 'territory_y', 'Style Y' if st else 'Territory Y', 0.0, 1.0, 0.5, 'pad')
    add('temperature', 'Temperature', 0.3, 2.0, 1.0, 'temperature', 'sampling temperature')
    if bool(g('use_cfg', False)):
      add('style_cfg', 'Style CFG' if bool(g('use_style', False)) else 'CFG Strength', 1.0, 3.0, 1.0, 'cfg', '1 = off')
    if bool(g('use_feat_smooth', False)):
      add('smoothing', 'Smoothing', 0.0, 0.95, 0.0, 'smoothing', 'one-pole low-pass on the feature controls (clamped to 0.999)')
    if bool(g('use_reseed', False)):
      add('reseed', 'Reseed Trigger', 0.0, 1.0, 0.0, 'trigger', 'rising edge through 0.5 re-anchors to a fresh phrase')
  else:
    raise SystemExit(f'prior {name}: unknown input layout')
  pin = int(core.prior_params[0])
  if len(L) != pin:
    raise SystemExit(f'prior {name}: derived {len(L)} inputs, the model takes {pin}')
  return L


def _sha256(path, cache={}):
  if path in cache: return cache[path]
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for b in iter(lambda: f.read(1 << 20), b''):
      h.update(b)
  cache[path] = h.hexdigest()
  return cache[path]


def synth_info(core) -> Dict[str, Any]:
  P = core.pretrained
  fs = int(P.fs)
  comps, off = [], 0
  for i, s in enumerate(_synths(core)):
    kind = SYNTH_KIND.get(s.original_name, s.original_name)
    c: Dict[str, Any] = {'index': i, 'kind': kind, 'class': s.original_name}
    if s.original_name == 'SineBankSynth':
      f = s._freqs.double()
      c.update(count=int(f.numel()), freqs_hz=[_round(v, 7) for v in f.tolist()])
    elif s.original_name == 'StftSynth':
      n_fft = int(s._window.numel())
      n = int(s._bin_omega.numel()) if _has(s, '_bin_omega') else n_fft // 2 + 1
      c.update(count=n, n_fft=n_fft, freqs_hz=[_round(k * fs / n_fft, 7) for k in range(n)])
    elif _has(s, '_sine_synth') and _has(s._sine_synth, '_base_freqs'):
      f = s._sine_synth._base_freqs.double().flatten()
      c.update(count=int(f.numel()), freqs_hz=[_round(v, 7) for v in f.tolist()])
    else:
      c.update(count=None, freqs_hz=None)
    c['params_offset'] = off
    off += c['count'] or 0
    comps.append(c)
  kinds = {c['kind'] for c in comps}
  if kinds & TONAL and kinds & NOISY: kind = 'both'
  elif kinds <= TONAL: kind = 'sine_bank'
  elif kinds == {'noise_bands'}: kind = 'noise_bands'
  elif kinds <= NOISY: kind = 'noise'
  else: kind = 'other'
  return {'kind': kind, 'components': comps, 'band_count': off,
          'tonal_balance': kind == 'both' and 'get_tonal_balance' in _methods(core),
          'postnet': bool(core.has_stage2) if _has(core, 'has_stage2') else core.stage2.original_name != 'Identity',
          'encode': 'encode' in _methods(core) and P.encoder is not None if _has(P, 'encoder') else False}


def _param_list(core) -> List[Dict[str, Any]]:
  meths = _methods(core)
  out = []
  fs = int(core.pretrained.fs)
  for p in sorted(m[4:] for m in meths if m.startswith('get_') and 'set_' + m[4:] in meths
                  and m[4:] not in PRIOR_PARAMS and m not in ('get_methods', 'get_attributes')):
    lo, hi, unit, desc = SYNTH_PARAMS.get(p, (None, None, '', ''))
    if p.startswith('bend_range'): hi = fs / 2.0
    out.append({'id': p, 'default': float(getattr(core, p)[0]), 'min': lo, 'max': hi, 'unit': unit,
                'description': desc, 'get': f'get_{p}', 'set': f'set_{p}'})
  return out


def bend_layers(core) -> List[Dict[str, Any]]:
  out = []
  for part, path, w, b, label in BEND_CANDIDATES:
    base = core if part == 'synth' else core.prior_model
    mod = _child(base, path)
    if mod is None or not _has(mod, w): continue
    W = getattr(mod, w)
    if not isinstance(W, torch.Tensor) or W.dim() < 2: continue
    B = getattr(mod, b) if b and _has(mod, b) and isinstance(getattr(mod, b), torch.Tensor) else None
    kind = {'Linear': 'linear', 'Conv1d': 'conv1d', 'ConvTranspose1d': 'conv_transpose1d', 'GRU': 'gru'}.get(
      mod.original_name, mod.original_name)
    if kind == 'gru': kind = 'gru_recurrent' if 'hh' in w else 'gru_input'
    prefix = 'synth.core.' if part == 'synth' else 'prior.model.'
    out.append({'id': f'{part}.{path}.{w}', 'part': part, 'label': label, 'module': prefix + path, 'weight': w,
                'bias': b if B is not None else None, 'kind': kind, 'shape': list(W.shape),
                'bias_shape': list(B.shape) if B is not None else None,
                'ranges': None})
    if len(out) == 10: break
  return out


def control_list(core, sidecar_controls: Optional[dict]) -> List[Dict[str, Any]]:
  P = core.pretrained
  nl = int(P.latent_size)
  nf = int(core.decode_params[0]) - nl
  names = list((sidecar_controls or {}).get('decode_inputs') or [])
  feats = {f['name']: f for f in (sidecar_controls or {}).get('features', [])}
  out = []
  for i in range(nf + nl):
    src = names[i] if i < len(names) else (['loudness', 'centroid'] + [f'feature_{k}' for k in range(2, nf)])[i] \
      if i < nf else f'latent_{i - nf}'
    if i < nf:
      id_ = {'centroid': 'brightness'}.get(src, src)
      f = feats.get(src, {})
      unit = '0 = the corpus 5th percentile of its analysis, 1 = its 95th (values outside occur)' if f else ''
      out.append({'index': i, 'id': id_, 'name': id_, 'kind': 'feature', 'source': src,
                  'analysis': f.get('function'), 'unit': unit})
    else:
      k = i - nf + 1
      out.append({'index': i, 'id': f'learned_{k}', 'name': f'learned {k}', 'kind': 'latent', 'source': src,
                  'analysis': 'encoder mean', 'unit': "the encoder's latent units"})
  return out


def describe(core, *, model_id: str, name: str, description: Optional[str] = None,
             sidecar: Optional[dict] = None, terrain: Optional[dict] = None, has_preview: bool = False,
             ranges: Optional[torch.Tensor] = None, ranges_source: Optional[str] = None,
             provenance: Optional[dict] = None) -> Dict[str, Any]:
  """model.json for a compiled ScriptedDDSP. `sidecar` = the old <name>.json (its "controls" are kept);
  `ranges` [C, N] = control values to take the training ranges from (`ranges_source` says what they are)."""
  P = core.pretrained
  dp = [int(v) for v in core.decode_params]
  C, hop, ch = dp[0], dp[1], dp[2]
  sr = int(round(float(P.fs) * float(core.resample_ratio))) if _has(core, 'resample_ratio') else int(P.fs)
  side_controls = (sidecar or {}).get('controls')
  controls = control_list(core, side_controls)
  if ranges is not None:
    for c, r in zip(controls, _ranges(ranges)):
      c['range'] = r
      c['default'] = r['p50']
  else:
    for c in controls:
      c['range'] = None; c['default'] = 0.5 if c['kind'] == 'feature' else 0.0
  has_prior = core.prior_model.original_name != 'FakePrior'
  meta: Dict[str, Any] = {
    'format': FORMAT, 'schema_version': SCHEMA_VERSION, 'id': model_id, 'name': name,
    **({'description': description} if description else {}),
    'audio': {'sample_rate_hz': sr, 'channels': ch, 'hop_samples': hop, 'frame_rate_hz': sr / hop},
    'controls': {'count': C, 'frame_rate_hz': sr / hop, 'list': controls, 'range_source': ranges_source,
                 'analysis': side_controls},
    'synth': {**synth_info(core), 'params': _param_list(core),
              'randomness': "decode() draws noise from libtorch's global CPU generator"},
    'prior': None,
    'terrain': None,
    'bend': {'layers': bend_layers(core), 'ranges_measured': False},
    'host': {'decode_frames_per_call': {'min': 1, 'recommended': 32},
             'prior_frames_per_call': {'min': 1, 'recommended': 32},
             'warmup_calls': 3},
    'provenance': provenance or {},
  }
  if has_prior:
    pm = core.prior_model
    pp = [int(v) for v in core.prior_params]
    kind = {'FlowPriorWrapper': 'flow', 'PriorDiscreteWrapper': 'discrete', 'PriorWrapper': 'mulaw'}.get(
      pm.original_name, pm.original_name)
    inputs = prior_inputs(core)
    pr: Dict[str, Any] = {
      'kind': kind, 'class': pm.original_name, 'inputs': inputs, 'input_count': pp[0], 'output_count': pp[2],
      'hop_samples': pp[3], 'frame_rate_hz': sr / pp[3],
      'output_ids': [c['id'] for c in controls],
      'output_range': [c['range'] for c in controls] if ranges is not None else None,
      'randomness': "draws from libtorch's global CPU generator",
      'ode_steps': {'supported': False}, 'clock_div': {'supported': False},
    }
    if kind == 'flow':
      pr.update(chunk_frames=int(pm.hop), context_frames=int(pm.context), crossfade_frames=int(pm.xfade),
                latency_frames=int(pm.hop),
                ode_steps={'supported': True, 'default': int(core.ode_steps[0]), 'min': 1, 'max': 64,
                           'applies': 'from the next chunk'},
                clock_div={'supported': True, 'default': int(core.clock_div[0]), 'min': 1, 'max': 64,
                           'unit': 'frames each generated control is held'})
    elif kind == 'discrete':
      g = lambda a, d=None: pm._c.getattr(a) if _has(pm, a) else d
      pr.update(chunk_frames=int(g('compression_ratio', 0)) or None, context_frames=int(g('max_len', 0)) or None,
                pad={'kind': 'style' if bool(g('use_style', False)) else 'territory',
                     'count': int(g('num_territories', 0))})
    meta['prior'] = pr
  if terrain is not None:
    meta['terrain'] = {'file': TERRAIN_JSON, 'preview': TERRAIN_PNG if has_preview else None,
                       'resolution': terrain.get('resolution'), 'orientation': terrain.get('orientation'),
                       'pad': (terrain.get('generation') or {}).get('pad'),
                       'features': terrain.get('feature_names'), 'styles': len(terrain.get('styles') or []),
                       'generation': terrain.get('generation')}
  meta['provenance'].setdefault('torch', torch.__version__)
  meta['provenance'].setdefault('date', datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat())
  meta['provenance'].setdefault('exporter', 'ddsp/plaud_format.py')
  meta['provenance'].setdefault('python', platform.python_version())
  meta['provenance'].setdefault('host', socket.gethostname())
  return meta


def terrain_only(sidecar: Optional[dict]) -> Optional[dict]:
  """The terrain part of an old <name>.json (everything but "controls"), or None without one."""
  if not sidecar or 'features' not in sidecar:
    return None
  return {k: v for k, v in sidecar.items() if k != 'controls'}


# ------------------------------------------------------------------------------------------------------------- pairing

def check_pairing(synth_meta: dict, prior_meta: dict) -> Tuple[bool, List[str], List[str]]:
  """Can the prior of `prior_meta`'s file drive the synth of `synth_meta`'s file? -> (ok, errors, warnings).
  Errors: no prior, a different control count, control order or control rate. Warnings: the prior's output range
  reaches outside the synth's training range (the pairing still plays: a loose style transfer)."""
  errs, warns = [], []
  p = prior_meta.get('prior')
  if not p:
    return False, [f'{prior_meta.get("id")}: no prior'], []
  sc = synth_meta['controls']
  if p['output_count'] != sc['count']:
    errs.append(f'prior gives {p["output_count"]} controls, synth takes {sc["count"]}')
  elif p['output_ids'] != [c['id'] for c in sc['list']]:
    errs.append(f'control order differs: prior {p["output_ids"]}, synth {[c["id"] for c in sc["list"]]}')
  if p['hop_samples'] != synth_meta['audio']['hop_samples'] or \
     prior_meta['audio']['sample_rate_hz'] != synth_meta['audio']['sample_rate_hz']:
    errs.append(f'control rate differs: prior {p["frame_rate_hz"]} Hz, synth {sc["frame_rate_hz"]} Hz')
  if not errs and p.get('output_range'):
    for c, r in zip(sc['list'], p['output_range']):
      t = c.get('range')
      if t and r and (r['p5'] < t['p1'] or r['p95'] > t['p99']):
        warns.append(f'{c["id"]}: prior p5-p95 {r["p5"]:.3g}..{r["p95"]:.3g} outside synth p1-p99 {t["p1"]:.3g}..{t["p99"]:.3g}')
  return not errs, errs, warns


# ------------------------------------------------------------------------------------------------------- read / write

def read_plaud(path: str, map_location='cpu'):
  extra = {k: '' for k in EXTRA_FILES}
  m = torch.jit.load(path, map_location=map_location, _extra_files=extra).eval()
  meta = json.loads(extra[MODEL_JSON]) if extra[MODEL_JSON] else None
  terr = json.loads(extra[TERRAIN_JSON]) if extra[TERRAIN_JSON] else None
  png = bytes(extra[TERRAIN_PNG]) if extra[TERRAIN_PNG] else None
  return m, meta, terr, png


def _check_module():
  spec = importlib.util.spec_from_file_location('check_plaud', os.path.join(ROOT, 'tools', 'check_plaud.py'))
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def _diff(a, b):
  if a.shape != b.shape: return float('inf')
  return float((a.double() - b.double()).abs().max()) if a.numel() else 0.0


def _state_buffers(core):
  """Buffers decode()/encode() change, from a fresh copy, with and without bends; split into known / unknown."""
  bufs = lambda: {k: v.clone() for k, v in core.named_buffers()}
  attrs = []
  for p in ('waveshaping', 'spectral_roll', 'spectral_warp', 'bend_range_lo', 'bend_range_hi', 'harmonise_amount',
            'harmonise_notes', 'tonal_balance', 'limit_components'):
    if 'set_' + p in _methods(core): attrs.append(p)
  C = int(core.decode_params[0])
  before = bufs()
  g = torch.Generator().manual_seed(1)
  with torch.no_grad():
    core.decode(torch.rand(1, C, 8, generator=g))
    vals = {'waveshaping': .5, 'spectral_roll': .3, 'spectral_warp': .5, 'bend_range_lo': 200., 'bend_range_hi': 2000.,
            'harmonise_amount': 1., 'harmonise_notes': 145., 'tonal_balance': .3, 'limit_components': .3}
    old = {p: float(getattr(core, p)[0]) for p in attrs}
    for p in attrs: getattr(core, 'set_' + p)(vals[p])
    core.decode(torch.rand(1, C, 8, generator=g))
    for p in attrs: getattr(core, 'set_' + p)(old[p])
    if 'encode' in _methods(core) and core.pretrained.encoder is not None:
      ch = int(core.encode_params[0])
      core.encode(torch.randn(1, ch, int(core.decode_params[1]) * 8, generator=g) * 0.1)
  after = bufs()
  changed = [k for k in before if before[k].shape != after[k].shape or not torch.equal(before[k], after[k])]
  known = set()
  for i, s in enumerate(_synths(core)):
    for rel, _, a, _ in _state_of(s): known.add(f'pretrained.synths.{i}.{rel + "." if rel else ""}{a}')
  for path in ('pretrained', 'pretrained.decoder'):
    for a in STREAM_STATE.get(_child(core, path).original_name, {}): known.add(f'{path}.{a}')
  known |= {'_enc_audio', '_enc_hidden', '_enc_hist', '_feat_hist', '_lat_delay'}
  unknown = [k for k in changed if k not in known and k.split('.')[-1] not in CACHES and not k.startswith('prior_model.')]
  return changed, unknown


def _controls_seq(meta, n_calls, frames, seed):
  g = torch.Generator().manual_seed(seed)
  C = meta['controls']['count']
  out = []
  for k in range(n_calls):
    x = torch.zeros(1, C, frames)
    for c in meta['controls']['list']:
      r = c.get('range')
      lo, hi = (r['p5'], r['p95']) if r else ((0.0, 1.0) if c['kind'] == 'feature' else (-1.5, 1.5))
      t = torch.linspace(0, 1, frames) + k
      x[0, c['index']] = lo + (hi - lo) * (0.5 + 0.45 * torch.sin(2 * math.pi * t / (5 + c['index'])))
    out.append(x + 0.02 * torch.randn(1, C, frames, generator=g))
  return out


def _prior_seq(meta, n_calls, frames):
  ins = meta['prior']['inputs']
  seq = []
  for k in range(n_calls):
    x = torch.zeros(1, len(ins), frames)
    for i in ins:
      x[:, i['index']] = i['default']
    for i in ins:
      if i['role'] == 'pad':
        x[:, i['index']] = 0.5 + 0.4 * math.sin(k / 3.0 + i['index'])
      if i['id'] == 'style_cfg' and 8 <= k < 12:
        x[:, i['index']] = 1.5
      if i['id'] == 'smoothing' and 12 <= k < 16:
        x[:, i['index']] = 0.5
      if i['id'] == 'temperature' and k >= 16:
        x[:, i['index']] = 0.8
      if i['id'] == 'reseed' and k == 20:
        x[:, i['index'], frames // 2:] = 1.0
    seq.append(x)
  return seq


def verify(path: str, reference: str, terrain: Optional[dict] = None, png: Optional[bytes] = None,
           quick: bool = False) -> Tuple[Dict[str, Any], List[str]]:
  """Checks a written .plaud against the reference (the same compiled model as a plain .ts): the checker, then
  synth.decode / encode and prior.forward on fixed inputs (with bends, ode_steps and clock_div changes), reset(), and the
  extra files. Returns (results, failures)."""
  res: Dict[str, Any] = {}
  fails: List[str] = []
  chk = _check_module()
  errs, notes = chk.check(path)
  res['check_plaud'] = notes
  fails += [f'check_plaud: {e}' for e in errs]
  if errs:
    return res, fails
  t0 = time.perf_counter()
  m, meta, terr, prev = read_plaud(path)
  res['load_s'] = round(time.perf_counter() - t0, 3)
  if terrain is not None and terr != terrain: fails.append('terrain.json differs from the source terrain')
  if png is not None and prev != png: fails.append('terrain_preview.png differs from the source PNG')
  calls = 8 if quick else 24

  def fresh():
    return torch.jit.load(path, map_location='cpu').eval(), torch.jit.load(reference, map_location='cpu').eval()

  with torch.no_grad():
    # decode, as loaded (the file's own state), then with bends
    new, old = fresh()
    seq = _controls_seq(meta, calls, 32, 0)
    torch.manual_seed(0); a = torch.cat([new.synth.decode(x) for x in seq], -1)
    torch.manual_seed(0); b = torch.cat([old.decode(x) for x in seq], -1)
    res['decode_max_diff'] = _diff(a, b)
    bends = {'waveshaping': .6, 'spectral_roll': .3, 'spectral_warp': .7, 'bend_range_lo': 150., 'bend_range_hi': 3000.,
             'harmonise_amount': .8, 'harmonise_notes': 145., 'tonal_balance': .4, 'limit_components': .2}
    bends = {k: v for k, v in bends.items() if hasattr(new.synth, 'set_' + k)}
    for k, v in bends.items():
      getattr(new.synth, 'set_' + k)(v); getattr(old, 'set_' + k)(v)
      if abs(getattr(new.synth, 'get_' + k)() - v) > 1e-6: fails.append(f'synth.set_{k} did not take')
    torch.manual_seed(1); a = torch.cat([new.synth.decode(x) for x in seq], -1)
    torch.manual_seed(1); b = torch.cat([old.decode(x) for x in seq], -1)
    res['decode_bent_max_diff'] = _diff(a, b)
    res['bends_tested'] = sorted(bends)
    # encode
    if meta['synth']['encode']:
      g = torch.Generator().manual_seed(2)
      ch = meta['audio']['channels']
      aud = [torch.randn(1, ch, meta['audio']['hop_samples'] * 32, generator=g) * 0.1 for _ in range(calls // 2)]
      new, old = fresh()
      a = torch.cat([new.synth.encode(x) for x in aud], -1); b = torch.cat([old.encode(x) for x in aud], -1)
      res['encode_max_diff'] = _diff(a, b)
    # prior
    if meta['prior']:
      new, old = fresh()
      pseq = _prior_seq(meta, calls, 32)
      for k in ('ode_steps', 'clock_div'):
        if meta['prior'][k]['supported']:
          if abs(new.prior.__getattr__('get_' + k)() - old.__getattr__('get_' + k)()) > 0:
            fails.append(f'prior {k} default differs from the reference')
      torch.manual_seed(3); a = torch.cat([new.prior(x) for x in pseq], -1)
      torch.manual_seed(3); b = torch.cat([old.prior(x) for x in pseq], -1)
      res['prior_max_diff'] = _diff(a, b)
      if meta['prior']['ode_steps']['supported']:
        new.prior.set_ode_steps(12.0); old.set_ode_steps(12.0); new.prior.set_clock_div(4.0); old.set_clock_div(4.0)
        torch.manual_seed(4); a = torch.cat([new.prior(x) for x in pseq], -1)
        torch.manual_seed(4); b = torch.cat([old.prior(x) for x in pseq], -1)
        res['prior_options_max_diff'] = _diff(a, b)
      if not torch.isfinite(a).all(): fails.append('prior output not finite')
    # reset(): erases every trace of the past, never touches weights
    new, ref = fresh()
    weights = {k: v.clone() for k, v in new.named_parameters()}
    seq2 = _controls_seq(meta, 6, 32, 7)
    for x in seq2[:3]: new.synth.decode(x)
    new.synth.reset(); torch.manual_seed(5); a = torch.cat([new.synth.decode(x) for x in seq], -1)
    new2 = torch.jit.load(path, map_location='cpu').eval()
    for x in seq2[3:]: new2.synth.decode(x * 0.5)
    new2.synth.reset(); torch.manual_seed(5); b = torch.cat([new2.synth.decode(x) for x in seq], -1)
    res['synth_reset_max_diff'] = _diff(a, b)
    if meta['prior']:
      pseq = _prior_seq(meta, 8, 32)
      torch.manual_seed(6)
      for x in pseq[:4]: new.prior(x)
      new.prior.reset(); torch.manual_seed(7); a = torch.cat([new.prior(x) for x in pseq], -1)
      for x in pseq[4:]: new2.prior(x)
      new2.prior.reset(); torch.manual_seed(7); b = torch.cat([new2.prior(x) for x in pseq], -1)
      res['prior_reset_max_diff'] = _diff(a, b)
    moved = [k for k, v in new.named_parameters() if not torch.equal(v, weights[k])]
    if moved: fails.append(f'reset() changed weights: {moved[:3]}')
  for k in ('decode_max_diff', 'decode_bent_max_diff', 'encode_max_diff', 'prior_max_diff', 'prior_options_max_diff',
            'synth_reset_max_diff', 'prior_reset_max_diff'):
    if k in res and res[k] != 0.0:
      fails.append(f'{k} = {res[k]:.3g} (must be 0: same weights, same code, same inputs)')
  return res, fails


def write_plaud(core, out: str, meta: Dict[str, Any], terrain: Optional[dict] = None,
                preview_png: Optional[bytes] = None, reference: Optional[str] = None,
                quick: bool = False) -> Dict[str, Any]:
  """Packs `core` (a compiled ScriptedDDSP) as `out` (.plaud) with its metadata, verifies the written file against
  `reference` (a .ts of the same core; written here from `core` when None) and only then renames it into place.
  Raises SystemExit, and leaves nothing at `out`, when a check fails."""
  if not out.endswith(EXT):
    raise SystemExit(f'{out}: a PLAUD model file ends in {EXT}')
  out = os.path.abspath(out)
  os.makedirs(os.path.dirname(out), exist_ok=True)
  tmpdir = tempfile.mkdtemp(dir=os.path.dirname(out))   # same file name, so the zip's root folder is the file's stem
  tmp = os.path.join(tmpdir, os.path.basename(out))
  ref = reference
  try:
    if ref is None:                                      # saved before any test call, so the file carries no caches
      ref = os.path.join(tmpdir, 'reference.ts')
      core.save(ref)
    changed, unknown = _state_buffers(torch.jit.load(ref, map_location='cpu'))
    if unknown:
      raise SystemExit(f'streaming state with no known reset: {unknown}; add it to STREAM_STATE (ddsp/plaud_format.py)')
    top = build_container(torch.jit.load(ref, map_location='cpu'))
    extra = {MODEL_JSON: json.dumps(meta, indent=1)}
    if terrain is not None: extra[TERRAIN_JSON] = json.dumps(terrain)
    if preview_png is not None: extra[TERRAIN_PNG] = preview_png
    torch.jit.save(top, tmp, _extra_files=extra)
    res, fails = verify(tmp, ref, terrain, preview_png, quick=quick)
    res['state_buffers'] = changed
    if fails:
      raise SystemExit(f'{out}: NOT written, {len(fails)} check(s) failed:\n  ' + '\n  '.join(fails))
    os.replace(tmp, out)
    res['bytes'] = os.path.getsize(out)
    return res
  finally:
    for p in (tmp, os.path.join(tmpdir, 'reference.ts')):
      if os.path.exists(p): os.remove(p)
    os.rmdir(tmpdir)
