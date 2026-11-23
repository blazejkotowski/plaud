"""Train a universal-synth DDSP (SineBankSynth + StftSynth) by REGRESSION on cached classical targets (sinres, advisor
plan 2026-11-20, item 4.3): no synthesis and no audio loss in the loop.

Targets (sinres plaud_targets.extract, CPU): per control frame the bank's oscillator levels (each spectral peak's power
split between its two neighbouring oscillators) and the StftSynth's residual magnitudes. Loss: balanced log-magnitude
L1 on both (mean over target-active entries + mean over the rest) + the usual KL. The model, its config and its
checkpoint format are PLAUD's own, so cli.export and the nn~ path are unchanged. Nothing of the PLAUD recipe changes
unless this script is run.

  PYTHONPATH=.:$SINRES python -m cli.train_regress CONFIG.yaml OUT_DIR [device=cpu] [threads=8] [minutes=20]
      [batch=6] [lr=1e-3] [save_at=0.5,1,2,5,10,20] [target params: prom_db=5 flat_thr=0.8 split_hz=800 harm_gate_db=-10]
"""
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
import lightning as L
from omegaconf import OmegaConf

from ddsp import DDSP, AudioFeatureDataset
from ddsp.interfaces import build_control_space
from cli.train import _silence_kwargs


def build_model(cfg, control_space, device, n_styles=0):
  fs = int(cfg.audio.fs)
  mag_adv = dict(getattr(cfg.model, 'mag_adv', None) or {})
  return DDSP(
    control_space=control_space,
    synth_configs=[{"class": s.type, "params": dict(s.params)} for s in cfg.model.synths],
    fs=fs, n_channels=int(getattr(cfg.audio, 'n_channels', 1)), resampling_factor=int(cfg.model.resampling_factor),
    latent_smoothing_kernel=int(cfg.model.latent_smoothing_kernel), decoder_gru_layers=int(cfg.model.decoder_gru_layers),
    n_melbands=int(getattr(cfg.model, 'n_melbands', 128)), encoder_input=str(getattr(cfg.model, 'encoder_input', 'mel')),
    encoder_n_fft=int(getattr(cfg.model, 'encoder_n_fft', 2048)),
    decoder_temporal_stride=int(getattr(cfg.model, 'decoder_temporal_stride', 1)),
    transient_gate=str(getattr(cfg.model, 'transient_gate', '') or ''), transient_synth=int(getattr(cfg.model, 'transient_synth', -1)),
    template_feature=str(getattr(cfg.model, 'template_feature', '') or ''), template_tables=int(getattr(cfg.model, 'template_tables', 4)),
    template_below=int(getattr(cfg.model, 'template_below', 120)),
    learning_rate=float(cfg.model.learning_rate), perceptual_loss_weight=float(getattr(cfg.model, 'perceptual_loss_weight', 0.0)),
    plateau_patience=int(cfg.model.plateau_patience), capacity=int(cfg.model.capacity),
    decoder_capacity=int(getattr(cfg.model, 'decoder_capacity', 0) or 0),
    losses=[dict(l) for l in getattr(cfg, 'losses', [])], adversarial_loss=False,
    adv_g_start_epoch=int(cfg.adversarial.schedule.g_start_epoch), adv_d_start_epoch=int(cfg.adversarial.schedule.d_start_epoch),
    adv_gen_weight=float(cfg.adversarial.weights.gen), adv_disc_weight=float(cfg.adversarial.weights.disc),
    adv_fm_weight=float(cfg.adversarial.weights.fm), adv_ndf=int(getattr(cfg.adversarial, 'ndf', 4)),
    adv_disc_update_every=int(getattr(cfg.adversarial, 'disc_update_every', 5)),
    ddsp_min_lr=float(getattr(cfg.model, 'min_lr', 0.0)), grad_clip=float(getattr(cfg.model, 'grad_clip', 0.0)),
    mag_adv_weight=0.0, mag_adv_fm_weight=0.0, mag_adv_lo_hz=float(mag_adv.get('lo_hz', 2000.0)),
    mag_adv_hi_hz=float(mag_adv.get('hi_hz', 8000.0)), mag_adv_start_epoch=0,
    **_silence_kwargs(getattr(cfg, 'silence', None)), n_styles=int(n_styles), style_dim=int(getattr(cfg.model, 'style_dim', 16)),
    config_name=os.path.basename(cfg_path_global[0]).replace('.yaml', ''), device=device)


cfg_path_global = ['']


def extract_corpus(x, fs, hop, n_bank, tkw, block_s=60.0):
  """Targets for the whole concatenated corpus in blocks (frames are independent but for +-1 frame persistence and
  the long window; blocks overlap by 4096 samples each side)."""
  from sinres.plaud_targets import extract
  N = x.shape[-1]; T = N // hop
  L_ = int(block_s * fs) // hop * hop; pad = 4096
  bank = torch.zeros(n_bank, T, dtype=torch.float16); res = None   # float16 storage: 3.5 h of corpus = 6.8 GB
  for s in range(0, N, L_):
    a, b = max(0, s - pad), min(N, s + L_ + pad)
    r = extract(x[a:b], fs=fs, hop=hop, **tkw)
    off = (s - a) // hop; n = min(L_ // hop, T - s // hop)
    bank[:, s // hop:s // hop + n] = r['bank'][:, off:off + n]
    if res is None:
      res = torch.zeros(r['res'].shape[0], T, dtype=torch.float16)
    res[:, s // hop:s // hop + n] = r['res'][:, off:off + n]
  return bank, res


def teacher_targets(teacher_ckpt, teacher_cfg, audio, feat, hop, n_bank, chunk_s=20.0, fs=48000):
  """Advisor reply 7, item 3d: targets from a trained universal-synth checkpoint (same synth layout): its decoder's bank
  and residual parameters over the corpus, in chunks, encoder means (no sampling). Returns bank, res (float16) [K or R, T]."""
  tc = OmegaConf.load(teacher_cfg)
  t = DDSP.load_from_checkpoint(teacher_ckpt, control_space=build_control_space(tc.model.control_space), map_location='cpu',
                                weights_only=False, device='cpu').eval()
  t.encoder.reparametrize = lambda mean, scale: (mean, torch.tensor(0.0))
  dev = 'cuda' if torch.cuda.is_available() else 'cpu'
  t = t.to(dev)
  T = feat.shape[1]; L = int(chunk_s * fs) // hop
  bank = torch.zeros(n_bank, T, dtype=torch.float16); res = None
  with torch.no_grad():
    for s0 in range(0, T, L):
      n = min(L, T - s0)
      x = audio[s0 * hop:(s0 + n) * hop].float()[None, None].to(dev)
      f = feat[:, s0:s0 + n].T[None].to(dev)
      mu, sc = t.encoder(x); z, _ = t.encoder.reparametrize(mu, sc); z = t._smooth_latents(z)
      m = min(z.shape[1], f.shape[1])
      p = t.decoder(f[:, :m], z[:, :m]); p = p.reshape(1, -1, p.shape[-1])[0].cpu()
      bank[:, s0:s0 + p.shape[-1]] = p[:n_bank].half()
      if res is None:
        res = torch.zeros(p.shape[0] - n_bank, T, dtype=torch.float16)
      res[:, s0:s0 + p.shape[-1]] = p[n_bank:].half()
  return bank, res


TARGET_CACHE = ['']   # set from the target_cache= option


def load_corpus(cfg_path, tkw, pitched, n_bank_fn=None, teacher=''):
  """One corpus at control rate (memory: the dataset's audio-rate features are dropped as soon as they are resampled):
  returns dict(audio fp16 [N], feat [F, T], bank fp16 [K, T], res fp16 [R, T], minutes, t_features, t_extract)."""
  import gc
  cfg = OmegaConf.load(cfg_path)
  fs, hop = int(cfg.audio.fs), int(cfg.model.resampling_factor)
  n = int(fs * float(cfg.audio.chunk_duration_s)) // hop * hop
  t0 = time.perf_counter()
  data = AudioFeatureDataset(dataset_path=cfg.data.dataset_path, n_signal=n, sampling_rate=fs, resampling_factor=hop,
                             control_space=build_control_space(cfg.model.control_space),
                             n_channels=int(getattr(cfg.audio, 'n_channels', 1)), device='cpu')
  audio = data._audio.float().sum(0).cpu() if data._audio.shape[0] > 1 else data._audio[0].float().cpu()
  N = audio.shape[0]; T = N // hop
  feat = F.interpolate(data._features.float().cpu().T[None], size=T, mode='linear', align_corners=False)[0]
  del data; gc.collect()
  t_feat = time.perf_counter() - t0
  if not pitched:   # unpitched corpus: the f0 column (if any) is 0 = template off
    names = [f.name for f in build_control_space(cfg.model.control_space).fields if f.source == 'feature']
    for i, nm in enumerate(names):
      if 'f0' in nm or 'pitch' in nm:
        feat[i] = 0.0
  t0 = time.perf_counter()
  if teacher:
    ck, tcfg = teacher.split('::')
    bank, res = teacher_targets(ck, tcfg, audio, feat, hop, n_bank_fn, fs=fs)
  else:
    tc = TARGET_CACHE[0]
    key = None
    if tc:   # advisor reply 10, item 2: targets cached on disk, keyed by dataset path, target settings and audio length
      import hashlib
      key = os.path.join(tc, hashlib.md5(json.dumps([cfg.data.dataset_path, sorted(tkw.items()), int(n_bank_fn), int(N)], default=str).encode()).hexdigest() + '.pt')
    if key and os.path.exists(key):
      bank, res = torch.load(key, weights_only=False)
    else:
      bank, res = extract_corpus(audio, fs, hop, n_bank_fn, tkw)
      if key:
        os.makedirs(tc, exist_ok=True); torch.save((bank, res), key)
  return dict(audio=audio.half(), feat=feat, bank=bank, res=res, minutes=N / fs / 60, t_features=t_feat,
              t_extract=time.perf_counter() - t0, T=T)


def is_power(pred, tgt, eps):
  """Itakura-Saito on power (advisor reply 6, section 3): d = r - log r - 1, r = (tgt^2 + eps^2) / (pred^2 + eps^2).
  Its minimiser is the conditional MEAN target power (the 'tied' fit in loss form); log-L1 estimates the median,
  which is silence for a partial that sounds in under half of the frames sharing the same controls."""
  r = (tgt * tgt + eps * eps) / (pred * pred + eps * eps)
  return (r - torch.log(r) - 1.0).mean()


def balanced_log_l1(pred, tgt, eps, act):
  e = (torch.log(pred + eps) - torch.log(tgt + eps)).abs()
  m = (tgt > act).to(e.dtype)
  return (e * m).sum() / m.sum().clamp(min=1.0) + (e * (1 - m)).sum() / (1 - m).sum().clamp(min=1.0)


def main():
  cfg_path, out = sys.argv[1], sys.argv[2]
  cfg_path_global[0] = cfg_path
  opt = dict(device='cpu', threads='8', minutes='20', batch='6', lr='1e-3', save_at='0.5,1,2,5,10,20', seed='0',
             beta='0.001', act_bank_db='-60', act_res_db='-80', init='', audio_w='0', regress_w='1', loss='l1', train='all',
             corpora='', style='-1', n_styles='0', style_init='-1', teacher='', teacher_cfg='', sample='uniform', sample_floor='0.1', clock='wall', deadline='0', steps='0',
             cache_encoder='0', gpu_threads='0', ema='0', lr_final='1', lr_style='0', target_cache='', latent_dim='0', warmup='0', dec_capacity='0', init_partial='0', nest='', kl_w='0', free_bits='0', max_minutes='0', feat_drop='0')
  tkw = {}
  for kv in sys.argv[3:]:
    k, v = kv.split('=')
    if k in opt:
      opt[k] = v
    else:
      tkw[k] = int(v) if k in ('n_long', 'n_short', 'n_fft_res', 'med_bins', 'harm_min_peaks', 'one_hot') else float(v)
  dev = opt['device']; torch.manual_seed(int(opt['seed']))
  TARGET_CACHE[0] = opt['target_cache']
  if dev == 'cpu':
    torch.set_num_threads(int(opt['threads']))
  elif int(opt['gpu_threads']) > 0:   # a GPU run's host threads (default: torch's, i.e. every core; they contend with CPU jobs)
    torch.set_num_threads(int(opt['gpu_threads']))
  os.makedirs(out, exist_ok=True)
  cfg = OmegaConf.load(cfg_path)
  if int(opt['dec_capacity']) > 0:   # a wider (or narrower) decoder on the config's encoder
    cfg.model.decoder_capacity = int(opt['dec_capacity'])
  if int(opt['latent_dim']) > 0:   # model with another latent width; corpora still load through their own configs (caches reused)
    for c_ in cfg.model.control_space:
      if c_.name == 'latents': c_.dim = int(opt['latent_dim'])
  fs, hop = int(cfg.audio.fs), int(cfg.model.resampling_factor)
  n = int(fs * float(cfg.audio.chunk_duration_s)); n = n // hop * hop
  cs = build_control_space(cfg.model.control_space)
  t_all = time.perf_counter()
  # corpora: a JSON list [{config, style, pitched, targets: {...}}] (advisor reply 6, 8.3 item 4), or the one config
  if opt['corpora']:
    specs = json.load(open(opt['corpora']))
  else:
    specs = [dict(config=cfg_path, style=int(opt['style']), pitched=1, targets=tkw)]
  n_styles = int(opt['n_styles']) if int(opt['n_styles']) > 0 else (max(c['style'] for c in specs) + 1 if specs[0]['style'] >= 0 else 0)
  model = build_model(cfg, cs, dev, n_styles=n_styles).to(dev)
  if opt['init']:  # polish (plan 4.6) / adaptation: start from a checkpoint; a smaller pretrained style table fills the first rows
    sd = torch.load(opt['init'], map_location=dev, weights_only=False)['state_dict']
    own = model.state_dict()
    for k_, v_ in list(sd.items()):
      if k_ in own and own[k_].shape != v_.shape and k_.startswith('style_emb'):
        w_ = own[k_].clone(); w_[:v_.shape[0]] = v_; sd[k_] = w_
    if int(opt['init_partial']):   # load only what fits (P4-wide: P3's encoder and style table, a fresh wider decoder)
      skipped = [k_ for k_, v_ in sd.items() if k_ not in own or own[k_].shape != v_.shape]
      sd = {k_: v_ for k_, v_ in sd.items() if k_ not in skipped}
      print(f'init_partial: {len(sd)} tensors loaded, {len(skipped)} left at init (e.g. {skipped[:3]})', flush=True)
    model.load_state_dict(sd, strict=not int(opt['init_partial']))
    if int(opt['style_init']) >= 0 and model.style_emb is not None:   # advisor reply 7, item 4: new rows start from a pretrained style
      with torch.no_grad():
        n_pre = max(v_.shape[0] for k_, v_ in torch.load(opt['init'], map_location='cpu', weights_only=False)['state_dict'].items() if k_.startswith('style_emb'))
        model.style_emb.weight[n_pre:] = model.style_emb.weight[int(opt['style_init'])]
  audio_w, regress_w = float(opt['audio_w']), float(opt['regress_w'])
  K = model.synths[0].n_params
  corpora = []
  for c in specs:
    d = load_corpus(c['config'], {**tkw, **c.get('targets', {})}, int(c.get('pitched', 1)), K,
                    teacher=(opt['teacher'] + '::' + opt['teacher_cfg']) if opt['teacher'] else '')
    d['style'] = int(c['style'])
    if float(opt['max_minutes']) > 0 and d['minutes'] > float(opt['max_minutes']):   # broad pretraining: keep the first N minutes
      n_ = int(float(opt['max_minutes']) * 60 * fs) // hop * hop                       # of each corpus (caches are reused whole)
      d['audio'] = d['audio'][:n_]
      for k_ in ('feat', 'bank', 'res'): d[k_] = d[k_][:, :n_ // hop]
      d['minutes'] = n_ / fs / 60; d['T'] = min(int(d['T']), n_ // hop)
    for k_ in ('feat', 'bank', 'res', 'audio'):
      d[k_] = d[k_].to(dev)
    corpora.append(d)
    print(f"corpus {os.path.basename(c['config'])} (style {d['style']}): {d['minutes']:.1f} min; features {d['t_features']:.1f} s; "
          f"target extraction {d['t_extract']:.1f} s ({d['minutes'] * 60 / max(d['t_extract'], 1e-6):.0f}x real time)", flush=True)
  N = sum(int(d['audio'].shape[0]) for d in corpora)
  t_data = sum(d['t_features'] for d in corpora); t_extract = sum(d['t_extract'] for d in corpora)
  # which parameters adapt (advisor reply 6, section 4): all = encoder + decoder; decoder = decoder only; head = the output
  # layer and the template tables only (encoder, bottlenecks, GRU and inter-MLP frozen)
  if opt['train'] == 'decoder':
    params = list(model.decoder.parameters())
  elif opt['train'] == 'head':
    dec = model.decoder
    params = list(dec.output_params.parameters()) + [q for q in (getattr(dec, 'template', None),) if isinstance(q, torch.nn.Parameter)] \
        + list(dec.template_mix.parameters())
  elif opt['train'] in ('style', 'style_head'):   # a new corpus: its style row (+ the head); other rows keep their values
    params = [model.style_emb.weight]
    if opt['train'] == 'style_head':
      dec = model.decoder
      params += list(dec.output_params.parameters()) + [q for q in (getattr(dec, 'template', None),) if isinstance(q, torch.nn.Parameter)] \
          + list(dec.template_mix.parameters())
    rows = torch.zeros(model.style_emb.weight.shape[0], 1, device=dev)
    for d in corpora:
      rows[d['style']] = 1.0
    model.style_emb.weight.register_hook(lambda gr: gr * rows)
  else:
    params = list(model.encoder.parameters()) + list(model.decoder.parameters()) if model.encoder is not None else list(model.decoder.parameters())
    if model.style_emb is not None:
      params += [model.style_emb.weight]
  if int(opt['cache_encoder']):   # encoder frozen; its smoothed mean latents computed once per corpus (40-s chunks), no encoder per step
    params = [q for q in params if all(q is not e for e in model.encoder.parameters())]
    model.encoder.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
      for d in corpora:
        zs, ch = [], 40 * fs // hop * hop
        for o_ in range(0, d['audio'].shape[0], ch):
          a_ = d['audio'][o_:o_ + ch].float()
          if a_.shape[0] < hop * 8: a_ = torch.nn.functional.pad(a_, (0, hop * 8 - a_.shape[0]))
          mu_, _ = model.encoder(a_[None, None]); zs.append(mu_[0, :a_.shape[0] // hop])
        z_ = model._smooth_latents(torch.cat(zs)[None])[0]
        z_ = torch.nn.functional.pad(z_, (0, 0, 0, max(0, d['T'] - z_.shape[0])))[:d['T']]
        d['z'] = z_.to(dev)
    print(f'cached encoder latents for {len(corpora)} corpora in {time.perf_counter() - t0:.1f} s', flush=True)
  keep = set(id(q) for q in params)
  for q in model.parameters():
    q.requires_grad_(id(q) in keep)
  log_n_params = sum(q.numel() for q in params)
  # (the synths have no trainable parameters in the universal synth)
  if float(opt['lr_style']) > 0 and model.style_emb is not None and any(q is model.style_emb.weight for q in params):
    rest = [q for q in params if q is not model.style_emb.weight]
    optim = torch.optim.Adam([dict(params=rest, lr=float(opt['lr'])), dict(params=[model.style_emb.weight], lr=float(opt['lr_style']))])
  else:
    optim = torch.optim.Adam(params, lr=float(opt['lr']))
  base_lrs = [g_['lr'] for g_ in optim.param_groups]
  ema_b = float(opt['ema'])
  ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()} if ema_b > 0 else None
  p_corpus = torch.tensor([d['minutes'] for d in corpora], dtype=torch.float64); p_corpus = p_corpus / p_corpus.sum()
  p_corpus = torch.clamp(p_corpus, min=float(opt['sample_floor']))
  p_corpus = p_corpus / p_corpus.sum()
  nest_ks = [int(v) for v in opt['nest'].split(',') if v]
  minutes = float(opt['minutes']); save_at = sorted(float(v) for v in opt['save_at'].split(','))
  if float(opt['deadline']) > 0:   # wall-clock deadline (unix s): end by then, whatever loading and extraction took
    left = max(0.05, (float(opt['deadline']) - time.time()) / 60)
    if left < minutes:
      print(f'deadline: {minutes:g} -> {left:.2f} training minutes', flush=True)
      save_at = sorted({min(v, left) for v in save_at}); minutes = left
  B, Tc = int(opt['batch']), n // hop
  eb, er = 10 ** (-80 / 20), 1e-5
  ab, ar = 10 ** (float(opt['act_bank_db']) / 20), 10 ** (float(opt['act_res_db']) / 20)
  g = torch.Generator().manual_seed(int(opt['seed']))
  model.train()
  step, hist, t_train, c_train = 0, [], time.perf_counter(), time.process_time()
  # clock=cpu: the budget is the process's CPU time / threads (robust to other jobs on the machine); wall time is logged too
  n_thr = torch.get_num_threads()
  clk = (lambda: (time.process_time() - c_train) / n_thr / 60) if opt['clock'] == 'cpu' else (lambda: (time.perf_counter() - t_train) / 60)
  unit = 'min'
  if int(opt['steps']) > 0:   # fixed step budget: the clock counts steps (warm-up, decay and the save are in steps), so recipe
    minutes, save_at, unit = float(opt['steps']), [float(opt['steps'])], 'steps'   # comparisons do not depend on machine load
    clk = lambda: float(step)
  log = dict(config=cfg_path, opt=opt, targets=tkw, corpora=specs, corpus_min=N / fs / 60, t_features=t_data, t_extract=t_extract, saves=[],
             trained_params=log_n_params)
  print(f'training {log_n_params} parameters ({opt["train"]})', flush=True)
  while True:
    el = clk()
    if save_at and el >= save_at[0]:
      tag = f'{save_at.pop(0):g}{unit}'
      ck = os.path.join(out, f'{tag}.ckpt')
      torch.save({'state_dict': model.state_dict(), 'hyper_parameters': dict(model.hparams),
                  'pytorch-lightning_version': L.__version__, 'epoch': 0, 'global_step': step}, ck)
      if ema_sd is not None:
        torch.save({'state_dict': ema_sd, 'hyper_parameters': dict(model.hparams),
                    'pytorch-lightning_version': L.__version__, 'epoch': 0, 'global_step': step}, os.path.join(out, f'{tag}_ema.ckpt'))
      log['saves'].append(dict(tag=tag, minutes=el, wall_min=(time.perf_counter() - t_train) / 60, cpu_min=(time.process_time() - c_train) / n_thr / 60, step=step, audio_s=step * B * n / fs, loss=sum(hist[-50:]) / max(len(hist[-50:]), 1)))
      print(f'saved {tag}: step {step}, {step * B * n / fs / 60:.0f} min of audio seen, loss {log["saves"][-1]["loss"]:.3f}', flush=True)
      json.dump(log, open(os.path.join(out, 'log.json'), 'w'), indent=1)
    if el >= minutes:
      break
    if float(opt['lr_final']) != 1.0 or int(opt['warmup']) > 0:   # linear warm-up over `warmup` steps; decay over the last 30 %
      fr = min(1.0, max(0.0, (el / minutes - 0.7) / 0.3)) if float(opt['lr_final']) != 1.0 else 0.0
      wu = min(1.0, (step + 1) / int(opt['warmup'])) if int(opt['warmup']) > 0 else 1.0
      for g_, b_ in zip(optim.param_groups, base_lrs): g_['lr'] = b_ * wu * (1 - fr * (1 - float(opt['lr_final'])))
    if opt['sample'] == 'prop':   # advisor reply 7, correction 10: corpora drawn by duration, with a floor per corpus
      ci = torch.multinomial(p_corpus, B, replacement=True, generator=g).tolist()
    else:
      ci = torch.randint(0, len(corpora), (B,), generator=g).tolist()          # corpora drawn uniformly
    xs, fs_, tbs, trs, sty, s0s = [], [], [], [], [], []
    for c_ in ci:
      d = corpora[c_]
      s0 = int(torch.randint(0, d['T'] - Tc - 1, (1,), generator=g))
      idx = torch.arange(s0, s0 + Tc)
      s0s.append(s0)
      xs.append(d['audio'][s0 * hop:s0 * hop + n].float()); fs_.append(d['feat'][:, idx].T)
      tbs.append(d['bank'][:, idx]); trs.append(d['res'][:, idx]); sty.append(max(d['style'], 0))
    x = torch.stack(xs)[:, None]                                                 # [B, 1, n]
    f = torch.stack(fs_)                                                         # [B, Tc, F]
    tb = torch.stack(tbs).float(); tr = torch.stack(trs).float()                 # [B, K, Tc], [B, R, Tc]
    if int(opt['cache_encoder']):
      z = torch.stack([corpora[c_]['z'][s_:s_ + Tc] for c_, s_ in zip(ci, s0s)]); kld = torch.zeros((), device=dev)
    else:
      mu, scale = model.encoder(x)
      z, kld = model.encoder.reparametrize(mu, scale)
      z = model._smooth_latents(z)
      if float(opt['kl_w']) > 0:   # advisor reply 12: a real KL with free bits per latent (PLAUD's default weight is ~0)
        sd_ = F.softplus(scale) + 1e-4
        kl_d = (0.5 * (mu ** 2 + sd_ ** 2 - 2 * torch.log(sd_) - 1)).mean(dim=(0, 1))   # [latents], nats per frame
        kld_fb = torch.clamp(kl_d, min=float(opt['free_bits'])).sum()
    if nest_ks:   # nested dropout (advisor replies 11-12): half the chunks keep only their first k latents, k from nest=
      keep = torch.full((B,), z.shape[-1], device=dev)
      pick = (torch.rand(B, generator=g) < 0.5).to(dev)
      keep[pick] = torch.tensor(nest_ks, device=dev)[torch.randint(0, len(nest_ks), (int(pick.sum()),), generator=g).to(dev)]
      z = z * (torch.arange(z.shape[-1], device=dev)[None, None, :] < keep[:, None, None]).to(z.dtype)
    Tm = min(z.shape[1], f.shape[1]); z, f = z[:, :Tm], f[:, :Tm]
    if float(opt['feat_drop']) > 0:   # latent-bypass test: zero the explicit controls for a share of the chunks (1 = latent only)
      f = f * (torch.rand(B, generator=g) >= float(opt['feat_drop'])).to(dev, f.dtype)[:, None, None]
    if model.style_emb is not None:
      z = model._with_style(z, torch.tensor(sty, device=dev))
    p = model.decoder(f, z)
    p = p.reshape(B, -1, p.shape[-1])
    Tm = min(Tm, p.shape[-1])
    beta = float(opt['beta']) * min(1.0, el / (0.5 * minutes))
    if opt['loss'] == 'is':
      reg = is_power(p[:, :K, :Tm], tb[..., :Tm], eb) + is_power(p[:, K:, :Tm], tr[..., :Tm], er)
    elif opt['loss'] == 'is_l1':   # advisor reply 10, Q4: IS + 0.3 x balanced log-L1 (median-seeking; against filled silent bands)
      reg = is_power(p[:, :K, :Tm], tb[..., :Tm], eb) + is_power(p[:, K:, :Tm], tr[..., :Tm], er) \
          + 0.3 * (balanced_log_l1(p[:, :K, :Tm], tb[..., :Tm], eb, ab) + balanced_log_l1(p[:, K:, :Tm], tr[..., :Tm], er, ar))
    else:
      reg = balanced_log_l1(p[:, :K, :Tm], tb[..., :Tm], eb, ab) + balanced_log_l1(p[:, K:, :Tm], tr[..., :Tm], er, ar)
    loss = regress_w * reg \
        + (float(opt['kl_w']) * kld_fb if float(opt['kl_w']) > 0 and not int(opt['cache_encoder']) else model._KLD_WEIGHT * beta * kld)
    if audio_w > 0.0:  # PLAUD's own reconstruction loss (its loss list + the synths' aux losses) through the synths
      y = model._synthesize(p.reshape(B, 1, -1, p.shape[-1]))
      Ny = min(y.shape[-1], x.shape[-1])
      loss = loss + audio_w * model._reconstruction_loss(y[..., :Ny].float(), x[..., :Ny].float())
    optim.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0); optim.step()
    if ema_sd is not None:
      with torch.no_grad():
        for k_, v_ in model.state_dict().items():
          if v_.dtype.is_floating_point: ema_sd[k_].mul_(ema_b).add_(v_.detach(), alpha=1 - ema_b)
          else: ema_sd[k_].copy_(v_)
    hist.append(float(loss)); step += 1
    if step % 200 == 0:
      print(f'step {step} ({el:.1f} min): loss {sum(hist[-200:]) / 200:.3f}', flush=True)
  log['steps'] = step; log['t_total_min'] = (time.perf_counter() - t_all) / 60
  json.dump(log, open(os.path.join(out, 'log.json'), 'w'), indent=1)


if __name__ == '__main__':
  main()
