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


def build_model(cfg, control_space, device):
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
    losses=[dict(l) for l in getattr(cfg, 'losses', [])], adversarial_loss=False,
    adv_g_start_epoch=int(cfg.adversarial.schedule.g_start_epoch), adv_d_start_epoch=int(cfg.adversarial.schedule.d_start_epoch),
    adv_gen_weight=float(cfg.adversarial.weights.gen), adv_disc_weight=float(cfg.adversarial.weights.disc),
    adv_fm_weight=float(cfg.adversarial.weights.fm), adv_ndf=int(getattr(cfg.adversarial, 'ndf', 4)),
    adv_disc_update_every=int(getattr(cfg.adversarial, 'disc_update_every', 5)),
    ddsp_min_lr=float(getattr(cfg.model, 'min_lr', 0.0)), grad_clip=float(getattr(cfg.model, 'grad_clip', 0.0)),
    mag_adv_weight=0.0, mag_adv_fm_weight=0.0, mag_adv_lo_hz=float(mag_adv.get('lo_hz', 2000.0)),
    mag_adv_hi_hz=float(mag_adv.get('hi_hz', 8000.0)), mag_adv_start_epoch=0,
    **_silence_kwargs(getattr(cfg, 'silence', None)), n_styles=0, style_dim=int(getattr(cfg.model, 'style_dim', 16)),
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
             beta='0.001', act_bank_db='-60', act_res_db='-80', init='', audio_w='0', regress_w='1', loss='l1', train='all')
  tkw = {}
  for kv in sys.argv[3:]:
    k, v = kv.split('=')
    if k in opt:
      opt[k] = v
    else:
      tkw[k] = int(v) if k in ('n_long', 'n_short', 'n_fft_res', 'med_bins', 'harm_min_peaks') else float(v)
  dev = opt['device']; torch.manual_seed(int(opt['seed']))
  if dev == 'cpu':
    torch.set_num_threads(int(opt['threads']))
  os.makedirs(out, exist_ok=True)
  cfg = OmegaConf.load(cfg_path)
  fs, hop = int(cfg.audio.fs), int(cfg.model.resampling_factor)
  n = int(fs * float(cfg.audio.chunk_duration_s)); n = n // hop * hop
  cs = build_control_space(cfg.model.control_space)
  t_all = time.perf_counter()
  data = AudioFeatureDataset(dataset_path=cfg.data.dataset_path, n_signal=n, sampling_rate=fs, resampling_factor=hop,
                             control_space=cs, n_channels=int(getattr(cfg.audio, 'n_channels', 1)), device='cpu')
  audio = data._audio[0].float().cpu()                                           # mono corpus [N]
  feats = data._features.float().cpu()                                           # [N, F] audio rate
  N = audio.shape[0]; T = N // hop
  feat_ctl = F.interpolate(feats.T[None], size=T, mode='linear', align_corners=False)[0]   # [F, T]
  t_data = time.perf_counter() - t_all
  model = build_model(cfg, cs, dev).to(dev)
  if opt['init']:  # polish (plan 4.6): start from a regression checkpoint
    model.load_state_dict(torch.load(opt['init'], map_location=dev, weights_only=False)['state_dict'])
  audio_w, regress_w = float(opt['audio_w']), float(opt['regress_w'])
  K = model.synths[0].n_params
  t0 = time.perf_counter()
  bank, res = extract_corpus(audio, fs, hop, K, tkw)
  t_extract = time.perf_counter() - t0
  print(f'corpus {N / fs / 60:.1f} min; features (cached) {t_data:.1f} s; target extraction {t_extract:.1f} s '
        f'({N / fs / t_extract:.0f}x real time)', flush=True)
  bank, res, feat_ctl, audio = bank.to(dev), res.to(dev), feat_ctl.to(dev), audio.to(dev)
  # which parameters adapt (advisor reply 6, section 4): all = encoder + decoder; decoder = decoder only; head = the output
  # layer and the template tables only (encoder, bottlenecks, GRU and inter-MLP frozen)
  if opt['train'] == 'decoder':
    params = list(model.decoder.parameters())
  elif opt['train'] == 'head':
    dec = model.decoder
    params = list(dec.output_params.parameters()) + [q for q in (getattr(dec, 'template', None),) if isinstance(q, torch.nn.Parameter)] \
        + list(dec.template_mix.parameters())
  else:
    params = list(model.encoder.parameters()) + list(model.decoder.parameters()) if model.encoder is not None else list(model.decoder.parameters())
  keep = set(id(q) for q in params)
  for q in model.parameters():
    q.requires_grad_(id(q) in keep)
  log_n_params = sum(q.numel() for q in params)
  # (the synths have no trainable parameters in the universal synth)
  optim = torch.optim.Adam(params, lr=float(opt['lr']))
  minutes = float(opt['minutes']); save_at = sorted(float(v) for v in opt['save_at'].split(','))
  B, Tc = int(opt['batch']), n // hop
  eb, er = 10 ** (-80 / 20), 1e-5
  ab, ar = 10 ** (float(opt['act_bank_db']) / 20), 10 ** (float(opt['act_res_db']) / 20)
  g = torch.Generator().manual_seed(int(opt['seed']))
  model.train()
  step, hist, t_train = 0, [], time.perf_counter()
  log = dict(config=cfg_path, opt=opt, targets=tkw, corpus_min=N / fs / 60, t_features=t_data, t_extract=t_extract, saves=[],
             trained_params=log_n_params)
  print(f'training {log_n_params} parameters ({opt["train"]})', flush=True)
  while True:
    el = (time.perf_counter() - t_train) / 60
    if save_at and el >= save_at[0]:
      tag = f'{save_at.pop(0):g}min'
      ck = os.path.join(out, f'{tag}.ckpt')
      torch.save({'state_dict': model.state_dict(), 'hyper_parameters': dict(model.hparams),
                  'pytorch-lightning_version': L.__version__, 'epoch': 0, 'global_step': step}, ck)
      log['saves'].append(dict(tag=tag, minutes=el, step=step, audio_s=step * B * n / fs, loss=sum(hist[-50:]) / max(len(hist[-50:]), 1)))
      print(f'saved {tag}: step {step}, {step * B * n / fs / 60:.0f} min of audio seen, loss {log["saves"][-1]["loss"]:.3f}', flush=True)
      json.dump(log, open(os.path.join(out, 'log.json'), 'w'), indent=1)
    if el >= minutes:
      break
    st = (torch.randint(0, T - Tc - 1, (B,), generator=g))
    idx = st[:, None] + torch.arange(Tc)[None]                                   # [B, Tc] frames
    x = torch.stack([audio[int(s) * hop:int(s) * hop + n] for s in st])[:, None]  # [B, 1, n]
    f = feat_ctl[:, idx].permute(1, 2, 0)                                        # [B, Tc, F]
    tb = bank[:, idx].permute(1, 0, 2).float(); tr = res[:, idx].permute(1, 0, 2).float()   # [B, K, Tc], [B, R, Tc]
    mu, scale = model.encoder(x)
    z, kld = model.encoder.reparametrize(mu, scale)
    z = model._smooth_latents(z)
    Tm = min(z.shape[1], f.shape[1]); z, f = z[:, :Tm], f[:, :Tm]
    p = model.decoder(f, z)
    p = p.reshape(B, -1, p.shape[-1])
    Tm = min(Tm, p.shape[-1])
    beta = float(opt['beta']) * min(1.0, el / (0.5 * minutes))
    if opt['loss'] == 'is':
      reg = is_power(p[:, :K, :Tm], tb[..., :Tm], eb) + is_power(p[:, K:, :Tm], tr[..., :Tm], er)
    else:
      reg = balanced_log_l1(p[:, :K, :Tm], tb[..., :Tm], eb, ab) + balanced_log_l1(p[:, K:, :Tm], tr[..., :Tm], er, ar)
    loss = regress_w * reg \
        + model._KLD_WEIGHT * beta * kld
    if audio_w > 0.0:  # PLAUD's own reconstruction loss (its loss list + the synths' aux losses) through the synths
      y = model._synthesize(p.reshape(B, 1, -1, p.shape[-1]))
      Ny = min(y.shape[-1], x.shape[-1])
      loss = loss + audio_w * model._reconstruction_loss(y[..., :Ny].float(), x[..., :Ny].float())
    optim.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0); optim.step()
    hist.append(float(loss)); step += 1
    if step % 200 == 0:
      print(f'step {step} ({el:.1f} min): loss {sum(hist[-200:]) / 200:.3f}', flush=True)
  log['steps'] = step; log['t_total_min'] = (time.perf_counter() - t_all) / 60
  json.dump(log, open(os.path.join(out, 'log.json'), 'w'), indent=1)


if __name__ == '__main__':
  main()
