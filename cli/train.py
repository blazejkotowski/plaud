import lightning as L
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

import torch
torch.set_default_dtype(torch.float32)
torch.set_float32_matmul_precision('medium')

# torch>=2.6 checkpoint-load compatibility (Colab). See ddsp/checkpoint_compat.py.
from ddsp.checkpoint_compat import weights_only_false_kwargs, allow_full_checkpoints, force_weights_only_false
allow_full_checkpoints()
force_weights_only_false()

import os
import shutil

from torch.utils.data import DataLoader, Dataset, RandomSampler, Subset, random_split
import numpy as np
from ddsp import DDSP, AudioFeatureDataset
from ddsp.synths import BendableNoiseBandSynth
from ddsp.callbacks import BetaWarmupEpochCallback
from ddsp.interfaces import build_control_space
from ddsp.augmentations import build_audio_augmentation_pipeline
from ddsp.registry import SYNTHS

from ddsp.prior import Prior, PriorDataset
from ddsp.utils import find_checkpoint

import hydra
from omegaconf import DictConfig
from hydra.core.hydra_config import HydraConfig


def _silence_kwargs(scfg) -> dict:
  """The optional `silence:` block (percussive models): loudness 0 must decode to silence."""
  if scfg is None:
    return {}
  ramp = list(scfg.get('ramp_s', [0.05, 0.2]))
  return dict(
    silence_enabled=bool(scfg.get('enabled', False)),
    silence_aug_prob=float(scfg.get('envelope_prob', 0.3)),
    silence_ramp_s=(float(ramp[0]), float(ramp[1])),
    silence_reg_prob=float(scfg.get('reg_prob', 0.25)),
    silence_reg_weight=float(scfg.get('reg_weight', 1.0)),
    silence_floor_db=float(scfg.get('floor_db', -70.0)),
  )


class _WithStyle(Dataset):
  """Adds each chunk's style label (data.styles: a .npy of one label per chunk index, from
  experiments/styles/make_styles.py) to the dataset's (audio, features)."""
  def __init__(self, base: Dataset, labels: np.ndarray):
    assert len(labels) >= len(base), f"{len(labels)} style labels for {len(base)} chunks"
    self.base, self.labels = base, torch.as_tensor(labels, dtype=torch.long)

  def __len__(self):
    return len(self.base)

  def __getitem__(self, idx):
    audio, features = self.base[idx]
    return audio, features, self.labels[idx % len(self.base)]


@hydra.main(version_base=None, config_path="../configs", config_name="experiment")
def main(cfg: DictConfig) -> None:
  # Set default device/tensor type only during CLI execution
  if torch.cuda.is_available():
    try:
      torch.set_default_device('cuda')
      torch.set_default_tensor_type('torch.cuda.FloatTensor')
    except Exception:
      pass
  # Shared audio params
  fs = int(cfg.audio.fs)
  resampling_factor = int(cfg.model.resampling_factor)
  chunk_duration_s = float(cfg.audio.chunk_duration_s)
  n_channels = int(getattr(cfg.audio, 'n_channels', 1))
  n_signal = int(fs * chunk_duration_s)

  # Paths
  dataset_path = cfg.data.dataset_path
  model_name = cfg.experiment.name
  training_dir = cfg.experiment.training_dir
  synth_training_path = os.path.join(training_dir, 'synth', model_name)
  os.makedirs(synth_training_path, exist_ok=True)

  # Control space
  control_space = build_control_space(cfg.model.control_space)

  # Optional audio augmentations
  transform_fn = build_audio_augmentation_pipeline(
    getattr(cfg.data, 'augmentations', None),
    n_signal=n_signal,
    sampling_rate=fs,
  )

  # Dataset
  synth_dataset = AudioFeatureDataset(
    dataset_path=dataset_path,
    n_signal=n_signal,
    sampling_rate=fs,
    resampling_factor=resampling_factor,
    control_space=control_space,
    transform_fn=transform_fn,
    n_channels=n_channels,
  )

  # Style labels (optional, research): data.styles, one label per chunk
  styles_path = getattr(cfg.data, 'styles', None)
  n_styles = 0
  if styles_path:
    labels = np.load(styles_path)
    n_styles = int(labels.max()) + 1
    synth_dataset = _WithStyle(synth_dataset, labels)
    print(f"Style labels: {styles_path} ({n_styles} styles)")

  # Dataloaders
  batch_size = int(cfg.trainer.batch_size)
  generator = torch.Generator(device='cuda')
  synth_total_len = len(synth_dataset)
  synth_val_len = int(0.2 * synth_total_len)
  synth_indices = torch.randperm(synth_total_len, generator=generator)
  synth_val_indices = synth_indices[:synth_val_len]
  train_indices = synth_indices
  # trainer.samples_per_epoch (optional): a fixed epoch length, sampled with replacement, so a small dataset
  # gets the steps (and epoch-based schedules: beta warm-up, checkpoints) of a larger one
  samples_per_epoch = int(getattr(cfg.trainer, 'samples_per_epoch', 0) or 0)
  if samples_per_epoch > 0:
    sampler = RandomSampler(Subset(synth_dataset, train_indices), replacement=True, num_samples=samples_per_epoch,
                            generator=generator)
    train_loader = DataLoader(Subset(synth_dataset, train_indices), batch_size=batch_size, sampler=sampler, num_workers=0)
  else:
    train_loader = DataLoader(Subset(synth_dataset, train_indices), batch_size=batch_size, shuffle=True, num_workers=0, generator=generator)
  val_loader = DataLoader(Subset(synth_dataset, synth_val_indices), batch_size=batch_size, shuffle=False, num_workers=0, generator=generator)

  # Synths from config
  synth_configs = []
  for s in cfg.model.synths:
    synth_configs.append({"class": s.type, "params": dict(s.params)})

  # Capture the active Hydra config name for logging/hparams
  try:
    active_config_name = HydraConfig.get().job.config_name
  except Exception:
    active_config_name = None

  # model.mag_adv (optional, StftSynth): {weight, fm_weight, lo_hz, hi_hz, start_epoch}, a discriminator on the detail
  mag_adv = dict(getattr(cfg.model, 'mag_adv', None) or {})

  # Core model
  ddsp = DDSP(
    control_space=control_space,
    synth_configs=synth_configs,
    fs=fs,
    n_channels=n_channels,
    resampling_factor=resampling_factor,
    latent_smoothing_kernel=int(cfg.model.latent_smoothing_kernel),
    decoder_gru_layers=int(cfg.model.decoder_gru_layers),
    # model.encoder_input: 'mel' (default), 'logmel' or 'logstft'; model.encoder_n_fft for the latter two
    n_melbands=int(getattr(cfg.model, 'n_melbands', 128)),
    encoder_input=str(getattr(cfg.model, 'encoder_input', 'mel')),
    encoder_n_fft=int(getattr(cfg.model, 'encoder_n_fft', 2048)),
    decoder_temporal_stride=int(getattr(cfg.model, 'decoder_temporal_stride', 1)),
    # model.transient_gate: feature name gating model.transient_synth (index into model.synths), e.g. onset / 1
    transient_gate=str(getattr(cfg.model, 'transient_gate', '') or ''),
    transient_synth=int(getattr(cfg.model, 'transient_synth', -1)),
    # model.template_feature (sinres): f0-in-oscillator-units feature name for the shifted bank template ('' = off)
    template_feature=str(getattr(cfg.model, 'template_feature', '') or ''),
    template_tables=int(getattr(cfg.model, 'template_tables', 4)),
    template_below=int(getattr(cfg.model, 'template_below', 120)),
    learning_rate=float(cfg.model.learning_rate),
    perceptual_loss_weight=float(getattr(cfg.model, 'perceptual_loss_weight', 0.0)),
    plateau_patience=int(cfg.model.plateau_patience),
    capacity=int(cfg.model.capacity),
    losses=[dict(l) for l in getattr(cfg, 'losses', [])],
    adversarial_loss=bool(cfg.adversarial.enabled),
    adv_g_start_epoch=int(cfg.adversarial.schedule.g_start_epoch),
    adv_d_start_epoch=int(cfg.adversarial.schedule.d_start_epoch),
    adv_gen_weight=float(cfg.adversarial.weights.gen),
    adv_disc_weight=float(cfg.adversarial.weights.disc),
    adv_fm_weight=float(cfg.adversarial.weights.fm),
    adv_ndf=int(getattr(cfg.adversarial, 'ndf', 4)),
    adv_disc_update_every=int(getattr(cfg.adversarial, 'disc_update_every', 5)),
    ddsp_min_lr=float(getattr(cfg.model, 'min_lr', 0.0)),
    grad_clip=float(getattr(cfg.model, 'grad_clip', 0.0)),
    mag_adv_weight=float(mag_adv.get('weight', 0.0)),
    mag_adv_fm_weight=float(mag_adv.get('fm_weight', 0.0)),
    mag_adv_lo_hz=float(mag_adv.get('lo_hz', 2000.0)),
    mag_adv_hi_hz=float(mag_adv.get('hi_hz', 8000.0)),
    mag_adv_start_epoch=int(mag_adv.get('start_epoch', 0)),
    **_silence_kwargs(getattr(cfg, 'silence', None)),
    n_styles=n_styles,
    style_dim=int(getattr(cfg.model, 'style_dim', 16)),
    config_name=active_config_name,
  )

  # Tensorboard
  tb_logger = TensorBoardLogger(synth_training_path, name=model_name)

  # Callbacks
  callbacks = []
  if 'beta' in cfg.model:
    callbacks.append(BetaWarmupEpochCallback(
      beta=float(cfg.model.beta.target),
      start_epoch=int(cfg.model.beta.start_epoch),
      end_epoch=int(cfg.model.beta.end_epoch),
    ))

  callbacks.append(ModelCheckpoint(dirpath=synth_training_path, filename='best', monitor='val_loss', mode='min', save_top_k=1, save_last=True))
  # trainer.save_every_n_epochs (optional): keep a checkpoint every n epochs (e<epoch>.ckpt), for learning curves
  every = int(getattr(cfg.trainer, 'save_every_n_epochs', 0) or 0)
  if every > 0:
    callbacks.append(ModelCheckpoint(dirpath=synth_training_path, filename='e{epoch}', every_n_epochs=every, save_top_k=-1,
                                     auto_insert_metric_name=False))

  # Trainer
  synth_trainer = L.Trainer(
    callbacks=callbacks,
    max_epochs=int(cfg.trainer.max_epochs),
    max_time=getattr(cfg.trainer, 'max_time', None),   # optional wall-clock limit "DD:HH:MM:SS"
    log_every_n_steps=int(cfg.trainer.log_every_n_steps),
    logger=tb_logger,
    enable_progress_bar=(os.environ.get('SYNTH_NO_PBAR', '0') != '1'),
  )

  # Resume checkpoint
  synth_ckpt_path = find_checkpoint(synth_training_path, return_none=True, typ='last') if not bool(cfg.trainer.force_restart) else None
  if cfg.trainer.force_restart:
    print("Force restart set to True")
  elif synth_ckpt_path is not None:
    print(f"Resuming from checkpoint: {synth_ckpt_path}")

  # Train
  synth_trainer.fit(model=ddsp, train_dataloaders=train_loader, val_dataloaders=val_loader,
                    ckpt_path=synth_ckpt_path, **weights_only_false_kwargs(synth_trainer.fit))
  print(f"Synthesizer training completed. Your checkpoints are in {synth_training_path}")


if __name__ == '__main__':
  main()
