import nn_tilde
import argparse
import os
import math
import yaml
import torch
import torch.nn.functional as F
import lightning as L
import cached_conv as cc
from typing import Optional

import time

from ddsp.utils import find_checkpoint

from ddsp import DDSP
from ddsp.interfaces import ControlField, ControlSpace
import torch
from ddsp.prior import Prior, PriorDiscrete
from ddsp.prior.kv_infer import KVCachedPrior
from ddsp.prior.flow_stream import FlowPriorWrapper, build_wrapper
from ddsp.latent_compressor import LatentCompressor

# torch>=2.6 checkpoint-load compatibility (Colab). See ddsp/checkpoint_compat.py.
from ddsp.checkpoint_compat import weights_only_false_kwargs, allow_full_checkpoints, force_weights_only_false
allow_full_checkpoints()
force_weights_only_false()

torch.enable_grad(False)
torch.set_printoptions(threshold=10000)

class ScriptedDDSP(nn_tilde.Module):
  # Stage-2 faithful post-net (StreamingSpecTransform): a bounded STFT-domain transform of the synth
  # output, blended by the runtime `postnet_mix` attribute (0 = raw synth, 1 = fully transformed).
  # Pruned entirely when the model is exported without a post-net.
  has_stage2: torch.jit.Final[bool]
  # encode(): see _setup_encode
  enc_ratio: torch.jit.Final[int]
  enc_ctx: torch.jit.Final[int]
  enc_frame: torch.jit.Final[int]
  enc_latents: torch.jit.Final[int]
  enc_features: torch.jit.Final[int]
  enc_smooth: torch.jit.Final[int]
  enc_delay: torch.jit.Final[int]
  feat_smooth: torch.jit.Final[int]
  has_feature_stats: torch.jit.Final[bool]

  def __init__(self,
               pretrained: DDSP,
               prior_model: torch.nn.Module = None,
               target_fs: float = 16000.0,
               stage2_postnet: torch.nn.Module = None,
               register_encode: bool = True,
               control_stats: Optional[dict] = None):
    super().__init__()

    self.pretrained = pretrained
    # Export is inference-only; the post-net's streaming cached convs write state buffers in-place,
    # which autograd forbids while any param requires grad — freeze before nn_tilde's test forward.
    self.pretrained.requires_grad_(False)

    # Drop the encoder when encode() is not exported. encode() is @torch.jit.export (compiled even
    # when not registered as an nn~ method), and it is the only path that reaches the encoder's
    # torchaudio MelSpectrogram (torch.stft). Setting the encoder to None makes encode()'s body dead
    # code (its `if encoder is None: raise` guard), so no stft is scripted and the exported model
    # loads in nn~ builds whose libtorch is older than the export-time torch.
    if not register_encode:
      self.pretrained.encoder = None

    self.has_stage2 = stage2_postnet is not None
    self.stage2 = stage2_postnet if stage2_postnet is not None else torch.nn.Identity()
    if self.has_stage2:
      self.stage2.requires_grad_(False)

    self.resample_ratio = target_fs / self.pretrained.fs

    numerator = self.pretrained.resampling_factor * target_fs
    denominator = int(self.pretrained.fs)

    if numerator % denominator != 0:
      gcd = math.gcd(self.pretrained.resampling_factor, denominator)
      compatible_step = denominator // gcd
      raise ValueError(
        "target_fs={} is incompatible with nn~ export. "
        "Choose a multiple of {} to keep decode buffers aligned.".format(target_fs, compatible_step)
      )

    self._nn_decode_ratio = int(numerator // denominator)

    if prior_model is None:
      prior_model = FakePrior()
    elif isinstance(prior_model, Prior):
      prior_model = PriorWrapper(prior_model, resample_ratio=self.resample_ratio)
    # else: assume it's already a wrapper module compatible with ScriptedDDSP.prior()

    self.prior_model = prior_model


    # # # Calculate the input ratio
    # x_len = 2**14
    # x = torch.zeros(1, 1, x_len) for _ in range(self.pretrained.n_control_params)
    # y, _ = self.pretrained(x)
    # in_ratio = y.shape[-1] / x_len
    # print(f"in_ratio: {in_ratio}")

    # self.register_buffer("prior_buffer", torch.randn(1, self.prior_model._max_len, self.prior_model._num_params))

    self.register_attribute("limit_components", 0.0)
    self.register_attribute("noise_amplitude_attenuation", 0.0)
    self.register_attribute("sines_amplitude_attenuation", 0.0)
    self.register_attribute("waveshaping", 0.0)
    # Partial-limiting mode switch (0 loudest, 1 density, 2 lower, 3 higher, 4 peaks, 5 stochastic)
    # + spectral bend amounts (all 0 = neutral). See BendableNoiseBandSynth._apply_spectral.
    self.register_attribute("limit_mode", 0.0)
    self.register_attribute("spectral_roll", 0.0)
    self.register_attribute("spectral_stretch", 0.0)
    self.register_attribute("spectral_warp", 0.0)
    # Bend range in Hz (default the whole spectrum, 0 to fs / 2): warp, roll, harmonise and Shape on the oscillators act
    # within it only (SineBankSynth / StftSynth; DDSP._synthesize).
    self.register_attribute("bend_range_lo", 0.0)
    self.register_attribute("bend_range_hi", float(self.pretrained.fs) / 2.0)
    # Harmonise: snap the bands to held notes. harmonise_notes is a 12-bit pitch-class mask (C = 1,
    # C# = 2, ... B = 2048) sent as a float; 0 = off. Focus 0 = soft peaks, 1 = one band per note.
    self.register_attribute("harmonise_amount", 0.0)
    self.register_attribute("harmonise_notes", 0.0)
    self.register_attribute("harmonise_focus", 0.0)
    # Sine path (Shape > 0): play each spectral peak as one retuned sine (1) instead of one sine per
    # band (0), which beats at the 12 Hz band spacing.
    self.register_attribute("partial_merge", 1.0)
    # Harmonise detune per pitch class, in cents (harmonise_cents_0 = C ... harmonise_cents_11 = B).
    for k in range(12):
      self.register_attribute(f"harmonise_cents_{k}", 0.0)
    # Tonal / noisy balance: -1 only the noisy synths, 0 as trained, +1 only the tonal ones (oscillators), loudness kept
    # (DDSP._synthesize). Inert on models with only one kind of synth.
    self.register_attribute("tonal_balance", 0.0)
    # Flow prior (inert on other priors): Euler steps per chunk (CPU vs detail; ~0.6% of a core per step at buffer
    # 512, applied from the next chunk), and clock divide: every generated control held for clock_div frames (1 = off;
    # one frame = resampling_factor samples).
    self.register_attribute("ode_steps", float(getattr(prior_model, "steps", 24)))
    self.register_attribute("clock_div", 1.0)
    # Post-net strength: 0 = raw synth (post-net bypassed), 1 = fully transformed. Default on.
    self.register_attribute("postnet_mix", 1.0 if self.has_stage2 else 0.0)

    # self.register_method(
    #   "forward",
    #   in_channels = 1,
    #   in_ratio = 1,
    #   out_channels = 1,
    #   out_ratio = 1,
    #   input_labels=['(signal) Audio Input'],
    #   output_labels=['(signal) Audio Output'],
    #   test_method=True,
    # )

    total_params = self.pretrained.num_params + self.pretrained.n_features

    n_channels = self.pretrained.n_channels

    self.register_method(
      "decode",
      in_channels = total_params,
      in_ratio = self._nn_decode_ratio,
      out_channels = n_channels, # number of output audio channels
      # out_ratio = 1/3,
      out_ratio = 1,
      input_labels=[f'(signal) Latent Dimension {i}' for i in range(1, total_params+1)],
      output_labels=[f'(signal) Audio Output {i}' for i in range(1, n_channels+1)],
      test_method=True,
    )

    feature_names = self._setup_encode(control_stats)
    if self.pretrained.latent_size > 0 and register_encode:
      # encode() gives what decode() takes: the features, then the latents, one frame per decode frame
      self.register_method(
        "encode",
        in_channels = n_channels,
        in_ratio = 1,
        out_channels = total_params,
        out_ratio = self._nn_decode_ratio,
        input_labels=[f'(signal) Audio Input {i}' for i in range(1, n_channels+1)],
        output_labels=[f'(signal) {name}' for name in feature_names]
                      + [f'(signal) Latent Dimension {i}' for i in range(1, self.pretrained.num_params+1)],
        test_method=True
      )
      self.reset_encoder()   # the registration's test call ran through the stream state

    if not isinstance(self.prior_model, FakePrior):
      if isinstance(self.prior_model, FlowPriorWrapper):
        # The flow prior (ddsp/prior/flow_stream.py) keeps the discrete prior's style layout, so patches carry over.
        labels = [f'(signal) LFO {i}' for i in range(1, int(self.prior_model.lfo_in_dim) + 1)]
        labels += ['(signal) Style X', '(signal) Style Y', '(signal) Temperature', '(signal) Style CFG',
                   '(signal) Smoothing', '(signal) Reseed Trigger', '(signal) Repetition']
        self.register_method(
          "prior",
          in_channels=int(self.prior_model.prior_in_channels),
          in_ratio=self._nn_decode_ratio,
          out_channels=total_params,
          out_ratio=self.pretrained.resampling_factor,
          input_labels=labels,
        )
        self.prior_model.reset_state()   # the registration's test call ran through the stream state
      elif isinstance(self.prior_model, PriorDiscreteWrapper):
        # New layout: [LFO control envelope | normalised 2-D territory map | temperature].
        use_terr = bool(self.prior_model.use_terr_map)
        use_style = bool(self.prior_model.use_style)
        use_cfg = bool(self.prior_model.use_cfg)
        in_ch = int(self.prior_model.prior_in_channels)
        # LFO inlets are ALWAYS exposed (inert when the model has no cond conditioning) so the
        # control layout is stable across models. See PriorDiscreteWrapper.lfo_in_dim.
        labels = [f'(signal) LFO {i}' for i in range(1, int(self.prior_model.lfo_in_dim) + 1)]
        if use_style:
          labels += ['(signal) Style X', '(signal) Style Y']
        elif use_terr:
          labels += ['(signal) Territory X', '(signal) Territory Y']
        labels += ['(signal) Temperature']
        if use_cfg:
          labels += ['(signal) Style CFG' if use_style else '(signal) CFG Strength']
        if bool(self.prior_model.use_feat_smooth):
          labels += ['(signal) Smoothing']
        if bool(self.prior_model.use_reseed):
          labels += ['(signal) Reseed Trigger']
        self.register_method(
          "prior",
          in_channels=in_ch,
          in_ratio=self._nn_decode_ratio,
          out_channels=total_params,
          out_ratio=self.pretrained.resampling_factor,
          input_labels=labels,
        )
      else:
        self.register_method(
          "prior",
          in_channels=total_params + 2, # latent transposition + temperature + prediction_strength
          in_ratio=self._nn_decode_ratio,
          out_channels=total_params,
          out_ratio=self.pretrained.resampling_factor,
          input_labels=[f'(signal) Transposition {i}' for i in range(1, total_params+1)] + ['(signal) Temperature', '(signal) Prediction strenght'],
        )

  @torch.jit.export
  def decode(self, params: torch.Tensor):
    # params = params.permute(0, 2, 1)
    # print('params', params.shape)
    # print(self.pretrained.latent_size)
    # print(self.pretrained.num_params)
    latents = params[:, self.pretrained.n_features:, :]
    features = params[:, :self.pretrained.n_features, :]
    # print("Params shape:", params.shape)

    latents = latents.permute(0, 2, 1)
    # latents = self.pretrained.params_to_latents(latents)
    # latents = self.pretrained.denormalize_latents(latents)
    features = features.permute(0, 2, 1)

    if self.pretrained.latent_size == 0:
      latents = torch.zeros(latents.size(0), latents.size(1), 1, device=latents.device)

    synth_params = self.pretrained.decoder(features, latents)
    audio = self.pretrained._synthesize(synth_params, waveshaping_factor=self.waveshaping[0], limit_components=self.limit_components[0],
                                        limit_mode=int(self.limit_mode[0]), spectral_roll=self.spectral_roll[0],
                                        spectral_stretch=self.spectral_stretch[0], spectral_warp=self.spectral_warp[0],
                                        harmonise_amount=self.harmonise_amount[0], harmonise_notes=int(self.harmonise_notes[0]),
                                        harmonise_focus=self.harmonise_focus[0], partial_merge=self.partial_merge[0] > 0.5,
                                        harmonise_cents=[self.harmonise_cents_0[0], self.harmonise_cents_1[0], self.harmonise_cents_2[0],
                                                         self.harmonise_cents_3[0], self.harmonise_cents_4[0], self.harmonise_cents_5[0],
                                                         self.harmonise_cents_6[0], self.harmonise_cents_7[0], self.harmonise_cents_8[0],
                                                         self.harmonise_cents_9[0], self.harmonise_cents_10[0], self.harmonise_cents_11[0]],
                                        tonal_balance=self.tonal_balance[0], bend_range_lo=self.bend_range_lo[0],
                                        bend_range_hi=self.bend_range_hi[0])
    # print("Audio shape before interpolation:", audio.shape)

    # Stage-2 faithful post-net: transform the synth output, conditioned on the full control
    # (features + latents = `params`), blended by postnet_mix (the module blends dry/wet internally).
    if self.has_stage2:
      mix = self.postnet_mix[0]
      if mix > 0.001:
        audio = self.stage2(audio, params, mix)

    if self.resample_ratio != 1:
      audio = F.interpolate(audio, scale_factor=self.resample_ratio, mode='linear')

    # print("Audio shape after interpolation:", audio.shape)

    return audio.float()


  def _setup_encode(self, control_stats: Optional[dict]):
    """
    State and constants for encode(). It returns decode()'s input for the audio: the feature controls
    as training computed them (librosa rms / spectral_centroid frames, scaled between the dataset's
    5th and 95th percentile from cli/control_stats.py) and the latents as the decoder was trained on
    them (encoder mu, causally smoothed like DDSP._smooth_latents; the sampling noise is left out).

    nn~ calls it one buffer at a time, so with batch 1 it streams: the GRU state, the smoothing
    history and a little audio context carry over between calls, and consecutive buffers give the
    same result as one long call. A stream can't look ahead, so each feature comes from the analysis
    window ending at its frame, which training places (frame_length - hop / 2) samples earlier; the
    latents are delayed by the same amount (enc_delay frames, 14 at 2048 / 512 / 128) so features
    and latents line up as in training. Without that, decode(encode(x)) loses most of its envelope
    (correlation with the input 0.62 instead of 0.94 on putxet). Returns the feature names (for
    the nn~ outlet labels).
    """
    enc = self.pretrained.encoder
    ratio = int(self.pretrained.resampling_factor)
    n_features = int(self.pretrained.n_features)
    latents = int(self.pretrained.latent_size)
    feats = list((control_stats or {}).get('features', []))
    if enc is not None and len(feats) != n_features:
      if n_features > 0:
        print(f"encode(): no dataset feature statistics for {n_features} features: its feature outputs are zero")
      feats = []
    for f in feats:
      if f['function'] not in ('rms', 'spectral_centroid'):
        raise ValueError(f"encode(): feature function {f['function']} is not supported")
    def frame_length(f):
      d = f.get('librosa_defaults', {})
      return int(d.get('frame_length', d.get('n_fft', 2048)))
    lengths = {frame_length(f) for f in feats} or {2048}
    if len(lengths) != 1:
      raise ValueError("encode(): the features must share one frame length")
    frame = lengths.pop()
    smooth = {max(1, int(round(int(f.get('smoothing_kernel_size', 1)) / ratio))) for f in feats} or {1}

    self.enc_ratio = ratio
    self.enc_frame = frame
    # the encoder's own analysis window needs as much context (2048 for the 'logmel' / 'logstft' inputs)
    enc_win = int(enc._n_fft) if enc is not None and bool(enc._log_input) else 0
    self.enc_ctx = int(math.ceil(max(frame, 512, enc_win) / ratio)) * ratio
    self.enc_latents = latents
    self.enc_features = n_features
    k = int(getattr(self.pretrained, '_latent_smoothing_kernel', 1))
    self.enc_smooth = (k + 1 if k % 2 == 0 else k) if k > 1 else 1   # as _smooth_latents
    self.feat_smooth = max(smooth)
    self.has_feature_stats = len(feats) > 0
    hop = int(feats[0].get('librosa_defaults', {}).get('hop_length', 512)) if feats else 512
    # training's linear resampling puts feature frame n at control frame (n + 0.5) hop / ratio - 0.5 and its window
    # ends at n hop + frame; a streamed frame j's window ends at (j + 1) ratio: so the lag is (frame - hop / 2) / ratio
    # - 0.5 frames (13.5 -> 14 at 2048 / 512 / 128, as before; exactly 3 at 1024 / 256 / 256, where 4 was a frame off)
    self.enc_delay = int(round((frame - hop / 2) / ratio - 0.5)) if feats else 0

    hidden = enc._hidden_state if enc is not None else torch.zeros(1, 1, 1)
    self.register_buffer('_enc_audio', torch.zeros(1, self.enc_ctx), persistent=False)
    self.register_buffer('_enc_hidden', torch.zeros_like(hidden), persistent=False)
    self.register_buffer('_enc_hist', torch.zeros(1, max(1, self.enc_smooth - 1), max(1, latents)), persistent=False)
    self.register_buffer('_feat_hist', torch.zeros(1, max(1, n_features), max(1, self.feat_smooth - 1)), persistent=False)
    self.register_buffer('_lat_delay', torch.zeros(1, max(1, latents), max(1, self.enc_delay)), persistent=False)
    self.register_buffer('_enc_window', torch.hann_window(frame, periodic=True), persistent=False)
    sr = float(feats[0].get('librosa_defaults', {}).get('sr', 22050.0)) if feats else 22050.0
    for f in feats:
      if f['function'] == 'spectral_centroid':
        sr = float(f.get('librosa_defaults', {}).get('sr', 22050.0))
    self.register_buffer('_enc_freqs', torch.arange(frame // 2 + 1, dtype=torch.float32) * sr / frame, persistent=False)

    def column(key, default, dtype=torch.float32):
      return torch.tensor([f.get(key, default) for f in feats] or [default], dtype=dtype)
    self.register_buffer('_feat_kind', torch.tensor([0 if f['function'] == 'rms' else 1 for f in feats] or [0], dtype=torch.long), persistent=False)
    self.register_buffer('_feat_lo', column('lo', 0.0), persistent=False)
    self.register_buffer('_feat_hi', column('hi', 1.0), persistent=False)
    norm_kind, norm_a, norm_b = [], [], []
    for f in feats:
      n = f.get('normalization') or {}
      if 'mean' in n and 'std' in n:
        norm_kind.append(1); norm_a.append(float(n['mean'])); norm_b.append(float(n['std']))
      elif 'min' in n and 'max' in n:
        norm_kind.append(2); norm_a.append(float(n['min'])); norm_b.append(float(n['max']))
      else:
        norm_kind.append(0); norm_a.append(0.0); norm_b.append(1.0)
    self.register_buffer('_feat_norm', torch.tensor(norm_kind or [0], dtype=torch.long), persistent=False)
    self.register_buffer('_feat_a', torch.tensor(norm_a or [0.0]), persistent=False)
    self.register_buffer('_feat_b', torch.tensor(norm_b or [1.0]), persistent=False)
    return [f['name'].capitalize() for f in feats] or [f'Feature {i}' for i in range(1, n_features + 1)]

  @torch.jit.export
  def reset_encoder(self):
    """Starts encode()'s stream from silence."""
    self._enc_audio.zero_()
    self._enc_hidden.zero_()
    self._enc_hist.zero_()
    self._feat_hist.zero_()
    self._lat_delay.zero_()

  @torch.jit.export
  def encode(self, audio: torch.Tensor):
    if self.pretrained.encoder is None:
      raise RuntimeError("encode() requested but the pretrained model has no encoder (latent_size=0)")
    else:
      # only compiled when the encoder is there (so --no_encode exports contain no stft / fft)
      return self._encode(audio)

  def _encode(self, audio: torch.Tensor) -> torch.Tensor:
    enc = self.pretrained.encoder
    # one signal, as in training (channels summed), at the model's rate
    x = audio.sum(1) if audio.dim() == 3 else audio
    if self.resample_ratio != 1.0:
      x = F.interpolate(x.unsqueeze(1), scale_factor=1.0 / self.resample_ratio, mode='linear').squeeze(1)
    R = self.enc_ratio
    n = (x.shape[-1] // R) * R
    x = x[:, :n]
    B = x.shape[0]
    frames = n // R
    stream = B == 1
    ctx = self._enc_audio if stream else torch.zeros(B, self.enc_ctx, dtype=x.dtype, device=x.device)
    xa = torch.cat([ctx, x], -1)
    if stream:
      self._enc_audio.copy_(xa[:, xa.shape[-1] - self.enc_ctx:])

    # latents: the encoder's steps (as VariationalEncoder.forward), with the context frames dropped
    # before the GRU, whose state this module keeps
    mel = enc.spectrum(xa)
    mel = F.interpolate(mel, size=xa.shape[-1], mode='nearest')
    z = F.interpolate(mel, scale_factor=1.0 / R, mode='linear').permute(0, 2, 1)
    z = z[:, self.enc_ctx // R:, :]
    z = enc.normalization(z)
    h = self._enc_hidden if stream else torch.zeros(self._enc_hidden.shape[0], B, self._enc_hidden.shape[2], dtype=z.dtype, device=z.device)
    z, hn = enc.gru(z, h)
    if stream:
      self._enc_hidden.copy_(hn)
    z = enc.mu_logvar_out(enc.bottleneck(z))
    mu = z[:, :, :self.enc_latents]   # [B, frames, latents]
    K = self.enc_smooth
    if K > 1:
      hist = self._enc_hist if stream else torch.zeros(B, K - 1, self.enc_latents, dtype=mu.dtype, device=mu.device)
      full = torch.cat([hist, mu], 1)
      if stream:
        self._enc_hist.copy_(full[:, full.shape[1] - (K - 1):, :])
      c = torch.cumsum(F.pad(full, [0, 0, 1, 0]), 1)
      mu = (c[:, K:, :] - c[:, :c.shape[1] - K, :]) / K

    # features: the analysis window ending at each frame
    feats = torch.zeros(B, self.enc_features, frames, dtype=x.dtype, device=x.device)
    if self.has_feature_stats:
      win = xa[:, self.enc_ctx + R - self.enc_frame:].unfold(-1, self.enc_frame, R)   # [B, frames, frame]
      rms = torch.sqrt((win * win).mean(-1))
      spec = torch.abs(torch.fft.rfft(win * self._enc_window, dim=-1))
      total = spec.sum(-1)
      centroid = torch.where(total > 1e-30, (spec * self._enc_freqs).sum(-1) / torch.clamp(total, min=1e-30), torch.zeros_like(total))
      for i in range(self.enc_features):
        raw = rms if int(self._feat_kind[i]) == 0 else centroid
        lo = self._feat_lo[i]
        hi = self._feat_hi[i]
        feats[:, i, :] = (torch.minimum(torch.maximum(raw, lo), hi) - lo) / (hi - lo + 1e-8)
      S = self.feat_smooth
      if S > 1:
        hist = self._feat_hist if stream else torch.zeros(B, self.enc_features, S - 1, dtype=x.dtype, device=x.device)
        full = torch.cat([hist, feats], 2)
        if stream:
          self._feat_hist.copy_(full[:, :, full.shape[2] - (S - 1):])
        c = torch.cumsum(F.pad(full, [1, 0]), 2)
        feats = (c[:, :, S:] - c[:, :, :c.shape[2] - S]) / S
      for i in range(self.enc_features):
        kind = int(self._feat_norm[i])
        if kind == 1:
          feats[:, i, :] = (feats[:, i, :] - self._feat_a[i]) / (self._feat_b[i] + 1e-8)
        elif kind == 2:
          feats[:, i, :] = (feats[:, i, :] - self._feat_a[i]) / (self._feat_b[i] - self._feat_a[i] + 1e-8)

    lat = mu.permute(0, 2, 1)   # [B, latents, frames]
    D = self.enc_delay
    if D > 0:
      past = self._lat_delay if stream else torch.zeros(B, self.enc_latents, D, dtype=lat.dtype, device=lat.device)
      full = torch.cat([past, lat], 2)
      if stream:
        self._lat_delay.copy_(full[:, :, full.shape[2] - D:])
      lat = full[:, :, :frames]
    return torch.cat([feats, lat], 1).float()

  # @torch.jit.export
  # def forward(self, audio: torch.Tensor):
  #   return self.pretrained(audio.squeeze(1)).float()

  @torch.jit.export
  def prior(self, x: torch.Tensor):
    self.prior_model.set_options(int(self.ode_steps[0]), int(self.clock_div[0]))
    return self.prior_model(x)

  @torch.jit.export
  def get_waveshaping(self) -> float:
    return self.waveshaping[0]

  @torch.jit.export
  def set_waveshaping(self, value: float):
    self.waveshaping = (value, )
    return 0

  @torch.jit.export
  def get_postnet_mix(self) -> float:
    return self.postnet_mix[0]

  @torch.jit.export
  def set_postnet_mix(self, value: float):
    self.postnet_mix = (value, )
    return 0


  @torch.jit.export
  def get_limit_components(self) -> float:
    return self.limit_components[0]

  @torch.jit.export
  def set_limit_components(self, value: float):
    self.limit_components = (value, )
    return 0

  @torch.jit.export
  def get_noise_amplitude_attenuation(self) -> float:
    return self.noise_amplitude_attenuation[0]

  @torch.jit.export
  def set_noise_amplitude_attenuation(self, value: float):
    self.noise_amplitude_attenuation = (value, )
    return 0

  @torch.jit.export
  def get_sines_amplitude_attenuation(self) -> float:
    return self.sines_amplitude_attenuation[0]

  @torch.jit.export
  def set_sines_amplitude_attenuation(self, value: float):
    self.sines_amplitude_attenuation = (value, )
    return 0

  @torch.jit.export
  def get_limit_mode(self) -> float:
    return self.limit_mode[0]

  @torch.jit.export
  def set_limit_mode(self, value: float):
    self.limit_mode = (value, )
    return 0

  @torch.jit.export
  def get_spectral_roll(self) -> float:
    return self.spectral_roll[0]

  @torch.jit.export
  def set_spectral_roll(self, value: float):
    self.spectral_roll = (value, )
    return 0

  @torch.jit.export
  def get_spectral_stretch(self) -> float:
    return self.spectral_stretch[0]

  @torch.jit.export
  def set_spectral_stretch(self, value: float):
    self.spectral_stretch = (value, )
    return 0

  @torch.jit.export
  def get_spectral_warp(self) -> float:
    return self.spectral_warp[0]

  @torch.jit.export
  def set_spectral_warp(self, value: float):
    self.spectral_warp = (value, )
    return 0

  @torch.jit.export
  def get_bend_range_lo(self) -> float:
    return self.bend_range_lo[0]

  @torch.jit.export
  def set_bend_range_lo(self, value: float):
    self.bend_range_lo = (value, )
    return 0

  @torch.jit.export
  def get_bend_range_hi(self) -> float:
    return self.bend_range_hi[0]

  @torch.jit.export
  def set_bend_range_hi(self, value: float):
    self.bend_range_hi = (value, )
    return 0

  @torch.jit.export
  def get_harmonise_amount(self) -> float:
    return self.harmonise_amount[0]

  @torch.jit.export
  def set_harmonise_amount(self, value: float):
    self.harmonise_amount = (value, )
    return 0

  @torch.jit.export
  def get_harmonise_notes(self) -> float:
    return self.harmonise_notes[0]

  @torch.jit.export
  def set_harmonise_notes(self, value: float):
    self.harmonise_notes = (value, )
    return 0

  @torch.jit.export
  def get_harmonise_focus(self) -> float:
    return self.harmonise_focus[0]

  @torch.jit.export
  def set_harmonise_focus(self, value: float):
    self.harmonise_focus = (value, )
    return 0

  @torch.jit.export
  def get_harmonise_cents_0(self) -> float:
    return self.harmonise_cents_0[0]

  @torch.jit.export
  def set_harmonise_cents_0(self, value: float):
    self.harmonise_cents_0 = (value, )
    return 0

  @torch.jit.export
  def get_harmonise_cents_1(self) -> float:
    return self.harmonise_cents_1[0]

  @torch.jit.export
  def set_harmonise_cents_1(self, value: float):
    self.harmonise_cents_1 = (value, )
    return 0

  @torch.jit.export
  def get_harmonise_cents_2(self) -> float:
    return self.harmonise_cents_2[0]

  @torch.jit.export
  def set_harmonise_cents_2(self, value: float):
    self.harmonise_cents_2 = (value, )
    return 0

  @torch.jit.export
  def get_harmonise_cents_3(self) -> float:
    return self.harmonise_cents_3[0]

  @torch.jit.export
  def set_harmonise_cents_3(self, value: float):
    self.harmonise_cents_3 = (value, )
    return 0

  @torch.jit.export
  def get_harmonise_cents_4(self) -> float:
    return self.harmonise_cents_4[0]

  @torch.jit.export
  def set_harmonise_cents_4(self, value: float):
    self.harmonise_cents_4 = (value, )
    return 0

  @torch.jit.export
  def get_harmonise_cents_5(self) -> float:
    return self.harmonise_cents_5[0]

  @torch.jit.export
  def set_harmonise_cents_5(self, value: float):
    self.harmonise_cents_5 = (value, )
    return 0

  @torch.jit.export
  def get_harmonise_cents_6(self) -> float:
    return self.harmonise_cents_6[0]

  @torch.jit.export
  def set_harmonise_cents_6(self, value: float):
    self.harmonise_cents_6 = (value, )
    return 0

  @torch.jit.export
  def get_harmonise_cents_7(self) -> float:
    return self.harmonise_cents_7[0]

  @torch.jit.export
  def set_harmonise_cents_7(self, value: float):
    self.harmonise_cents_7 = (value, )
    return 0

  @torch.jit.export
  def get_harmonise_cents_8(self) -> float:
    return self.harmonise_cents_8[0]

  @torch.jit.export
  def set_harmonise_cents_8(self, value: float):
    self.harmonise_cents_8 = (value, )
    return 0

  @torch.jit.export
  def get_harmonise_cents_9(self) -> float:
    return self.harmonise_cents_9[0]

  @torch.jit.export
  def set_harmonise_cents_9(self, value: float):
    self.harmonise_cents_9 = (value, )
    return 0

  @torch.jit.export
  def get_harmonise_cents_10(self) -> float:
    return self.harmonise_cents_10[0]

  @torch.jit.export
  def set_harmonise_cents_10(self, value: float):
    self.harmonise_cents_10 = (value, )
    return 0

  @torch.jit.export
  def get_harmonise_cents_11(self) -> float:
    return self.harmonise_cents_11[0]

  @torch.jit.export
  def set_harmonise_cents_11(self, value: float):
    self.harmonise_cents_11 = (value, )
    return 0

  @torch.jit.export
  def get_ode_steps(self) -> float:
    return self.ode_steps[0]

  @torch.jit.export
  def set_ode_steps(self, value: float):
    self.ode_steps = (value, )
    return 0

  @torch.jit.export
  def get_clock_div(self) -> float:
    return self.clock_div[0]

  @torch.jit.export
  def set_clock_div(self, value: float):
    self.clock_div = (value, )
    return 0

  @torch.jit.export
  def get_tonal_balance(self) -> float:
    return self.tonal_balance[0]

  @torch.jit.export
  def set_tonal_balance(self, value: float):
    self.tonal_balance = (value, )
    return 0

  @torch.jit.export
  def get_partial_merge(self) -> float:
    return self.partial_merge[0]

  @torch.jit.export
  def set_partial_merge(self, value: float):
    self.partial_merge = (value, )
    return 0


class FakePrior(torch.nn.Module):
  @torch.jit.export
  def set_options(self, steps: int, clock_div: int):
    """Flow-prior options (ScriptedDDSP's ode_steps / clock_div attributes); no-op here."""
    pass

  def forward(self, x: torch.Tensor):
    return torch.zeros_like(x)


class PriorWrapper(torch.nn.Module):
  def __init__(self, prior: Prior, resample_ratio: float = 1.0):
    super().__init__()

    self.prior = prior
    self.resample_ratio = resample_ratio

    self.max_len = self.prior._max_len
    self.init_primer_len = self.max_len // 4
    self.current_buffer_len = self.init_primer_len
    self.register_buffer("prior_buffer", torch.zeros(1, self.max_len, self.prior._num_controls))
    # self.prior_buffer = torch.randn(1, self.max_len, self.prior._num_params)


  def append_to_buffer(self, x: torch.Tensor):
    """
    Appends the input tensor to the prior buffer, if the buffer is full,
    it is reset to the initial primer length.

    Args:
      x, torch.Tensor[batch_size, seq_len, num_params]
    """
    x = x[:1, ...] # only first in batch
    seq_len = x.shape[1]

    # TODO: Is this correct?
    if self.current_buffer_len + seq_len > self.max_len:
      if seq_len >= self.init_primer_len:
        # If seq_len is greater than or equal to init_primer_len, just keep the last init_primer_len elements from x
        self.prior_buffer[:, :self.init_primer_len, :] = x[:, -self.init_primer_len:, :]
      else:
        # Shift the last init_primer_len - seq_len elements to the beginning
        self.prior_buffer[:, :self.init_primer_len - seq_len, :] = self.prior_buffer[:, -self.init_primer_len + seq_len:, :].clone()
        # Place x at the end of the primer region
        self.prior_buffer[:, self.init_primer_len - seq_len:self.init_primer_len, :] = x
      self.current_buffer_len = self.init_primer_len
    else:
      self.prior_buffer[:, self.current_buffer_len:self.current_buffer_len+seq_len, :] = x
      self.current_buffer_len += seq_len


  @torch.jit.export
  def set_options(self, steps: int, clock_div: int):
    """Flow-prior options (ScriptedDDSP's ode_steps / clock_div attributes); no-op here."""
    pass

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    Args:
      x, torch.Tensor[batch_size, num_params + 1, seq_len]
    """
    # self.append_to_buffer(x.permute(0, 2, 1))

    # Ignore the batch dimension
    transposition = x[:1, :-2, :]
    temperature = x[:1, -2, :]
    prediction_annealing = 1 - x[:1, -1, :]

    steps = x.shape[-1]

    output = torch.zeros(1, steps, self.prior._num_controls)
    local_buffer = self.prior_buffer.clone()
    current_len = self.current_buffer_len

    for i in range(steps):
      prime = local_buffer[:, :current_len, :]
      logits = self.prior(prime)
      latent = self.prior.sample(logits, temperature=temperature[0, i])[:, -1:, :]

      # transpose
      # print('latent', latent.shape, 'transpositions', transposition[:, :, i].shape)
      latent *= prediction_annealing[:, i]
      latent += transposition[:, :, i]

      local_buffer[:, current_len:current_len+1, :] = latent
      output[:, i, :] = latent[:, 0, :]

      current_len += 1

      if current_len >= self.max_len:
        local_buffer[:, :self.init_primer_len, :] = local_buffer[:, -self.init_primer_len:, :].clone()
        current_len = self.init_primer_len

    if x.size(0) > 1:
      output = output.repeat_interleave(x.size(0), dim=0)

    self.append_to_buffer(output)

    if self.resample_ratio != 1:
      output = F.interpolate(output.permute(0, 2, 1), scale_factor=self.resample_ratio, mode='linear').permute(0, 2, 1)

    return output.permute(0, 2, 1).float()


class LatentCompressorDecodeOnly(torch.nn.Module):
  def __init__(self, vq: torch.nn.Module, decoder: torch.nn.Module, compression_ratio: int):
    super().__init__()
    self.vq = vq
    self.decoder = decoder
    self.compression_ratio = int(compression_ratio)

  def decode_codes(self, indices: torch.Tensor, output_len: Optional[int] = None) -> torch.Tensor:
    z_q = self.vq.embed(indices)
    x_hat = self.decoder(z_q, None)

    if output_len is not None:
      T_out = int(x_hat.shape[1])
      if T_out > output_len:
        x_hat = x_hat[:, :output_len, :]
      elif T_out < output_len:
        x_hat = F.pad(x_hat, (0, 0, 0, output_len - T_out))

    return x_hat

  def forward(self, indices: torch.Tensor, output_len: Optional[int] = None) -> torch.Tensor:
    return self.decode_codes(indices, output_len=output_len)


def _compute_style_table(prior, cfg):
  """Per-track style centroids [num_territories, style_dim] for the XY-pad style map.

  Mean of the StyleEncoder over real token-windows of each track (from the prior token cache)."""
  import glob as _glob
  import random as _r
  from collections import defaultdict
  from ddsp.prior.dataset import PriorTokenSequenceDataset
  ds_path = str((cfg.get('data', {}) or {}).get('dataset_path', '')).rstrip('/')
  caches = _glob.glob(os.path.join(ds_path, 'prior_tokens_cache_*.lmdb'))
  if not caches:
    caches = _glob.glob(os.path.join(os.path.dirname(ds_path), 'prior_tokens_cache_*.lmdb'))
  if not caches:
    print("WARNING: no prior token cache found; style XY map disabled.")
    return None
  cache = sorted(caches, key=os.path.getmtime)[-1]
  ds = PriorTokenSequenceDataset(cache, in_memory=False)
  nter = int(getattr(prior, '_num_territories', 0))
  if nter <= 0:
    return None
  byt = defaultdict(list)
  _r.seed(0)  # deterministic centroid sampling -> reproducible style map (terrain matches the shipped .ts)
  idxs = _r.sample(range(len(ds)), min(4000, len(ds)))
  for i in idxs:
    item = ds[i]
    # Territory is the LAST tuple element (index 2 with a cond envelope -> (tok, cond, terr);
    # index 1 without one -> (tok, terr)). Style-only models have no cond envelope, so index by -1.
    byt[int(item[-1])].append(item[0])
  sd = int(prior._style_dim)
  dev = next(prior.parameters()).device  # cache windows are on CPU; match the (possibly-GPU) encoder
  cents = []
  with torch.no_grad():
    for t in range(nter):
      ws = byt.get(t, [])
      if len(ws) == 0:
        cents.append(torch.zeros(sd, device=dev))
      else:
        cents.append(prior._encode_style(torch.stack(ws[:120]).to(dev)).mean(0))
  return torch.stack(cents).float().cpu()  # [T, style_dim]


class PriorDiscreteWrapper(torch.nn.Module):
  """Realtime nn~ wrapper for the (joint-codebook) discrete prior.

  Control layout in `forward(x)` (x: [B, C, steps], C = lfo_in_dim + 2 + 1 + use_cfg):
    [0 : lfo_in_dim)        -> LFO control envelope (ALWAYS exposed; only the first cond_dim are fed
                               to the model, the rest are inert -> stable layout even when cond_dim=0)
    [lfo_in_dim : +2)       -> normalised 2-D "territory map" coordinate (blends zones)
    [lfo_in_dim+2]          -> temperature (sampling randomness)
    [lfo_in_dim+3]          -> CFG scale (territory contrast/strength; 1=off, >1 amplifies) [if available]
    [..]                    -> Smoothing (one-pole LPF on ALL control trajectories; 0=off..0.95 sluggish)
    [last]                  -> Reseed Trigger (rising edge >0.5 re-anchors the prior to a fresh phrase)
  No transposition, no prediction-strength. Joint (WS4) models sample the N codebooks
  autoregressively per frame (on-manifold); independent models fall back to per-codebook sampling.
  CFG runs a second (null-territory) KV cache in lockstep and guides each codebook's logits.
  """
  def __init__(self, prior: PriorDiscrete, compressor: torch.nn.Module, resample_ratio: float = 1.0,
               n_feature_channels: int = 2, terr_map_temp: float = 0.5, decode_lookahead: int = 2,
               style_table: Optional[torch.Tensor] = None, lfo_inputs: int = 4):
    super().__init__()

    # KV-cached incremental prior (weights mapped from the trained PriorDiscrete).
    self.kv = KVCachedPrior(prior)
    # Optional causal one-pole low-pass on the FEATURE output channels (loudness/centroid), to tame
    # fast generated-feature transients that the synth renders as clicks (percussive material).
    # Coefficient in [0,1): 0 = off; higher = smoother. Live-settable via set_feature_smoothing.
    self.n_feat_smooth = int(n_feature_channels)
    self.compressor = compressor
    self.resample_ratio = resample_ratio

    self.max_len = int(prior._max_len)
    self.init_primer_len = int(self.max_len // 4)
    self.num_codebooks = int(prior.num_codebooks)
    self.codebook_size = int(prior.codebook_size)
    self.start_id = int(getattr(prior, 'start_token_id', self.codebook_size))
    self.compression_ratio = int(getattr(self.compressor, 'compression_ratio', 32))

    self.is_joint = bool(getattr(prior, '_joint', False))
    self.cond_dim = int(getattr(prior, '_cond_dim', 0))
    self.use_cond = self.cond_dim > 0
    # Always EXPOSE at least `lfo_inputs` LFO inlets so the nn~ control layout stays STABLE across
    # models regardless of whether LFO conditioning is active. When cond_dim < lfo_in_dim the extra
    # inlets are accepted and IGNORED (inert): the model only consumes the first cond_dim of them.
    # This keeps a fixed [LFO | XY | temp | ...] layout so a Max patch built for an LFO model still
    # lines up on a model trained with cond_envelope=false (cond_dim=0). See forward().
    self.lfo_in_dim = max(self.cond_dim, int(lfo_inputs))
    self.num_territories = int(getattr(prior, '_num_territories', 0))
    self.d_model = int(prior._d_model)
    # STYLE on the XY pad: a learned global style code (style_dim) blended from per-track centroids,
    # mapped to 2-D (PCA). When present it REPLACES territory on the XY pad (style is the steering).
    self.style_dim = int(getattr(prior, '_style_dim', 0))
    self.has_style = bool(self.kv.has_style and style_table is not None and self.style_dim > 0)
    self.use_style = self.has_style
    # Territory only drives the XY pad when there is no style encoder.
    self.use_terr_map = (self.num_territories > 0) and (not self.use_style)
    self.use_map = self.use_terr_map or self.use_style  # 2 XY channels either way
    # CFG: joint + a learned uncond null. Territory: the cfg-dropout row. Style: the zero-style null
    # (style_dropout > 0). Both guide each codebook's logits toward (cond - uncond).
    self._style_dropout = float(getattr(prior, '_style_dropout', 0.0))
    self.use_cfg = bool(self.is_joint and (
        (self.use_terr_map and int(self.kv.territory_weight.shape[0]) > self.num_territories)
        or (self.use_style and self._style_dropout > 0.0)))
    # nn~ inputs: [LFO(cond_dim) | (Style|Territory)X,Y | Temperature | (CFG) | Smoothing | Reseed].
    self.use_feat_smooth = int(n_feature_channels) > 0
    self.use_reseed = True  # beat-synced phrase re-anchor (rising-edge trigger)
    self.prior_in_channels = (self.lfo_in_dim
                              + (2 if self.use_map else 0) + 1 + (1 if self.use_cfg else 0)
                              + (1 if self.use_feat_smooth else 0) + (1 if self.use_reseed else 0))
    self.terr_map_temp = float(terr_map_temp)  # blend sharpness of the 2-D map

    with torch.no_grad():
      _dummy = torch.zeros(1, 1, self.num_codebooks, dtype=torch.long)
      _num_controls = int(compressor.decode_codes(_dummy).shape[2])
    self.num_controls = _num_controls

    # 2-D territory map: PCA of the learned territory embeddings (first num_territories rows;
    # the CFG null row is excluded) -> a 2-D coordinate per zone the user can navigate/blend.
    def _pca2(M: torch.Tensor) -> torch.Tensor:
      Mc = M - M.mean(0, keepdim=True)
      try:
        _, _, V = torch.pca_lowrank(Mc, q=2)
        xy = Mc @ V[:, :2]
      except Exception:
        xy = Mc[:, :2]
      return (xy / (xy.std(0, keepdim=True) + 1e-6)).contiguous()

    def _tsne2(M: torch.Tensor) -> torch.Tensor:
      # Even-coverage 2-D style layout. PCA only preserves the high-variance axes (~29% here), so
      # low-variance styles land on top of a neighbour and collapse on the pad (~7/39 unreachable).
      # t-SNE spreads every style into its own separable region (0 unreachable) at the cost of some
      # global-distance fidelity — the right trade when the goal is "hit all styles" on a 2-D pad.
      # Seeded -> deterministic export. Falls back to PCA for tiny corpora.
      n = int(M.shape[0])
      if n < 6:
        return _pca2(M)
      from sklearn.manifold import TSNE
      perp = min(30.0, max(5.0, (n - 1) / 3.0))
      emb = TSNE(n_components=2, perplexity=perp, init="pca", random_state=0).fit_transform(
        M.detach().cpu().float().numpy())
      xy = torch.from_numpy(emb).to(M.dtype)
      return (xy / (xy.std(0, keepdim=True) + 1e-6)).contiguous()

    if self.use_terr_map:
      W = self.kv.territory_weight[:self.num_territories].float()        # [T, D]
      self.register_buffer("territory_xy", _pca2(W))                     # [T, 2]
      self.register_buffer("territory_table", W.contiguous())           # [T, D]
    else:
      self.register_buffer("territory_xy", torch.zeros(1, 2))
      self.register_buffer("territory_table", torch.zeros(1, self.d_model))

    # STYLE 2-D map: t-SNE of the per-track style centroids (passed in at export time), normalised so
    # each pad axis is 0..1 (corners literal). t-SNE (not PCA) so every style gets a separable pad
    # region; the [0,1] mapping uses the layout min/max and the blend temperature is derived from the
    # centroid spacing (below) — dataset-agnostic.
    if self.use_style and style_table is not None:
      St = style_table.float()                                          # [T, style_dim]
      xy = _tsne2(St)                                                   # [T, 2] even-coverage layout
      mn = xy.min(0, keepdim=True).values
      mx = xy.max(0, keepdim=True).values
      xy01 = (xy - mn) / (mx - mn + 1e-6)                               # -> [0,1] per axis
      # Auto blend temperature: 0.5 * mean nearest-neighbour distance^2 in the normalised map, so a
      # pad point on a style snaps to it and the midpoint between two styles blends ~50/50 — invariant
      # to how many tracks / how spread out they are (works for any future dataset).
      if xy01.shape[0] > 1:
        D = torch.cdist(xy01, xy01) + torch.eye(xy01.shape[0]) * 1e9
        d_nn = float(D.min(1).values.mean())
      else:
        d_nn = 1.0
      self._style_temp = float(max(1e-4, 0.5 * d_nn * d_nn))
      self.register_buffer("style_xy", xy01.contiguous())               # [T, 2] in [0,1]
      self.register_buffer("style_table", St.contiguous())             # [T, style_dim]
    else:
      self._style_temp = float(terr_map_temp)
      self.register_buffer("style_xy", torch.zeros(1, 2))
      self.register_buffer("style_table", torch.zeros(1, max(1, self.style_dim)))
    # Reusable zero conditioning: disables territory (style models) and is the style-CFG uncond.
    self.register_buffer("_zero_terr", torch.zeros(1, self.d_model))
    self.register_buffer("_zero_style", torch.zeros(1, max(1, self.style_dim)))
    self.register_buffer("_current_style", torch.zeros(1, max(1, self.style_dim)))

    # CFG: a second KV cache runs the UNCONDITIONED (null-territory) pass in lockstep, plus the
    # null territory embedding (the learned cfg-dropout row at index num_territories).
    self.kv_uncond = KVCachedPrior(prior) if self.use_cfg else self.kv
    if self.use_cfg:
      self.register_buffer("null_terr_vec", self.kv.territory_weight[self.num_territories].view(1, self.d_model).contiguous())
    else:
      self.register_buffer("null_terr_vec", torch.zeros(1, self.d_model))

    _init_buf = torch.zeros(1, self.max_len, self.num_codebooks, dtype=torch.long)
    _init_buf[:, 0, :] = self.start_id
    self.register_buffer("token_buffer", _init_buf)
    self.register_buffer("_current_len", torch.tensor(1, dtype=torch.long))
    # Pending time-context [1, D] predicting the token at index `_current_len` (cond + uncond).
    self.register_buffer("_pending_context", torch.zeros(1, self.d_model))
    self.register_buffer("_pending_context_uncond", torch.zeros(1, self.d_model))
    self.register_buffer("_ctrl_buf", torch.zeros(1, self.compression_ratio, _num_controls))
    self.register_buffer("_ctrl_pos", torch.tensor(self.compression_ratio, dtype=torch.long))

    self.decode_ctx = 8
    self.decode_lookahead = int(decode_lookahead)
    self.register_buffer("_emit_idx", torch.tensor(1, dtype=torch.long))

    # Smoothing low-pass: per-channel running state over ALL control channels (loudness, centroid,
    # latents), control rate, causal; strength from the input channel.
    self.register_buffer("_feat_ema", torch.zeros(1, _num_controls))
    # Reseed: last trigger value (for rising-edge detection across calls).
    self.register_buffer("_reseed_prev", torch.zeros(()))

    self.reset_state()

  def _territory_vec(self, xy: torch.Tensor) -> torch.Tensor:
    """Blend territory embeddings by softmax over -distance^2 to the 2-D map points. Returns [1, D]."""
    d2 = ((self.territory_xy - xy.view(1, 2)) ** 2).sum(-1)             # [T]
    w = torch.softmax(-d2 / self.terr_map_temp, dim=0)                  # [T]
    return (w.view(-1, 1) * self.territory_table).sum(0, keepdim=True)  # [1, D]

  def _style_vec(self, xy: torch.Tensor) -> torch.Tensor:
    """Blend style centroids by softmax over -distance^2 to the [0,1] 2-D style map. Returns [1, style_dim]."""
    d2 = ((self.style_xy - xy.view(1, 2)) ** 2).sum(-1)                 # [T]
    w = torch.softmax(-d2 / self._style_temp, dim=0)                    # [T] (auto-derived temp)
    return (w.view(-1, 1) * self.style_table).sum(0, keepdim=True)      # [1, style_dim]

  def _cond_terr(self, xy: torch.Tensor) -> Optional[torch.Tensor]:
    """territory_vec for the conditioned pass: territory blend, or zeros (disabled) for style models."""
    if self.use_terr_map:
      return self._territory_vec(xy)
    if self.use_style:
      return self._zero_terr
    return None

  def _cond_style(self, xy: torch.Tensor) -> Optional[torch.Tensor]:
    """style_vec for the conditioned pass (None for territory models)."""
    if self.use_style:
      return self._style_vec(xy)
    return None

  def _sample_next(self, h_last: torch.Tensor, temp: float) -> torch.Tensor:
    """Sample one frame's N codebooks from time-context h_last [1, D]. Returns [1, N] long."""
    if self.is_joint:
      return self.kv.depth_sample_last(h_last, temp, 1.0)
    fc = F.linear(h_last, self.kv.fc_weight, self.kv.fc_bias).view(1, self.num_codebooks, self.codebook_size)
    t = temp if temp > 1e-4 else 1e-4
    probs = torch.softmax(fc / t, dim=-1)
    return torch.multinomial(probs.reshape(-1, self.codebook_size), 1).reshape(1, self.num_codebooks)

  @torch.jit.export
  def set_territory(self, t: int):
    # Optional manual default: snap the map to a single zone's 2-D point.
    pass

  @torch.jit.export
  def reset_state(self):
    self.token_buffer.zero_()
    self.token_buffer[:, 0, :] = self.start_id
    terr_c: Optional[torch.Tensor] = self._zero_terr if self.use_style else None
    style_c: Optional[torch.Tensor] = self._current_style if self.use_style else None
    self.kv.reset()
    h = self.kv.decode_context(self.token_buffer[:, :1, :], 0, None, terr_c, style_c)  # [1,1,D]
    self._pending_context.copy_(h[:, -1, :])
    if self.use_cfg:
      terr_u: Optional[torch.Tensor] = self._zero_terr if self.use_style else self.null_terr_vec
      style_u: Optional[torch.Tensor] = self._zero_style if self.use_style else None
      self.kv_uncond.reset()
      hu = self.kv_uncond.decode_context(self.token_buffer[:, :1, :], 0, None, terr_u, style_u)
      self._pending_context_uncond.copy_(hu[:, -1, :])
    self._current_len.fill_(1)
    self._emit_idx.fill_(1)
    self._ctrl_buf.zero_()
    self._ctrl_pos.fill_(self.compression_ratio)
    self._feat_ema.zero_()
    self._reseed_prev.zero_()

  def _reanchor(self):
    """Beat-synced re-seed: drop the token history and re-anchor the prior context to the START
    token (a fresh phrase), WITHOUT interrupting frame emission (current control block plays out)
    or the smoothing state. Conditioning (LFO/territory) keeps coming from the live inputs."""
    self.token_buffer.zero_()
    self.token_buffer[:, 0, :] = self.start_id
    terr_c: Optional[torch.Tensor] = self._zero_terr if self.use_style else None
    style_c: Optional[torch.Tensor] = self._current_style if self.use_style else None
    self.kv.reset()
    h = self.kv.decode_context(self.token_buffer[:, :1, :], 0, None, terr_c, style_c)
    self._pending_context.copy_(h[:, -1, :])
    if self.use_cfg:
      terr_u: Optional[torch.Tensor] = self._zero_terr if self.use_style else self.null_terr_vec
      style_u: Optional[torch.Tensor] = self._zero_style if self.use_style else None
      self.kv_uncond.reset()
      hu = self.kv_uncond.decode_context(self.token_buffer[:, :1, :], 0, None, terr_u, style_u)
      self._pending_context_uncond.copy_(hu[:, -1, :])
    self._current_len.fill_(1)
    self._emit_idx.fill_(1)

  @torch.jit.export
  def set_options(self, steps: int, clock_div: int):
    """Flow-prior options (ScriptedDDSP's ode_steps / clock_div attributes); no-op here."""
    pass

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    steps = int(x.shape[-1])
    if steps <= 0:
      return torch.zeros(1, self.num_controls, 0)

    cd = self.cond_dim
    # Parse the control layout: [LFO(lfo_in_dim) | (Style|Territory)X,Y | Temperature | (CFG) | ...].
    # The LFO block is ALWAYS lfo_in_dim wide; the model consumes only its first cond_dim channels
    # (the rest are inert). Downstream controls therefore always start at `base = lfo_in_dim`, so the
    # layout is identical whether or not LFO conditioning is enabled.
    if self.use_cond:
      cond_in = x[:1, :cd, :].permute(0, 2, 1).contiguous()  # [1, steps, cond_dim]
    else:
      cond_in = torch.zeros(1, steps, 1)
    base = self.lfo_in_dim
    if self.use_map:
      terr_xy_in = x[:1, base:base + 2, :]   # [1, 2, steps]  (Style XY for style models)
      temp_in = x[:1, base + 2, :]           # [1, steps]
      cfg_in = x[:1, base + 3, :] if self.use_cfg else torch.ones(1, steps)
      smooth_idx = base + 3 + (1 if self.use_cfg else 0)
    else:
      terr_xy_in = torch.zeros(1, 2, steps)
      temp_in = x[:1, base, :]
      cfg_in = torch.ones(1, steps)
      smooth_idx = base + 1
    feat_smooth = float(torch.clamp(x[0, smooth_idx, -1], 0.0, 0.999)) if self.use_feat_smooth else 0.0

    # Reseed trigger: rising edge (low->high) re-anchors the prior to a fresh phrase. Detect across
    # this block AND the inter-call boundary so a one-sample bang/ramp is never missed.
    if self.use_reseed:
      reseed_idx = smooth_idx + (1 if self.use_feat_smooth else 0)
      last = float(self._reseed_prev.item())
      fired = False
      for t in range(steps):
        v = float(x[0, reseed_idx, t])
        if v > 0.5 and last <= 0.5:
          fired = True
        last = v
      self._reseed_prev.fill_(last)
      if fired:
        self._reanchor()

    current_len = int(self._current_len.item())
    emit_idx    = int(self._emit_idx.item())
    ctrl_buf    = self._ctrl_buf.clone()
    ctrl_pos    = int(self._ctrl_pos.item())
    pending     = self._pending_context            # [1, D], predicts token at index current_len
    pending_u   = self._pending_context_uncond     # [1, D], unconditioned (null-territory) pass

    out = torch.zeros(1, steps, self.num_controls)
    frames_written = 0
    CR = self.compression_ratio

    for _iter in range(steps + CR):
      if frames_written >= steps:
        break

      if ctrl_pos >= CR:
        while current_len < emit_idx + 1 + self.decode_lookahead:
          ti = int(min(steps - 1, frames_written))
          # Per-token conditioning sampled from the (slow) input controls at the current frame.
          cond_tok = cond_in[:, ti:ti + 1, :] if self.use_cond else None      # [1,1,cond_dim]
          xy = terr_xy_in[0, :, ti]
          tvec = self._cond_terr(xy)            # territory blend, or zeros (style models), or None
          svec = self._cond_style(xy)           # style blend (None for territory models)
          if self.use_style and svec is not None:
            self._current_style.copy_(svec)     # remember for reseed/reanchor START decode
          # uncond conditioning: style-CFG zeros the style; territory-CFG uses the null row.
          tvec_u: Optional[torch.Tensor] = self._zero_terr if self.use_style else self.null_terr_vec
          svec_u: Optional[torch.Tensor] = self._zero_style if self.use_style else None
          temp = float(torch.clamp(temp_in[:, ti], min=1e-4).item())
          cfg = float(cfg_in[0, ti])

          if current_len >= self.max_len:
            shift = current_len - self.init_primer_len
            self.token_buffer[:, :self.init_primer_len, :] = self.token_buffer[:, shift:current_len, :].clone()
            current_len = self.init_primer_len
            emit_idx = emit_idx - shift
            self.kv.reset()
            reprimed = self.kv.decode_context(self.token_buffer[:, :current_len, :], 0, None, tvec, svec)
            pending = reprimed[:, -1, :]
            if self.use_cfg:
              self.kv_uncond.reset()
              reprimed_u = self.kv_uncond.decode_context(self.token_buffer[:, :current_len, :], 0, None, tvec_u, svec_u)
              pending_u = reprimed_u[:, -1, :]

          # Sample the next frame's codebooks (CFG-guided when enabled).
          if self.use_cfg:
            samples = self.kv.depth_sample_last_cfg(pending, pending_u, temp, 1.0, cfg)  # [1, N]
          else:
            samples = self._sample_next(pending, temp)                                   # [1, N]
          self.token_buffer[:, current_len:current_len + 1, :] = samples.unsqueeze(1)
          # Advance the cache(s) by feeding the just-sampled token with its conditioning.
          advanced = self.kv.decode_context(samples.unsqueeze(1), 0, cond_tok, tvec, svec)
          pending = advanced[:, -1, :]
          if self.use_cfg:
            advanced_u = self.kv_uncond.decode_context(samples.unsqueeze(1), 0, cond_tok, tvec_u, svec_u)
            pending_u = advanced_u[:, -1, :]
          current_len += 1

        lo = max(0, emit_idx - self.decode_ctx)
        hi = emit_idx + 1 + self.decode_lookahead
        decode_win = self.token_buffer[:, lo:hi, :].clamp(min=0, max=self.codebook_size - 1)
        decoded    = self.compressor.decode_codes(decode_win)
        off        = emit_idx - lo
        ctrl_buf   = decoded[:, off * CR:(off + 1) * CR, :].detach()
        ctrl_pos   = 0
        emit_idx  += 1

      take = min(steps - frames_written, CR - ctrl_pos)
      out[:, frames_written:frames_written + take, :] = ctrl_buf[:, ctrl_pos:ctrl_pos + take, :]
      frames_written += take
      ctrl_pos       += take

    out = out.permute(0, 2, 1)  # [1, D, steps]

    # Causal one-pole low-pass over ALL control trajectories (loudness/centroid/latents) at control
    # rate, state carried across calls. A global "smoothness" macro from the Smoothing input channel
    # (0=off .. ~0.95 very sluggish).
    a = feat_smooth
    if a > 0.0:
      ema = self._feat_ema  # [1, num_controls]
      for t in range(steps):
        ema = a * ema + (1.0 - a) * out[:, :, t]
        out[:, :, t] = ema
      self._feat_ema.copy_(ema)

    self._current_len.fill_(current_len)
    self._emit_idx.fill_(emit_idx)
    self._pending_context.copy_(pending)
    if self.use_cfg:
      self._pending_context_uncond.copy_(pending_u)
    self._ctrl_buf.copy_(ctrl_buf)
    self._ctrl_pos.fill_(ctrl_pos)

    if x.size(0) > 1:
      out = out.repeat_interleave(x.size(0), dim=0)
    if self.resample_ratio != 1:
      out = F.interpolate(out, scale_factor=self.resample_ratio, mode='linear')

    return out.float()


class ONNXDDSP(torch.nn.Module):
  def __init__(self,
               pretrained: DDSP):
    super().__init__()

    self.pretrained = pretrained

  def decode(self, latents: torch.Tensor):
    synth_params = self.pretrained.decoder(latents.permute(0, 2, 1))
    audio = self.pretrained._synthesize(synth_params)
    return audio

  def encode(self, audio: torch.Tensor):
    if self.pretrained.encoder is None:
      raise RuntimeError("encode() requested but the pretrained model has no encoder (latent_size=0)")
    mu, scale = self.pretrained.encoder(audio.squeeze(1))
    latents, _ = self.pretrained.encoder.reparametrize(mu, scale)
    return latents.permute(0, 2, 1)

  def forward(self, audio: torch.Tensor):
    return self.pretrained(audio.squeeze(1))


def _reconstruct_control_space(checkpoint_path):
  """Rebuild a minimal ControlSpace (features + latents) from a DDSP checkpoint's hparams."""
  ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
  hparams = ckpt.get('hyper_parameters', {})
  feature_dim = int(hparams.get('feature_dim', 0))
  latent_size = int(hparams.get('latent_size', 0))
  fields = []
  if feature_dim > 0:
    fields.append(ControlField(name='features', dim=feature_dim, source='feature', extractor=None))
  if latent_size > 0:
    fields.append(ControlField(name='latents', dim=latent_size, source='latent', extractor=None))
  if len(fields) == 0:
    raise RuntimeError("Checkpoint missing feature_dim/latent_size hparams; cannot reconstruct ControlSpace.")
  return ControlSpace(tuple(fields)), feature_dim, latent_size


def load_discrete_wrapper(config, cfg, device='cpu'):
  """Load PriorDiscrete + LatentCompressor + DDSP and build the PriorDiscreteWrapper for a discrete-prior
  model. Returns (wrapper, compressor, prior_discrete, ddsp, feature_dim, latent_size).

  Mirrors the exporter's discrete branch so offline tools (e.g. terrain rendering) reuse the EXACT same
  pad geometry as the shipped .ts. The DDSP is loaded with streaming=False (whole-sequence offline render,
  matching cli/generate_prior_discrete_audio)."""
  disc = (cfg.get('prior', {}) or {}).get('discrete', {}) or {}
  checkpoint_path = find_checkpoint(config.model_directory, typ=config.type)

  if getattr(config, 'prior_checkpoint', None):
    prior_ckpt = config.prior_checkpoint
  else:
    prior_ckpt = (find_checkpoint(config.prior_directory, typ='last', return_none=True)
                  or find_checkpoint(config.prior_directory, typ=config.type))
  # Load + build the wrapper on CPU (the wrapper __init__ probes the codec with a CPU dummy tensor),
  # then move everything to the compute device at the end.
  prior_discrete = PriorDiscrete.load_from_checkpoint(prior_ckpt, strict=False, **weights_only_false_kwargs(PriorDiscrete.load_from_checkpoint)).to('cpu')
  prior_discrete.eval(); prior_discrete._trainer = L.Trainer()

  if getattr(config, 'compressor_checkpoint', None) is None:
    raise RuntimeError("compressor checkpoint required (set --compressor_checkpoint or use --config).")
  comp_full = LatentCompressor.load_from_checkpoint(config.compressor_checkpoint, strict=False, **weights_only_false_kwargs(LatentCompressor.load_from_checkpoint)).to('cpu')
  comp_full.eval(); comp_full._trainer = L.Trainer()
  compressor = LatentCompressorDecodeOnly(
    vq=comp_full.vq, decoder=comp_full.decoder,
    compression_ratio=int(getattr(comp_full, 'compression_ratio', 32))).to('cpu')
  compressor.eval()

  # Offline whole-sequence render (not the cached-conv streaming path used to script the .ts).
  cc.use_cached_conv(False)
  control_space, feature_dim, latent_size = _reconstruct_control_space(checkpoint_path)
  ddsp = DDSP.load_from_checkpoint(checkpoint_path, strict=False, streaming=False, device='cpu',
                                   **weights_only_false_kwargs(DDSP.load_from_checkpoint),
                                   control_space=control_space).to('cpu')
  ddsp.streaming(False)
  if getattr(config, 'rebake_noise', 'none') != 'none':
    from ddsp.synths.rebake import rebake_noise
    rebake_noise(ddsp, flatten=config.rebake_noise == 'flat16lin')

  style_table = None
  if int(getattr(prior_discrete, '_style_dim', 0)) > 0:
    style_table = _compute_style_table(prior_discrete, cfg)
  target_fs = getattr(config, 'target_fs', None) or float(ddsp.fs)
  wrapper = PriorDiscreteWrapper(prior_discrete, compressor, resample_ratio=(target_fs / float(ddsp.fs)),
                                 n_feature_channels=feature_dim,
                                 terr_map_temp=float(disc.get('terr_map_temp', 0.5)),
                                 decode_lookahead=int(disc.get('decode_lookahead', 2)),
                                 style_table=style_table,
                                 lfo_inputs=int(disc.get('lfo_inputs', 4)))

  prior_discrete = prior_discrete.to(device); compressor = compressor.to(device)
  ddsp = ddsp.to(device); wrapper = wrapper.to(device)
  return wrapper, compressor, prior_discrete, ddsp, feature_dim, latent_size


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('--config', type=str, default=None,
                      help='Experiment config (name in configs/ or a path). Derives all checkpoint '
                           'paths, prior_kind, target_fs and output_path from experiment.name/training_dir.')
  parser.add_argument('--model_directory', type=str, default=None, help='DDSP synth training dir (derived from --config if omitted)')
  parser.add_argument('--prior_directory', type=str, default=None, help='Prior training dir (derived from --config if omitted)')
  parser.add_argument('--output_path', type=str, default=None,
                      help='Output .plaud path (default models/<experiment.name>.plaud from --config). The model, its '
                           'metadata and terrain go into this one file (docs/PLAUD_MODEL_FORMAT.md). For nn~ / Max, '
                           'unpack it with tools/plaud_to_legacy.py.')
  parser.add_argument('--model_id', type=str, default=None, help='model id (default: the output file stem)')
  parser.add_argument('--model_name', type=str, default=None, help='display name (default: the id)')
  parser.add_argument('--description', type=str, default=None, help='one line for model.json')
  parser.add_argument('--streaming', type=bool, default=True, help='Whether to use streaming mode')
  parser.add_argument('--type', default='best', help='Type of model to export', choices=['best', 'last'])
  parser.add_argument('--target_fs', type=float, default=None, help='Target sampling rate (defaults to the model fs from --config)')
  parser.add_argument('--prior_kind', default=None, choices=['mulaw', 'discrete'], help='Derived from cfg.prior.discrete.enabled if omitted')
  parser.add_argument('--compressor_checkpoint', type=str, default=None, help='LatentCompressor checkpoint (derived from --config for prior_kind=discrete)')
  parser.add_argument('--prior_checkpoint', type=str, default=None, help='Explicit prior checkpoint (overrides best_acc auto-pick)')
  parser.add_argument('--no_encode', dest='register_encode', action='store_false', default=True,
                      help='Do not register the audio->latent encode() method. Drops the encoder '
                           'melspectrogram (torch.stft), so the exported model loads in nn~ builds with '
                           'an older libtorch. Use for generative prior-only instruments.')
  parser.add_argument('--emit_terrain', dest='emit_terrain', action='store_true', default=True,
                      help='Also write <output>_terrain.json + .png (style/territory pad terrain for Max). Default on.')
  parser.add_argument('--no_emit_terrain', dest='emit_terrain', action='store_false',
                      help='Disable the terrain artifact.')
  parser.add_argument('--terrain_grid', type=int, default=24,
                      help='Terrain feature sampling: N>0 measures features on an NxN grid of interpolated '
                           'pad points (real landscape); 0 = fast node-blend. Larger = finer but slower.')
  parser.add_argument('--terrain_avg_seeds', type=int, default=1,
                      help='Average terrain features over this many seeds per grid cell (denoise). Multiplies cost.')
  parser.add_argument('--postnet', type=str, default=None,
                      help='Faithful post-net checkpoint. Adds a runtime postnet_mix attribute '
                           '(0 = raw synth, 1 = fully transformed). With --config, auto-resolved from '
                           'training/postnet/<name>/ when present; pass a path to override.')
  parser.add_argument('--rebake_noise', default='none', choices=['none', 'int16lin', 'flat16lin'],
                      help='Re-bake a model trained on the plain int8 bands (RMS-matched, same layout): int16lin = 16-bit '
                           'bands + linear amplitude ramps (no quantisation hiss, no zipper); flat16lin also flattens '
                           'each band\'s random envelope (less phasy). See ddsp/synths/rebake.py.')
  parser.add_argument('--no_postnet', dest='no_postnet', action='store_true', default=False,
                      help='Do not attach a post-net even if one exists under --config.')
  parser.add_argument('--synth_set', default='', help="synth attributes to override, e.g. '_phase_mode=3' (StftSynth hybrid phase)")
  parser.add_argument('--flow_prior', type=str, default=None,
                      help="flow prior checkpoint (experiments/prior_flow/train_flow.py): the 'prior' method streams it")
  parser.add_argument('--flow_steps', type=int, default=24, help='flow prior: Euler steps per chunk')
  parser.add_argument('--no_prior', dest='no_prior', action='store_true', default=False,
                      help='Export the synth with a FakePrior (no prior trained yet, e.g. to test a new synth)')
  parser.add_argument('--no_control_stats', dest='control_stats', action='store_false', default=True,
                      help='Skip the dataset feature statistics: no "controls" in <output>.json, and encode() '
                           'outputs zero features. They let encode() and hosts put new audio into the trained '
                           'control space (see cli/control_stats.py). Needs --config.')
  config = parser.parse_args()

  # Derive any unset options from the experiment config (explicit args win).
  if config.config is not None:
    cfg_path = config.config
    if not os.path.isfile(cfg_path):
      _name = config.config if config.config.endswith('.yaml') else config.config + '.yaml'
      cfg_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'configs', _name)
    with open(cfg_path) as f:
      _cfg = yaml.safe_load(f)
    _exp = _cfg.get('experiment', {}) or {}
    name = _exp.get('name'); tdir = _exp.get('training_dir', 'training')
    _disc = (_cfg.get('prior', {}) or {}).get('discrete', {}) or {}
    if config.prior_kind is None:
      config.prior_kind = 'discrete' if bool(_disc.get('enabled', False)) else 'mulaw'
    if config.model_directory is None:
      config.model_directory = os.path.join(tdir, 'synth', name)
    if config.prior_directory is None:
      sub = 'prior_discrete' if config.prior_kind == 'discrete' else 'prior'
      config.prior_directory = os.path.join(tdir, sub, name)
    if config.compressor_checkpoint is None and config.prior_kind == 'discrete':
      config.compressor_checkpoint = _disc.get('compressor_ckpt', None) or os.path.join(tdir, 'compressor', name, 'best.ckpt')
    if config.target_fs is None:
      config.target_fs = float((_cfg.get('audio', {}) or {}).get('fs', 44100))
    if config.output_path is None:
      config.output_path = os.path.join('models', f'{name}.plaud')
    # Auto-resolve a trained post-net from training/postnet/<name>/ (best -> last) unless overridden.
    if config.postnet is None and not config.no_postnet:
      _pn_dir = os.path.join(tdir, 'postnet', name)
      _pn_ckpt = (find_checkpoint(_pn_dir, typ='best', return_none=True)
                  or find_checkpoint(_pn_dir, typ='last', return_none=True))
      if _pn_ckpt is not None:
        config.postnet = _pn_ckpt
        print(f"[config={config.config}] post-net: {config.postnet}")
    print(f"[config={config.config}] kind={config.prior_kind} model_dir={config.model_directory} "
          f"prior_dir={config.prior_directory} compressor={config.compressor_checkpoint} "
          f"target_fs={config.target_fs} out={config.output_path}")

  if config.no_prior:
    config.prior_directory = None

  # Fallbacks / validation when running without --config.
  if config.prior_kind is None:
    config.prior_kind = 'mulaw'
  if config.target_fs is None:
    config.target_fs = 16000.0
  if config.model_directory is None:
    parser.error('--model_directory is required when --config is not given')
  if config.output_path is None:
    parser.error('--output_path is required when --config is not given')

  cc.use_cached_conv(config.streaming)

  checkpoint_path = find_checkpoint(config.model_directory, typ=config.type)
  print(f"exporting model from checkpoint: {checkpoint_path}")

  format = config.output_path.split('.')[-1]
  if format == 'ts':
    parser.error('the loose nn~ export (.ts + .json + _terrain.png) is retired: export a .plaud and, for nn~ / Max, '
                 'unpack it with tools/plaud_to_legacy.py')
  if format not in ['plaud', 'onnx']:
    raise ValueError(f'Invalid format: {format}, supported formats are: plaud, onnx')

  prior = None
  prior_discrete = None
  compressor = None
  if config.prior_directory is not None:
    prior_checkpoint_path = None
    if config.prior_kind == 'discrete':
      # Default to last.ckpt: with prior.training.max_steps set, training stops at the chosen step so
      # last.ckpt IS the deployable model (best_acc/best_loss monitor a tiny noisy val set). Override
      # with --prior_checkpoint to ship a specific step.
      if getattr(config, 'prior_checkpoint', None):
        prior_checkpoint_path = config.prior_checkpoint
      else:
        prior_checkpoint_path = (find_checkpoint(config.prior_directory, typ='last', return_none=True)
                                 or find_checkpoint(config.prior_directory, typ=config.type))
      print("exporting discrete prior model from checkpoint: ", prior_checkpoint_path)

      if config.compressor_checkpoint is None:
        raise RuntimeError("--compressor_checkpoint is required when --prior_kind=discrete")

      prior_discrete = PriorDiscrete.load_from_checkpoint(prior_checkpoint_path, strict=False, **weights_only_false_kwargs(PriorDiscrete.load_from_checkpoint)).to('cpu')
      prior_discrete.eval()
      prior_discrete._trainer = L.Trainer()

      compressor_full = LatentCompressor.load_from_checkpoint(config.compressor_checkpoint, strict=False, **weights_only_false_kwargs(LatentCompressor.load_from_checkpoint)).to('cpu')
      compressor_full.eval()
      compressor_full._trainer = L.Trainer()

      if getattr(compressor_full, 'use_skip_connections', True):
        raise RuntimeError("LatentCompressor must have use_skip_connections=False for codes-only decoding")
      if getattr(compressor_full, 'vq', None) is None:
        raise RuntimeError("LatentCompressor must have vq_enabled=True for discrete-prior export")

      compressor = LatentCompressorDecodeOnly(
        vq=compressor_full.vq,
        decoder=compressor_full.decoder,
        compression_ratio=int(getattr(compressor_full, 'compression_ratio', 32)),
      ).to('cpu')
      compressor.eval()
    else:
      prior_checkpoint_path = find_checkpoint(config.prior_directory, typ=config.type)
      print("exporting prior model from checkpoint: ", prior_checkpoint_path)
      prior = Prior.load_from_checkpoint(prior_checkpoint_path, strict=False, **weights_only_false_kwargs(Prior.load_from_checkpoint)).to('cpu')
      prior.eval()
      if prior._normalization_dict is not None:
        for k, v in prior._normalization_dict.items():
          if torch.is_tensor(v):
            prior._normalization_dict[k] = v.to('cpu')

      prior._trainer = L.Trainer()

  # Reconstruct minimal ControlSpace from checkpoint hyperparameters
  ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
  hparams = ckpt.get('hyper_parameters', {})
  feature_dim = int(hparams.get('feature_dim', 0))
  latent_size = int(hparams.get('latent_size', 0))
  fields = []
  if feature_dim > 0:
    fields.append(ControlField(name='features', dim=feature_dim, source='feature', extractor=None))
  if latent_size > 0:
    fields.append(ControlField(name='latents', dim=latent_size, source='latent', extractor=None))
  if len(fields) == 0:
    raise RuntimeError("Checkpoint missing feature_dim/latent_size hparams; cannot reconstruct ControlSpace for export.")
  control_space = ControlSpace(tuple(fields))

  ddsp = DDSP.load_from_checkpoint(checkpoint_path, strict=False, streaming=True, device='cpu', control_space=control_space, **weights_only_false_kwargs(DDSP.load_from_checkpoint)).to('cpu')
  for kv in filter(None, (config.synth_set or '').split(',')):
    k, v = kv.split('=')
    for syn in ddsp.synths:
      if hasattr(syn, k):
        setattr(syn, k, type(getattr(syn, k))(float(v)))
        print(f"synth {syn.jit_name}: {k} = {getattr(syn, k)}")
  ddsp.streaming(True)
  if config.rebake_noise != 'none':
    from ddsp.synths.rebake import rebake_noise
    print(f"rebake_noise={config.rebake_noise}: {rebake_noise(ddsp, flatten=config.rebake_noise == 'flat16lin')} synth(s)")

  if config.prior_kind == 'discrete' and prior_discrete is not None:
    # Style models: precompute per-track style centroids -> the XY-pad style map.
    style_table = None
    if int(getattr(prior_discrete, '_style_dim', 0)) > 0:
      style_table = _compute_style_table(prior_discrete, _cfg)
      if style_table is not None:
        print(f"Style XY map: {style_table.shape[0]} centroids x {style_table.shape[1]}-D")
    prior = PriorDiscreteWrapper(prior_discrete, compressor, resample_ratio=(config.target_fs / float(ddsp.fs)),
                                 n_feature_channels=feature_dim,
                                 terr_map_temp=float(_disc.get('terr_map_temp', 0.5)),
                                 decode_lookahead=int(_disc.get('decode_lookahead', 2)),
                                 style_table=style_table,
                                 lfo_inputs=int(_disc.get('lfo_inputs', 4)))

  if config.flow_prior:
    prior = build_wrapper(config.flow_prior, steps=config.flow_steps)
    print(f"flow prior: {config.flow_prior} ({config.flow_steps} steps, hop {prior.hop}, context {prior.context})")

  if format == 'onnx':
    ddsp.eval()
    scripted = ONNXDDSP(ddsp).to('cpu')
    torch.onnx.dynamo_export(
      scripted,
      torch.zeros(1, ddsp.n_channels, 2**14),
    ).save(config.output_path)
  elif format == 'plaud':
    # ugly workaround for the torchscript
    ddsp._trainer = L.Trainer()
    ddsp._recons_loss = None
    ddsp._mr_stft_loss = None
    ddsp._mr_mel_loss = None
    ddsp._mr_chroma_loss = None
    ddsp._m2l_loss = None
    ddsp._discriminator = None
    ddsp._sliced_wasserstein_loss = None

    ddsp.eval()

    stage2 = None
    if getattr(config, 'postnet', None):
      from cli.streaming_postnet import StreamingSpecTransform
      _pck = torch.load(config.postnet, map_location='cpu', weights_only=False)
      # Two producers: cli.train_postnet (Lightning .ckpt: state_dict + hyper_parameters) and the
      # research lab (dict: {'cfg', 'state'}). Both wrap the module as `mod.*`.
      if 'state_dict' in _pck:
        _raw = _pck['state_dict']
        _c = dict(_pck.get('hyper_parameters', {}) or {})
      else:
        _raw = _pck['state']
        _c = dict(_pck.get('cfg', {}) or {})
      _sd = {k[4:]: v for k, v in _raw.items() if k.startswith('mod.')}  # unwrap PostNet/StreamFX
      stage2 = StreamingSpecTransform(_sd, cond_dim=int(_c.get('cond_dim', 4)),
                                      ch=int(_c.get('ch', 96)), layers=int(_c.get('layers', 8)),
                                      ch2=int(_c.get('ch2', 64)), layers2=int(_c.get('layers2', 6)),
                                      max_gain_db=float(_c.get('max_gain_db', 18.0)),
                                      phase_cap=float(_c.get('phase_cap', 1.57)),
                                      la_f=int(_c.get('la_f', 3)))
      stage2.eval()
      print(f"faithful post-net loaded: {config.postnet}")

    # the dataset's feature levels, for encode() (and the JSON below)
    control_stats = None
    if config.register_encode and getattr(config, 'control_stats', True) and config.config is not None:
      try:
        from omegaconf import OmegaConf
        from cli.control_stats import compute_control_stats
        control_stats = compute_control_stats(OmegaConf.load(cfg_path))
      except Exception as e:
        print(f"control stats unavailable ({e}): encode() will output zero features")

    scripted = ScriptedDDSP(ddsp, prior, config.target_fs, stage2_postnet=stage2,
                            register_encode=config.register_encode, control_stats=control_stats).to('cpu')
    # Registering/scripting the nn~ methods can advance the discrete-prior wrapper's
    # token buffer with junk; clear it so the saved model starts from a clean START.
    if isinstance(prior, PriorDiscreteWrapper):
      prior.reset_state()
      print("discrete prior wrapper state after reset:",
            int(prior._current_len.item()), int(prior._emit_idx.item()))
    scripted.eval()
    core = torch.jit.script(scripted)                         # what nn~'s export_to_ts saved as the .ts
    print("scripted; packing", config.output_path)

    # Everything the file carries is made first, in a scratch directory: the pad terrain (JSON + PNG preview; discrete
    # + --config, or flow), then packed with the model and verified (ddsp/plaud_format.py).
    import tempfile, json as _json
    from ddsp import plaud_format as pf
    scratch = tempfile.mkdtemp(prefix='plaud_export_')
    base = os.path.join(scratch, 'terrain')
    if getattr(config, 'emit_terrain', True) and config.prior_kind == 'discrete' and config.config is not None \
       and not config.no_prior and not config.flow_prior:
      try:
        from cli.terrain import render_terrain
        t_device = 'cuda' if torch.cuda.is_available() else 'cpu'
        w_t, comp_t, pdisc_t, ddsp_t, fdim_t, lsize_t = load_discrete_wrapper(config, _cfg, device=t_device)
        render_terrain(pdisc_t, comp_t, ddsp_t, w_t, fdim_t, lsize_t,
                       sample_grid=int(getattr(config, 'terrain_grid', 24)),
                       avg_seeds=int(getattr(config, 'terrain_avg_seeds', 1)),
                       json_path=base + '.json', png_path=base + '_terrain.png', device=t_device)
      except Exception as e:
        print(f"terrain render skipped: {e}")
    if getattr(config, 'emit_terrain', True) and config.flow_prior:
      try:
        from cli.terrain import render_flow_terrain
        render_flow_terrain(config.flow_prior, steps=config.flow_steps, json_path=base + '.json',
                            png_path=base + '_terrain.png', device='cuda' if torch.cuda.is_available() else 'cpu')
      except Exception as e:
        print(f"flow terrain render skipped: {e}")
    terrain = _json.load(open(base + '.json')) if os.path.exists(base + '.json') else None
    png = open(base + '_terrain.png', 'rb').read() if terrain is not None and os.path.exists(base + '_terrain.png') else None
    sidecar = dict(terrain or {})
    if control_stats is not None:
      sidecar['controls'] = control_stats

    ranges, source = None, None
    if config.flow_prior:
      ranges = pf.flow_training_ranges(config.flow_prior)
      source = 'flow prior training controls (its control cache)' if ranges is not None else None
    if ranges is None and prior is not None:
      ref_ts = os.path.join(scratch, 'ranges.ts'); core.save(ref_ts)
      ranges = pf.prior_output_ranges(torch.jit.load(ref_ts, map_location='cpu'))
      source = "the prior's own output: 2 min over a 4 x 4 pad grid, other inputs at their defaults"

    def _ck(path):
      return {'path': os.path.abspath(path), 'sha256': pf._sha256(path)} if path and os.path.isfile(path) else None
    prov = {'exporter': 'cli/export.py (ddsp/plaud_format.py)',
            'config': {'path': os.path.abspath(cfg_path), 'sha256': pf._sha256(cfg_path),
                       'experiment': name} if config.config is not None else None,
            'corpus': (_cfg.get('data', {}) or {}).get('dataset_path') if config.config is not None else None,
            'synth_checkpoint': _ck(checkpoint_path),
            'prior_checkpoint': _ck(prior_checkpoint_path) if config.prior_directory is not None else None,
            'compressor_checkpoint': _ck(config.compressor_checkpoint) if prior_discrete is not None else None,
            'flow_checkpoint': _ck(config.flow_prior),
            'postnet_checkpoint': _ck(getattr(config, 'postnet', None)),
            'export_args': {k: v for k, v in vars(config).items() if isinstance(v, (int, float, str, bool, type(None)))}}
    for k in ('synth_checkpoint', 'flow_checkpoint'):
      if prov[k] is not None:
        try:
          _c = torch.load(prov[k]['path'], map_location='cpu', weights_only=False)
          for kk in ('epoch', 'global_step', 'step'):
            if isinstance(_c.get(kk), int): prov[k][kk] = _c[kk]
        except Exception:
          pass
    model_id = config.model_id or os.path.splitext(os.path.basename(config.output_path))[0]
    meta = pf.describe(core, model_id=model_id, name=config.model_name or model_id.replace('_', ' '),
                       description=config.description, sidecar=sidecar, terrain=terrain, has_preview=png is not None,
                       ranges=ranges, ranges_source=source, provenance=prov)
    res = pf.write_plaud(core, config.output_path, meta, terrain=terrain, preview_png=png)
    import shutil
    shutil.rmtree(scratch, ignore_errors=True)
    print(f"Model exported to: {config.output_path} ({res['bytes'] / 1e6:.1f} MB; checked against the scripted model: "
          + ', '.join(f'{k} {v:g}' for k, v in res.items() if k.endswith('max_diff')) + ')')
