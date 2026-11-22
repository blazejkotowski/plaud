import torch
import torch.nn as nn
import torch.nn.functional as F
import cached_conv as cc
import math
from torchaudio.transforms import MFCC, MelSpectrogram
import torch.jit as jit

from typing import Tuple, List

def _make_mlp(in_size: int, hidden_layers: int, hidden_size: int) -> cc.CachedSequential:
  """
  Constructs a multi-layer perceptron.
  Args:
  - in_size: int, the input layer size
  - hidden_layers: int, the number of hidden layers
  - hidden_size: int, the size of each hidden layer
  Returns:
  - mlp: cc.CachedSequential, the multi-layer perceptron
  """
  sizes = [in_size]
  sizes.extend(hidden_layers * [hidden_size])

  return _make_sequential(sizes)


def _make_sequential(sizes: List[int]):
  """
  Constructs a sequential model.
  Args:
  - sizes: List[int], the sizes of the layers
  Returns:
  - mlp: cc.CachedSequential, the sequential model
  """
  layers = []
  for i in range(len(sizes)-1):
    layers.append(nn.Linear(sizes[i], sizes[i+1]))
    layers.append(nn.LayerNorm(sizes[i+1]))
    layers.append(nn.LeakyReLU())

  return nn.Sequential(*layers)

def _scaled_sigmoid(x: torch.Tensor):
  """
  Custom activation function for the output layer. It is a scaled sigmoid function,
  guaranteeing that the output is always positive.
  Args:
    - x: torch.Tensor, the input tensor
  Returns:
    - y: torch.Tensor, the output tensor
  """
  return 2*torch.pow(torch.sigmoid(x), math.log(10)) + 1e-18

def _is_batch_size_one(x: torch.Tensor):
  """
  Check if the batch size of a tensor is one.
  Args:
    - x: torch.Tensor, the input tensor
  Returns:
    - bool, True if the batch size is one, False otherwise
  """
  return x.shape[0] == 1


class VariationalEncoder(nn.Module):
  def __init__(self,
               sample_rate: int = 44100,
               layer_sizes: List[int] = [128, 64, 32],
               latent_size: int = 16,
               resampling_factor: int = 32,
               n_melbands: int = 128,
               streaming: bool = False,
               input_kind: str = 'mel',
               input_n_fft: int = 2048):
    """
    Arguments:
      - sample_rate: int, the sample rate of the input audio
      - layer_sizes: List[int], the sizes of the layers in the bottleneck
      - latent_size: int, the size of the output latent space
      - resampling_factor: int, the factor by which to downsample the mfccs
      - n_mfcc : int, the number of mfccs to extract
      - streaming: bool, streaming mode (realtime)
      - input_kind: str, 'mel' (linear-power mel, n_fft 400: the default), 'logmel' (log mel, input_n_fft, hop =
        resampling_factor) or 'logstft' (log magnitude of every input_n_fft bin, hop = resampling_factor)
      - input_n_fft: int, FFT size of the 'logmel' / 'logstft' inputs
    """
    super().__init__()

    self.streaming = streaming

    self.resampling_factor = resampling_factor
    # self.mfcc = MFCC(sample_rate = sample_rate, n_mfcc = n_mfcc)
    self._input_kind = input_kind
    self._log_input = input_kind != 'mel'
    self._n_fft = int(input_n_fft)
    self._hop = int(resampling_factor)
    self.register_buffer('_window', torch.hann_window(self._n_fft), persistent=False)
    if input_kind == 'logmel':
      self.melspec = MelSpectrogram(sample_rate, n_fft=self._n_fft, hop_length=self._hop, n_mels=n_melbands)
    else:
      self.melspec = MelSpectrogram(sample_rate, n_mels=n_melbands)
    n_in = self._n_fft // 2 + 1 if input_kind == 'logstft' else n_melbands

    self.normalization = nn.LayerNorm(n_in)

    self.gru = nn.GRU(n_in, layer_sizes[0], batch_first = True)
    self.register_buffer('_hidden_state', torch.zeros(1, 1, layer_sizes[0]), persistent=False)

    self.bottleneck = _make_sequential(layer_sizes)

    self.mu_logvar_out = nn.Linear(layer_sizes[-1], 2*latent_size)


  def spectrum(self, audio: torch.Tensor) -> torch.Tensor:
    """The encoder's input frames [batch_size, n_in, n_frames] for audio [batch_size, n_samples]."""
    if self._input_kind == 'logstft':
      spec = torch.stft(audio, self._n_fft, self._hop, window=self._window, center=True, return_complex=True).abs()
    else:
      spec = self.melspec(audio)
    if self._log_input:
      spec = torch.log(spec + 1.0e-5)
    return spec

  def forward(self, audio: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Forward pass of the encoder.
    Arguments:
      - audio: torch.Tensor, the input audio tensor [batch_size, n_samples]
    Returns:
      - mu, logvar: Tuple[torch.Tensor, torch.Tensor], the latent space tensor
    """
    # Downmix multichannel input to mono. We sum (not average) so that zero-padded
    # channels contribute nothing and a single channel passes through unchanged.
    if audio.dim() == 3:
      audio = audio.sum(dim=1)

    # Calculate Mel spectrogram (or the log magnitude of every bin)
    melspec = self.spectrum(audio)

    # Expand the Mel spectrogram to match the audio length, then downsample the input representation. With wide
    # inputs (logstft: 1025 bins) the audio-rate tensor of a whole batch overflows int32 and memory: do the same two
    # interpolations one batch item at a time (identical result).
    if melspec.shape[0] > 1 and melspec.shape[0] * melspec.shape[1] * audio.shape[-1] > 2 ** 30:
      x = torch.cat([F.interpolate(F.interpolate(melspec[i:i + 1], size = audio.shape[-1], mode = 'nearest'),
                                   scale_factor = 1/self.resampling_factor, mode = 'linear') for i in range(melspec.shape[0])], 0)
    else:
      melspec = F.interpolate(melspec, size = audio.shape[-1], mode = 'nearest')
      x = F.interpolate(melspec, scale_factor = 1/self.resampling_factor, mode = 'linear')

    # Reshape to [batch_size, signal_length, n_melbands]
    x = x.permute(0, 2, 1)

    # Normalize the input
    x = self.normalization(x)

    # Pass through the GRU layer
    if self.streaming and _is_batch_size_one(x):
      x, hx = self.gru(x, self._hidden_state)
      self._hidden_state.copy_(hx)
    else:
      x, _ = self.gru(x)

    # Pass through bottleneck
    x = self.bottleneck(x)

    # Pass through the dense layer
    z = self.mu_logvar_out(x)

    mu, logvar = z.chunk(2, dim = -1)

    return mu, logvar


  def reparametrize(self, mean: torch.Tensor, scale: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Reparametrize the latent variable z.
    Args:
      - z: torch.Tensor[batch_size, n_latents, latent_size], the latent variable
    Returns:
      - z: torch.Tensor[batch_size, n_latents, latent_size], the reparametrized latent variable
      - kl: torch.Tensor[1], the KL divergence
    """
    std = F.softplus(scale) + 1e-4
    var = std * std
    logvar = torch.log(var)

    z = torch.randn_like(mean) * std + mean

    # Calculate KL divergence
    kl_weight = 1.0 / (z.shape[1] * z.shape[2])  # KL weight for averaging
    kl = (mean * mean + var - logvar - 1).sum(1).mean()

    return z, kl*kl_weight

  # def reparametrize(self, mu, logvar):
  #   sigma = torch.sqrt(torch.exp(logvar))
  #   eps = torch.distributions.normal.Normal(0, 1).sample(sample_shape=sigma.size()).to(mu.device) # perche' lo devo mandare a device?
  #   z = mu + sigma * eps
  #   return z, torch.tensor([1])



class Decoder(nn.Module):
  def __init__(self,
               n_params: int = 500,
               latent_size: int = 16,
               n_features: int = 4,
               n_channels: int = 1,
               layer_sizes: List[int] = [32, 64, 128],
               output_mlp_layers: int = 3,
               gru_layers: int = 1,
               temporal_stride: int = 1,
               streaming: bool = False,
               gate_feature: int = -1,
               gate_start: int = 0,
               gate_count: int = 0,
               template_feature: int = -1,
               template_k: int = 0,
               template_tables: int = 4,
               template_below: int = 120):
    """
    Arguments:
      - n_params: int, the number of synthesis parameters (per channel)
      - latent_size: int, the size of the latent space
      - n_channels: int, the number of output audio channels (one parameter head per channel)
      - layer_sizes: List[int], the sizes of the layers in the bottleneck
      - output_mlp_layers: int, the number of layers in the output MLP
      - gru_layers: int, the number of GRU layers in the decoder
      - temporal_stride: int, subsample time axist by this factor before the GRU, upsample after
      - streaming: bool, streaming mode (realtime)
      - gate_feature, gate_start, gate_count: multiply the parameters [gate_start, gate_start + gate_count) (a
        transient synth's) by feature column gate_feature (an onset envelope) at the full control rate, after the
        temporal stride's upsampling: the decoder shapes the hits, the feature times them. -1 = no gate.
    """
    super().__init__()

    self.n_params = n_params
    self.gate_feature = gate_feature
    mask = torch.zeros(n_params)
    if gate_feature >= 0:
      mask[gate_start:gate_start + gate_count] = 1.0
    self.register_buffer('_gate_mask', mask, persistent=False)
    self.n_channels = n_channels
    self.streaming = streaming
    self.temporal_stride = temporal_stride

    # MLP mapping from the latent space
    self.input_latent_bottleneck = _make_sequential([latent_size] + layer_sizes)

    # MLP mapping from the input features
    self.input_features_bottleneck = _make_sequential([n_features] + layer_sizes)

    # transformed latents + transformed features + original features
    self.hidden_size = layer_sizes[-1] * 2 + n_features

    # Intermediate GRU layer
    self.gru = nn.GRU(self.hidden_size, self.hidden_size, num_layers=gru_layers, batch_first=True)
    self.register_buffer('_hidden_state', torch.zeros(gru_layers, 1, self.hidden_size), persistent=False)

    # Intermediary 3-layer MLP
    self.inter_mlp = _make_mlp(self.hidden_size, output_mlp_layers, self.hidden_size)

    # Output layer predicting per-channel synth parameters (n_channels sets of n_params)
    self.output_params = nn.Linear(self.hidden_size, n_channels * n_params)

    # Shifted template (sinres 2026-11-20): the first template_k params (a SineBankSynth's oscillators on a uniform
    # log grid) get, before the output sigmoid, envelope + template(k - s_t): s_t is feature column template_feature,
    # f0 in oscillator units (RefinedPitchExtractor, scale 1); the template is template_tables learned 1-D tables over
    # the relative index (template_below oscillators under f0 up to the top of the bank), shifted by linear
    # interpolation (a fractional shift = the two-oscillator balance) and mixed by a softmax of the decoder state.
    # The column enters the MLPs scaled by 1 / template_k. -1 = off (the plain decoder).
    self.template_feature = template_feature
    self.template_k = template_k
    self.template_below = template_below
    if template_feature >= 0:
      self.template = nn.Parameter(torch.zeros(template_tables, template_below + template_k + 1))
      self.template_mix = nn.Linear(self.hidden_size, template_tables)
    else:  # off: nothing in the state dict, so existing checkpoints load unchanged (placeholders keep TorchScript happy)
      self.register_buffer('template', torch.zeros(1, 2), persistent=False)
      self.template_mix = nn.Identity()
    fs_ = torch.ones(max(n_features, 1))
    if template_feature >= 0:
      fs_[template_feature] = 1.0 / float(max(template_k, 1))
    self.register_buffer('_feat_scale', fs_, persistent=False)


  def forward(self, features: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """
    Forward pass of the decoder.
    Arguments:
      - features: torch.Tensor, the input features tensor [batch_size, n_features, n_signal]
      - z: torch.Tensor, the latent space tensor [batch_size, latent_size, n_signal]
    Returns:
      - synth_params: torch.Tensor[batch_size, n_channels, n_params, n_signal], the predicted
        per-channel synthesiser parameters
    """
    # Store for upsampling
    T = z.shape[1]
    gate = features[:, :, max(self.gate_feature, 0):max(self.gate_feature, 0) + 1]   # full rate, before subsampling

    # Temporal subsampling: process at lower resolution through GRU
    if self.temporal_stride > 1:
      z = z[:, ::self.temporal_stride, :]
      features = features[:, ::self.temporal_stride, :]

    s_t = features[:, :, max(self.template_feature, 0)]                      # f0 in oscillator units (template)
    if self.template_feature >= 0:
      features = features * self._feat_scale

    # Pass latents through the input MLP
    z_transformed = self.input_latent_bottleneck(z)

    # Pass features through the input MLP
    features_transformed = self.input_features_bottleneck(features)

    # Concatenate the transformed latents, transformed features and features
    x = torch.cat((z_transformed, features_transformed, features), dim=-1)

    # Pass through the GRU layer
    if self.streaming and _is_batch_size_one(z):
      x, hx = self.gru(x, self._hidden_state)
      self._hidden_state.copy_(hx)
    else:
      x, _ = self.gru(x)

    # Pass through the intermediary MLP
    x = self.inter_mlp(x)

    # Pass through the output layer -> [batch_size, n_signal, n_channels * n_params]
    logits = self.output_params(x)
    if self.template_feature >= 0:
      # oscillator k reads table index j = k - s_t + template_below. Per frame that is a contiguous slice of the table,
      # so the table (zero-padded by K on the left: indices under 0 contribute nothing) is unfolded into its slices and
      # each frame picks two neighbouring slices by its integer shift (linear interpolation between them). Gathering
      # whole rows keeps the backward a row-wise index_add (a per-element gather backward is an atomic scatter into a
      # ~1000-entry table: 1.3 s per step at batch 24 on the GPU). Same values as a per-element lookup except at the one
      # oscillator straddling index 0, which now fades into the zero padding instead of being cut (continuous in f0).
      K = self.template_k
      M, L = self.template.shape[0], self.template.shape[1]
      padded = torch.cat([torch.zeros(M, K, device=x.device, dtype=x.dtype), self.template.to(x.dtype)], 1)   # [M, K + L]
      unf = padded.unfold(1, K, 1)                                             # [M, L + 1, K]: slice i = padded[i:i + K]
      start = float(self.template_below + K) - s_t                             # padded index of oscillator 0
      start = torch.clamp(start, 0.0, float(L) - 1.0e-4)
      i0 = torch.floor(start)
      fr = (start - i0).unsqueeze(-1)
      i0l = i0.long()
      w = torch.softmax(self.template_mix(x), dim=-1)                         # [B, T, M]
      add = torch.zeros(x.shape[0], x.shape[1], K, device=x.device, dtype=x.dtype)
      for m in range(M):
        a0 = unf[m][i0l]                                                       # [B, T, K]
        a1 = unf[m][i0l + 1]
        add = add + (a0 + (a1 - a0) * fr) * w[:, :, m:m + 1]
      # f0 <= 0 means unpitched (a drone or percussion corpus, or the tracker's 'no pitch'): the template is off, so one
      # checkpoint serves pitched and unpitched material (advisor reply 6, 8.2.1). Real pitches are >= 120 units (60 Hz).
      add = add * (s_t > 0.0).to(x.dtype).unsqueeze(-1)
      parts = []
      for c in range(self.n_channels):
        o = c * self.n_params
        parts.append(logits[:, :, o:o + K] + add)
        parts.append(logits[:, :, o + K:o + self.n_params])
      logits = torch.cat(parts, -1)
    output = _scaled_sigmoid(logits)

    # Upsample back to original temporal resolution. LINEAR interpolation (not zero-order-hold):
    # ZOH holds each GRU output for `temporal_stride` frames, producing a hard param staircase at
    # fs/(rf*stride) (~94 Hz) that the synth renders as clicks on percussive material. Linear interp
    # turns the staircase into smooth ramps -> no per-stride discontinuity.
    if self.temporal_stride > 1:
       out_t = output.permute(0, 2, 1)  # [B, C, n_sub]
       out_t = F.interpolate(out_t, size=T, mode='linear', align_corners=False)
       output = out_t.permute(0, 2, 1)  # [B, T, C]

    # Expose the channel axis -> [batch_size, n_channels, n_params, n_signal]
    batch_size, n_signal = output.shape[0], output.shape[1]
    output = output.view(batch_size, n_signal, self.n_channels, self.n_params)
    if self.gate_feature >= 0:
      output = output * (1.0 + self._gate_mask * (gate.unsqueeze(-1) - 1.0))
    return output.permute(0, 2, 3, 1)


  def positional_encoding(self, d_model, length):
    """
    :param d_model: dimension of the model
    :param length: length of positions
    :return: length*d_model position matrix
    """
    if d_model % 2 != 0:
        raise ValueError("Cannot use sin/cos positional encoding with "
                         "odd dim (got dim={:d})".format(d_model))
    pe = torch.zeros(length, d_model, requires_grad=False)
    position = torch.arange(0, length).unsqueeze(1)
    div_term = torch.exp((torch.arange(0, d_model, 2, dtype=torch.float) *
                         -(math.log(10000.0) / d_model)))
    pe[:, 0::2] = torch.sin(position.float() * div_term)
    pe[:, 1::2] = torch.cos(position.float() * div_term)

    return pe
