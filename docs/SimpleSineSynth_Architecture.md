# SimpleSineSynth: Architecture & Training Pipeline

## Overview

SimpleSineSynth is a differentiable additive sinusoidal synthesizer that represents audio as a sum of time-varying sinusoidal components. Unlike its predecessor (ComplexSineSynth, which uses 4 parameters per sine: omega, phi, amp_start, amp_end), SimpleSineSynth uses only **2 parameters per sine** — frequency (omega) and amplitude — and achieves phase continuity through cumulative-sum phase synthesis.

The key innovation is a **distillation-based training pipeline**: rather than optimizing sinusoidal parameters through audio-domain losses (which fail due to the `sin(cumsum(omega))` gradient pathology), the system uses STFT analysis to extract ground-truth parameters, then trains a neural encoder-decoder to predict those parameters directly.

### Why Not Audio-Domain Losses?

With cumsum synthesis, the audio signal is:
$$x(n) = \sum_{k=1}^{K} a_k(n) \cdot \sin\!\left(\sum_{m=0}^{n} \omega_k(m)\right)$$

The gradient of any audio-domain loss (MSE, MRSTFT) with respect to omega flows through:
$$\frac{\partial \mathcal{L}}{\partial \omega_k(m)} = \frac{\partial \mathcal{L}}{\partial x} \cdot a_k \cdot \cos(\phi_k(n)) \cdot 1$$

where the cosine term oscillates rapidly and the cumsum means each omega sample affects **all future** audio samples. In practice, these gradients destructively interfere when backpropagated through shared encoder/decoder weights, making audio-domain optimization ineffective for frequency parameters. This is the fundamental motivation for the distillation approach.

---

## Architecture Components

### 1. SimpleSineSynth (Synthesizer)

**File:** `ddsp/synths/simple_sine_synth.py`

**Parameters per sine:** 2 (omega, amplitude)
**Raw parameter layout:** `[omega_0, ..., omega_{K-1}, amp_0, ..., amp_{K-1}]` — shape `[B, 2K, T_ctl]`

**Forward pass:**

1. **Parameter activation:**
   - Frequency: `omega = raw[:, :K, :].abs()` — ensures non-negative rad/sample
   - Amplitude: `amp = softplus(raw[:, K:, :]) / K` — soft non-negativity, normalized by sine count

2. **Upsampling** from control rate to audio rate:
   ```
   omega_up = interpolate(omega, size=n_signal, mode='linear')  # [B, K, n_signal]
   amp_up = interpolate(amp, size=n_signal, mode='linear')      # [B, K, n_signal]
   ```
   where `n_signal = resampling_factor × T_ctl`

3. **Cumsum phase synthesis:**
   $$\phi_k(n) = \sum_{m=0}^{n} \omega_k(m)$$
   $$x(n) = \sum_{k=1}^{K} a_k(n) \cdot \sin(\phi_k(n))$$

   In code:
   ```python
   phase = torch.cumsum(omega_up, dim=-1)
   signal = (amp_up * torch.sin(phase)).sum(dim=1)
   ```

**Output:** `[B, 1, n_signal]`

**Key property:** Phase continuity is guaranteed by construction — no phase parameter is needed and there are no phase discontinuities between control-rate frames.

---

### 2. Waveform Encoder

**File:** `ddsp/blocks.py`

A strided convolutional encoder that operates directly on raw audio waveforms (no mel spectrogram).

**Architecture:**
```
Audio [B, T]
  → Unsqueeze [B, 1, T]
  → Conv1d(1 → 16, stride=16, kernel=64) + GroupNorm + LeakyReLU
  → Conv1d(16 → 32, stride=8, kernel=32) + GroupNorm + LeakyReLU
  → Conv1d(32 → 64, stride=4, kernel=16) + GroupNorm + LeakyReLU
  → Permute [B, T_ctl, 64]
  → LayerNorm(64)
  → GRU(64 → layer_sizes[0])
  → Bottleneck MLP → [B, T_ctl, latent_size]
  → Split: μ, log σ² ← Linear(latent_size → 2 × latent_size)
```

The product of strides must equal the `resampling_factor`:
- 512-frame hop: strides = [16, 8, 4], product = 512
- 1024-frame hop: strides = [16, 8, 8], product = 1024

**Kernel sizes** are `stride × 4` (kernel_multiplier=4).

**Variational:** The encoder outputs `(μ, log σ²)` and uses the reparameterization trick:
$$z = \mu + \sigma \cdot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$

---

### 3. GRU Decoder with Per-Sine MLPs

**File:** `ddsp/blocks.py`

The decoder has two parallel pathways that are blended together:

#### Main Decoder Trunk
```
[z, features] → Bottleneck MLPs → Concat
  → GRU (gru_layers=1)
  → Intermediate MLP
  → Output Linear → [B, T_ctl, n_params]
```

#### Per-Sine MLPs (enabled when `orth_embed_dim > 0`)

Each of the K sines has its own small MLP that predicts frequency and amplitude independently. This is critical for frequency bin selection.

**Input construction:**
```python
sine_input = z  # [B, T_ctl, latent_size]
# If stft_n_fft > 0, concatenate STFT magnitude features
```

**Per-sine forward:**
```python
# Shared-weight per-sine hidden layer (K independent MLPs via einsum)
h = LeakyReLU(einsum('btl,slh→bsth', sine_input, W1) + b1)
# h: [B, K, T_ctl, 64]

# Frequency head → bin logits
freq_logits = einsum('bsth,shf→bstf', h, W_freq) + b_freq
# freq_logits: [B, K, T_ctl, n_freq_bins]

# Amplitude/other head
other_raw = einsum('bsth,shp→bstp', h, W_other) + b_other
# other_raw: [B, K, T_ctl, params_per_sine]
```

#### Frequency Bin Selection

Instead of regressing omega directly (which is hard to optimize), the decoder classifies omega into **discrete frequency bins** and then applies a sub-bin refinement.

**Bin grid:** `n_freq_bins = freq_n_fft // 2 + 1` bins covering `[0, π]` rad/sample.
With `freq_n_fft = 4096` and `fs = 44100`:
- Number of bins: 2049
- Bin width: $\frac{2\pi}{4096} \approx 0.00154$ rad/sample $\approx 10.8$ Hz

**Soft bin selection (differentiable):**
$$\text{attn} = \text{softmax}\!\left(\frac{\text{logits}}{\tau}\right), \quad \tau = \text{softplus}(\tau_{\text{raw}}) + 0.01$$
$$\omega_{\text{base}} = \sum_{b=0}^{B-1} \text{attn}_b \cdot \omega_b^{\text{center}}$$

where $\omega_b^{\text{center}} = b \cdot \frac{2\pi}{\text{freq\_n\_fft}}$.

**Sub-bin refinement:**
The base omega is **detached** (no audio-loss gradients through bin selection), then a learned residual offset provides sub-bin precision:
$$\omega = \omega_{\text{base}}.\text{detach()} + \tanh(\text{offset}) \cdot \frac{\Delta\omega}{2}$$

where $\Delta\omega = \frac{2\pi}{\text{freq\_n\_fft}}$ is the bin width.

**Blending with main decoder:**
A learnable scalar `α` (initialized to sigmoid(-5) ≈ 0.007) blends the main decoder output with the per-sine MLP output:
$$\text{output} = \sigma(\alpha) \cdot \text{decoder\_out} + \text{per\_sine\_out}$$

This means the per-sine MLPs dominate initially, with the main decoder providing a small correction.

---

### 4. STFT Parameter Initialization

**File:** `ddsp/ddsp.py`, method `init_param_table_from_fft()`

Before any training begins, a **ground-truth parameter table** is created for every chunk in the dataset by analyzing the audio with STFT:

**For each chunk (2 seconds of audio at 44100 Hz = 88200 samples):**

1. **Frame-by-frame STFT analysis:**
   - Window: Hann, size = `stft_n_fft` (4096 samples, ~93ms)
   - Hop: `resampling_factor` (512 or 1024 samples)
   - Compute magnitude spectrum, find local peaks

2. **Peak tracking across frames:**
   - Frame 0: Rank magnitude peaks, assign top-K to sine indices (sorted by frequency)
   - Frame t>0: For each sine, find the nearest-frequency peak in the current frame (greedy matching). This maintains sine identity across time.

3. **Parameter conversion:**
   - Omega: $\omega = f_{\text{Hz}} \cdot \frac{2\pi}{f_s}$ (rad/sample)
   - Amplitude raw: $a_{\text{raw}} = \log(\exp(a_{\text{target}} \cdot K) - 1 + \epsilon)$ (inverse softplus, accounting for the `/K` normalization in the synth)

4. **Sorting:** After extraction, sines are sorted by frequency (lowest first) for consistent ordering.

**Table shape:** `[n_chunks, 2K, T_ctl]` where `2K = 2 × n_sines` (omega + amplitude per sine).

This table achieves **~97.8% MSE improvement** over random initialization when used as the synthesis parameters directly.

---

## Training Pipeline

### Phase 1: STFT Initialization (Automatic, No Gradient)

On the first training step, `init_param_table_from_fft()` runs once:
- Analyzes every audio chunk in the dataset via STFT
- Writes ground-truth `(omega, amplitude)` pairs to the parameter table
- The table is frozen (`freeze_table: true`) — it is never updated by gradients

### Phase 2: Distillation Training (Main Training Loop)

The encoder-decoder learns to predict the parameter table entries from audio:

```
Audio → Encoder → z (latent) → Decoder → predicted_params
                                              ↕ compare
                               param_table → target_params
```

**What the synthesizer produces during training:**
Since `freeze_table: true`, the actual synthesis always uses the **table parameters** (not the decoder output). The decoder output is only compared against the table for the distillation loss. The synthesized audio is produced from frozen table values, so the MRSTFT reconstruction loss is logged for monitoring only (gradients are detached).

### Loss Function

The total training loss is:

$$\mathcal{L} = \underbrace{\mathcal{L}_{\text{distill}}}_{\text{parameter prediction}} + \beta \cdot \underbrace{D_{\text{KL}}(q(z|x) \,\|\, p(z))}_{\text{VAE regularization}}$$

where the distillation loss has three components:

$$\mathcal{L}_{\text{distill}} = \underbrace{\mathcal{L}_{\text{CE}}}_{\text{bin classification}} + 100 \cdot \underbrace{\mathcal{L}_{\text{omega\_MSE}}}_{\text{sub-bin refinement}} + \underbrace{\mathcal{L}_{\text{amp\_MSE}}}_{\text{amplitude matching}}$$

#### Component 1: Frequency Cross-Entropy ($\mathcal{L}_{\text{CE}}$)

Target bin indices are derived from the table omega values:
$$b_{\text{target}} = \text{round}\!\left(\frac{\omega_{\text{pos}} \cdot N_{\text{FFT}}}{2\pi}\right)$$

where $\omega_{\text{pos}} = |\omega \mod 2\pi|$ mapped to $[0, \pi]$.

Standard cross-entropy over 2049 bins:
$$\mathcal{L}_{\text{CE}} = -\frac{1}{BKT} \sum_{b,k,t} \log p(b_{\text{target}} | \text{logits}_{b,k,t})$$

This is a **classification problem** — much easier than continuous regression of frequency.

#### Component 2: Omega MSE ($\mathcal{L}_{\text{omega\_MSE}}$, weight 100)

$$\mathcal{L}_{\text{omega\_MSE}} = \frac{1}{BKT} \sum \left(\omega_{\text{pred}} - \omega_{\text{target}}\right)^2$$

Because `omega_base` is detached, gradients only flow through the sub-bin residual offset:
$$\frac{\partial \mathcal{L}_{\omega}}{\partial \text{offset}} = 2(\omega_{\text{pred}} - \omega_{\text{target}}) \cdot \text{sech}^2(\text{offset}) \cdot \frac{\Delta\omega}{2}$$

The 100× weight compensates for the small magnitude of omega MSE (~5e-5) to make it comparable to CE (~0.003).

#### Component 3: Amplitude MSE ($\mathcal{L}_{\text{amp\_MSE}}$, weight 1)

$$\mathcal{L}_{\text{amp\_MSE}} = \frac{1}{BKT} \sum \left(a_{\text{pred}} - a_{\text{target}}\right)^2$$

Computed on raw amplitude values (before softplus activation).

#### KLD Loss

Standard VAE KL divergence with warmup ($\beta$ annealing):
$$D_{\text{KL}} = -\frac{1}{2} \sum \left(1 + \log\sigma^2 - \mu^2 - \sigma^2\right)$$

#### MRSTFT Loss (Monitoring Only)

Multi-resolution STFT loss with FFT sizes `[2053, 1021, 509, 257, 129, 65, 33]` is computed but **detached** — it provides a perceptual audio quality metric without contributing gradients. This is because the synthesizer uses frozen table parameters, so the reconstruction quality reflects the table accuracy, not the decoder.

---

## Inference

At inference time, the system operates as a **variational autoencoder** over sinusoidal parameters:

### Autoencoding (Reconstruction)

```
Audio [B, T] 
  → Waveform Encoder → μ, log σ²
  → Reparameterize → z [B, T_ctl, latent_size]
  → Decoder (GRU + per-sine MLPs) → raw_params [B, 2K, T_ctl]
  → SimpleSineSynth → reconstructed audio [B, 1, T]
```

No parameter table is used at inference — the decoder directly predicts the sinusoidal parameters.

### Latent Interpolation

Given two audio clips encoded to latents $z_A$ and $z_B$:
$$z_{\alpha} = (1 - \alpha) \cdot z_A + \alpha \cdot z_B, \quad \alpha \in [0, 1]$$
$$\text{audio}_\alpha = \text{Synth}(\text{Decoder}(z_\alpha))$$

This enables smooth morphing between timbres, because the latent space has been regularized by the VAE KL divergence.

### Random Generation

Sample from the latent prior (empirical distribution):
$$z \sim \mathcal{N}(\mu_{\text{dataset}}, \sigma_{\text{dataset}})$$
$$\text{audio} = \text{Synth}(\text{Decoder}(z))$$

---

## Configuration Variants

### Single Sound (30 chunks, 1 sound)
```yaml
resampling_factor: 1024    # ~23.2ms hop
encoder_strides: [16, 8, 8]
n_sines: 64
stft_n_fft: 4096
```
Result: Median frequency error ~2 Hz

### Stationary Dataset (300 chunks, 10 sounds)
```yaml
resampling_factor: 1024
encoder_strides: [16, 8, 8]
n_sines: 64
stft_n_fft: 4096
```
Result: Median frequency error ~2.4 Hz

### Non-Stationary Dataset (300 chunks, 10 sounds with time-varying parameters)
```yaml
resampling_factor: 512     # ~11.6ms hop (finer temporal resolution)
encoder_strides: [16, 8, 4]
n_sines: 64
stft_n_fft: 4096           # Independent window size (~93ms)
freq_n_fft: 4096           # Frequency bin grid resolution
```
Result: Median frequency error ~4.4 Hz, mean ~10 Hz, 90th percentile ~20 Hz

---

## Key Design Decisions

### Why Cumsum Phase Instead of Explicit Phase?

ComplexSineSynth uses 4 parameters: `(omega, phi, amp_start, amp_end)` with explicit phase. This requires phase unwrapping and suffers from phase discontinuities at frame boundaries. SimpleSineSynth eliminates these issues: cumsum guarantees phase continuity, and the 2-parameter design halves the parameter count.

### Why Distillation Instead of End-to-End?

The `sin(cumsum(omega))` synthesis path creates a highly non-convex loss landscape for audio-domain losses. Gradients oscillate wildly and cancel out through shared network weights. Distillation sidesteps this entirely: the decoder learns in **parameter space** (smooth, well-conditioned) rather than **audio space** (oscillatory, ill-conditioned).

### Why Frequency Classification?

Even in parameter space, **continuous frequency regression is hard** — a small MSE in omega space maps to large perceptual differences. Classification over STFT bins reduces this to a 2049-class problem where each bin covers ~10.8 Hz. The model first "snaps" to the right bin (easy classification), then refines within the bin (easy small-range regression). This two-stage approach converges much faster than pure regression.

### Why Freeze the Table?

The STFT-derived table already contains accurate frequency/amplitude parameters. Since audio-domain gradients can't improve them (due to the cumsum gradient pathology), allowing table updates would only add noise. Freezing the table ensures the distillation targets remain clean.

### Why Per-Sine MLPs?

A single shared MLP predicting all 128 parameters (64 omegas + 64 amps) simultaneously tends to learn correlated features that don't generalize well across sines. Per-sine MLPs allow each sinusoid to specialize, and the einsum-based weight sharing (`[n_sines, input, hidden]`) is parameter-efficient.

---

## Training Command

```bash
conda activate ddsp && python -m cli.train \
  -cn complex_sine/experiment_simple_sine_non_stationary_512_frame \
  trainer.force_restart=true
```

The training uses Hydra for configuration management and PyTorch Lightning as the training framework. Checkpoints are saved to `training/synth/{experiment_name}/`.
