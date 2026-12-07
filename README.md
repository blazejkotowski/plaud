# Performative Latents for Adaptive Unsupervised DDSP (PLAUD)

PLAUD is a modular PyTorch framework for Differentiable Digital Signal Processing (DDSP). It
targets small, personal datasets and emphasizes playability, modularity, and real-time use. The
system is configurable end-to-end — datasets, feature/control spaces, synthesis blocks, losses,
training regimes (including optional adversarial), and a Transformer **prior** for generative
control — and exports to `nn~` for Max/MSP and PureData.

**The flagship instrument** is a realtime generative synth: a DDSP-VAE synthesiser is driven by a
**control trajectory**, that trajectory is compressed to **discrete tokens** by a grouped-VQ codec,
and an **autoregressive Transformer prior** generates those tokens. The prior is steered live by a
learned **style** XY-pad (morphing between the styles in your dataset), with optional slow **LFO**
envelopes, a **territory** XY-pad, and **classifier-free guidance**. It runs in realtime via a KV
cache. → See **[DISCRETE_PRIOR.md](DISCRETE_PRIOR.md)** for the full architecture, control surface,
and tuning guide.

**Core idea**: a single, explicit `ControlSpace` defines the controls (features and/or latents),
their dimensions, and the control rate. The dataset, model, and exports are all built to respect
this schema, keeping components composable and consistent.

## Highlights

- **Explicit ControlSpace**: authoritative source for control dimensions and rate.
- **Modular synth routing**: choose synth blocks and their parameters via config.
- **Multichannel output**: set `audio.n_channels` to synthesize/export N audio channels.
- **Configurable losses**: flexible list (MRSTFT by default) with per-component logging.
- **Optional adversarial regime**: gate discriminator/generator contributions by epoch.
- **Two priors**: a **discrete codec prior** (the style instrument, default) and a simpler
  **continuous mu-law prior** — switched by `prior.discrete.enabled`.
- **Realtime `nn~` export**: TorchScript (or ONNX) models with a streaming, KV-cached prior.

## Install

```zsh
pip install -r requirements.txt
pip install -e .
```

## Concepts

- **`ControlSpace`**: declares control fields (name, dim, source, extractor, normalization) and the
  rate. The DDSP model and dataset derive `feature_dim` / `latent_dim` strictly from this.
- **Registries**: features, synth blocks, losses, and augmentations are registered and instantiated
  by name from configs.
- **Codec (`LatentCompressor`)**: a grouped-VQ autoencoder that compresses the control sequence to
  discrete tokens (`num_codebooks` indices per token) at a chosen token rate.
- **Prior**: a causal Transformer that generates token sequences, conditioned on the style code
  (and optionally LFO / territory), consumed in realtime through a KV cache.
- **Post-net** (optional): a faithful, streaming neural enhancer applied *after* the synth — a
  bounded STFT-domain **transform** of the rough output (not a generator), exposed live as the
  `postnet_mix` knob. See **[docs/PostNet_Architecture.md](docs/PostNet_Architecture.md)**.

## Quickstart — the 3-stage workflow

All three stages read the **same** config file. Configs live in `configs/`; start from the annotated
**[`configs/template.yaml`](configs/template.yaml)**. Stages 1–2 are [Hydra](https://hydra.cc) apps
(`-cn <name>` selects the config; `++a.b=v` overrides an existing key, `+a.b=v` adds a new one).

### 1) Train the DDSP synth

```zsh
python -m cli.train -cn <name> \
  data.dataset_path=/absolute/path/to/dataset \
  ++experiment.name=my_run
```

Trains the DDSP-VAE synth (analysis encoder + control decoder + synth blocks). Artifacts land under
`training/synth/<name>/`. Optional adversarial fine-tuning is epoch-gated via the `adversarial`
section.

> **No local GPU?** A ready-to-run training notebook ships in
> **[`notebooks/Training.ipynb`](notebooks/Training.ipynb)** and runs on **Google Colab** (or any
> Jupyter/GPU host) — mount your dataset, pick a config, and it drives the same `cli.train` pipeline.
> (`notebooks/Train_PLAUD_Colab.ipynb` is a Colab-specific variant.)

#### Silence at loudness 0 (optional, for percussive models)

By default nothing ties loudness 0 to silence: the loudness feature is normalised between the dataset's
5th and 95th percentiles, and the old `RandomMute` augmentation mutes the audio but keeps its cached
features, so silence ends up carried by the latents. A `silence:` block (off by default) makes
loudness alone enough, by regularisation:

```yaml
silence:
  enabled: true
  envelope_prob: 0.3     # share of chunks that get a smooth gain envelope (fade out, fade in or gap)
  ramp_s: [0.05, 0.2]    # envelope ramp lengths; the same envelope scales the audio and the loudness feature
  reg_prob: 0.25         # share of each batch decoded again with loudness forced to 0 (latents kept)
  reg_weight: 1.0        # weight of the hinge on that output's level above floor_db
  floor_db: -70.0
```

Use it for drums and other material with sharp attacks; drones and textures don't need it. Drop
`RandomMute` from `data.augmentations` when it is on. Every model logs `val_silence_db`, the output
level with loudness at 0, so runs can be compared.

### 2) Train the codec + prior

```zsh
python -m cli.train_prior -cn <name> \
  data.dataset_path=/absolute/path/to/dataset \
  ++experiment.name=my_run
```

When `prior.discrete.enabled=true` (the default in the template), this first trains the **codec**
(`LatentCompressor`) under `training/compressor/<name>/`, then trains the **prior** under
`training/prior_discrete/<name>/`. On first run it builds an **LMDB token cache** next to the dataset
(`prior_cache_<key>.lmdb`) and reuses it afterwards.

Useful env overrides:
- `PRIOR_MAX_STEPS=<n>` — overrides `prior.training.max_steps` (the real stop; ~50k is the sweet spot).
- `PRIOR_CKPT_EVERY=<n>` — checkpoint every N steps.
- `PRIOR_NO_PBAR=1` — disable the progress bar (for logs).

```zsh
PRIOR_MAX_STEPS=50000 python -m cli.train_prior -cn <name> \
  data.dataset_path=/absolute/path/to/dataset ++experiment.name=my_run
```

To force rebuilding the cache, delete the `prior_cache_*.lmdb` directory (or change cache-relevant
settings like `prior.model.max_len`, `prior.dataset.stride_factor`, or the codec strides).

### 2b) (Optional) Train the faithful post-net

The **post-net** is a small streaming neural enhancer applied *after* the synth (sharper transients,
corrected spectral envelope), exposed live as the `postnet_mix` knob. It is optional — skip this and
the model exports fine without one. It's a **third training stage** that reads the same config and is
trained *after* the synth, on the synth's frozen output:

```zsh
python -m cli.train_postnet -cn <name> \
  data.dataset_path=/absolute/path/to/dataset \
  ++experiment.name=my_run ++postnet.enabled=true
```

On first run it builds a paired `(rough, real, control)` cache from the frozen synth (dense overlapping
windows, cached next to the dataset as `postnet_cache_<name>_<key>/`), then trains the streaming
transform with an MRSTFT + L1 loss, **bend augmentation** (the same spectral bend applied to both rough
and target, teaching the transform to preserve bends), a gain-slew penalty for click-free gains, and
EMA. Artifacts land under `training/postnet/<name>/` (`best.ckpt` monitors held-out `val_mrstft`).
`cli.export` picks the post-net up automatically (see below).

Enable it once in your config (`postnet.enabled: true`) instead of passing the override each time. The
recipe knobs live in the `postnet` block of **[`configs/template.yaml`](configs/template.yaml)**:
`model.max_gain_db` bounds the per-bin gain (tighter → leans harder on the rough, so bends transmit
better at a small accuracy cost), `training.bend_aug_p` is the bend-preservation dial, and
`training.ema` the weight-averaging decay. `POSTNET_MAX_STEPS` overrides the step cap. Expect
~0.62–0.66 MRSTFT vs ~0.85 raw synth at the standard 4-channel budget. Full design
in **[docs/PostNet_Architecture.md](docs/PostNet_Architecture.md)**. (A research playground with
alternative architectures also lives in `experiments/postnet/`, but the CLI above is the canonical path.)

### 3) Export: one `.plaud` file

Every model is exported as **one file**, `models/<name>.plaud`: the synth, its prior, the terrain, the control
ranges and everything a player needs, as specified in **[docs/PLAUD_MODEL_FORMAT.md](docs/PLAUD_MODEL_FORMAT.md)**
(container rules shared with PLANC: [docs/MODEL_CONTAINER.md](docs/MODEL_CONTAINER.md)). The exporter loads the
written file back, checks it against the scripted model and writes nothing if a check fails. The loose nn~ export
(`.ts` + `.json` + `_terrain.png`) is retired: for nn~ / Max, unpack a `.plaud` with
`python tools/plaud_to_legacy.py models/<name>.plaud`. Validate any file with `python tools/check_plaud.py FILE.plaud`;
convert an old export with `python tools/ts_to_plaud.py OLD.ts`.

```zsh
# --config derives model/prior/compressor dirs + output path (models/<name>.plaud) from <name>.
python -m cli.export --config <name>

# Choose the checkpoint and target rate:
python -m cli.export --config <name> --type last --target_fs 48000

# A post-net trained via cli.train_postnet is picked up automatically (adds the runtime
# `postnet_mix` attribute). Use --no_postnet to skip it, or --postnet <path> to point elsewhere.
python -m cli.export --config <name> --no_postnet
```

`--config <name>` resolves everything from the config: the synth dir, the prior dir, the compressor
checkpoint, the prior kind (from `prior.discrete.enabled`), and the output path
(`models/<name>.plaud`). For a discrete prior the exporter also **auto-builds the style XY-pad map** from
the per-track style centroids. Flags: `--type {best,last}`, `--target_fs`, `--streaming`, `--postnet`
(explicit post-net checkpoint; otherwise auto-resolved from `training/postnet/<name>/`), `--no_postnet`
(skip the post-net), `--prior_checkpoint`, `--compressor_checkpoint`. (The lower-level
`--model_directory` / `--prior_directory` / `--output_path` flags are available for manual exports.)

For an ONNX export, pass an `--output_path` ending in `.onnx`.

## Realtime control surface (in `nn~`)

The exported `prior` method exposes signal-rate controls (each "knob" is a signal). A discrete
style model has **10 inputs → 4 control outputs**:

| Input | Name | Meaning |
|---|---|---|
| 1–4 | `LFO 1..4` | optional slow control-envelope scaffold (loudness, centroid, latent0/1); `0` = off/freeform |
| 5–6 | `Style X / Y` | 2-D style pad (`0…1` each axis) — blends the per-track style centroids |
| 7 | `Temperature` | sampling randomness (~0.5 locked … 1.0 varied; ~0.6 default) |
| 8 | `Style CFG` | how hard to commit to the pad's style (start ~1.5) |

If a model is exported with **territory** conditioning instead of style, channels 5–6 become
`Territory X/Y` and channel 8 is `CFG Strength`; the layout is otherwise identical. Start around
**CFG 1.5 / Temperature 0.6**; see DISCRETE_PRIOR.md §3 for the full tuning guide.

### Synthesis / timbre attributes

Beyond the signal inlets, the synth stage (`decode`) exposes **attributes** — persistent knobs you
set live with a `set <name> <value>` message to the `nn~` object (e.g. `set waveshaping 0.7`). They
shape *how* the control trajectory is rendered to audio and apply on top of whatever the prior
generates. All default to `0` (neutral / off).

| Attribute | Range | What it does |
|---|---|---|
| `postnet_mix` | `0…1` | Strength of the **faithful post-net** — a neural enhancer that reshapes the synth's output (sharper transients, corrected envelope). `0` = raw synth (post-net bypassed, no extra CPU), `1` = fully enhanced (default). Intermediate values are a phase-coherent wet/dry blend. Present only when the model was exported with a post-net. See [PostNet_Architecture.md](docs/PostNet_Architecture.md). |
| `waveshaping` | `0…1` | Morph **and** drive on one knob. `0` = pure noise-band synth (cheapest). `0→0.5` crossfades noise → sinusoidal bank (equal power, and each sine plays at its noise band's level, so the loudness and tilt stay put). `0.5` = pure sines. `0.5→1` adds `tanh` waveshaping (saturation). **Note:** anything above `0` switches on the sine bank, which costs much more CPU than the noise synth. |
| `limit_components` | `0…1` | Partial-thinning **amount**. `0` = keep all bands; toward `1` keeps progressively fewer (`k = (1−amount)·N` bands). |
| `limit_mode` | `0…5` (int) | **Which** bands survive when limiting: `0` loudest (global top-k), `1` density (evenly spread across the spectrum), `2` lower (low-pass), `3` higher (high-pass), `4` peaks (the k most prominent spectral peaks — tonal skeleton), `5` stochastic (random, grainy). |
| `spectral_roll` | `0…1` | Circular spectral shift **up** the spectrum, wrapping the top back to the bottom. `0` = none, `1` = full 360° wrap (returns to the start). A barber-pole / Shepard-style spectral glide. On the universal synth (oscillator bank + STFT noise) it turns the components inside the bend range by index (oscillator `a + i` takes the level of `a + ((i − roll·K′) mod K′)`, `K′` components in the range); before 2026-12 the oscillators were shifted in Hz and squeezed upward instead. |
| `spectral_stretch` | `−1…+1` | Scale the spectrum. `>0` spreads energy toward the highs (brighter/wider), `<0` compresses toward the lows. `0` = neutral. Ignores the bend range; to be dropped from the plugin's interface (kept here so old presets load). |
| `spectral_warp` | `−2…+2` | Power curve on the position in the spectrum, both ends fixed: component `u` (0…1) takes the level at `u^(1/2^warp)`. `>0` pushes energy toward the low end (darker), `<0` toward the highs (brighter). `0` = neutral. On the universal synth it works inside the bend range, on the oscillators' log-frequency axis (the bins' index on the noise part). |
| `bend_range_lo`, `bend_range_hi` | Hz, `0…fs/2` | The bend range (universal synth): warp, roll, harmonise and, on the oscillators, `waveshaping` act on the components between the two only; the rest plays as the model makes it. Defaults `0` and `fs/2` (everything). Shape and harmonise fade over 6 oscillators (60 cents) inside each edge, and a moved edge glides across the next buffer, so dragging it does not click. |
| `harmonise_amount` | `0…1` | How much of each band's power moves onto the notes in `harmonise_notes`. `0` = off. |
| `harmonise_notes` | `0…4095` (int) | Pitch classes to snap to, one bit each: C = 1, C♯ = 2, D = 4 … B = 2048 (D F A C = 4 + 32 + 512 + 1 = 549). Every band between 30 Hz and 12 kHz sends its power to the band nearest its nearest allowed note, in any octave. `0` = off. With `waveshaping > 0` the snapped sines are retuned to the exact note. |
| `harmonise_focus` | `0…1` | `0` = soft peaks (each note spread over ±0.35 semitone), `1` = laser (each note in a single band). |
| `harmonise_cents_0` … `harmonise_cents_11` | `−100…+100` | Detune per pitch class in cents (`_0` = C … `_11` = B), for microtonal tunings. Exact on the sine path; on the noise path the band nearest the detuned note gets the energy. |
| `partial_merge` | `0/1` | Sine path only (`waveshaping > 0`). `1` (default) plays each spectral peak as one sine at its interpolated frequency; `0` = one sine per band, which beats at the band spacing (12 Hz below 3 kHz) when a partial falls between two bands. |

Notes:
- **Order of effect:** bends first (`stretch → warp → roll`, warp and roll within the bend range), then harmonise, then limiting. So
  harmonise snaps the bent spectrum, and limiting thins what harmonise produced.
- **The sine bank starts at fixed random phases.** Starting every sine at 0 lined the equally spaced
  bank up every 83 ms into a 12 Hz pulse.
- **Click-free:** limiting and bends are computed at control rate and smoothed by the synth's
  upsampling, so sweeping `limit_mode`, `limit_components`, or any bend does not click. Their CPU
  cost is negligible; only `waveshaping > 0` is expensive (it enables the sine bank).
- **`limit_mode` is an index** — send whole numbers `0`–`5` (values are clamped; anything else falls
  back to `loudest`).
- **`postnet_mix` is a faithful transform** of the synth's output — bends still pass *through* it at
  `postnet_mix 1`, so combining a bend with the post-net behaves musically rather than being erased.
  It adds ~36 ms latency and streams click-free. The separate `post_net_enabled` attribute is an
  older, unused enhancer — leave it at `0`. Full design in
  [docs/PostNet_Architecture.md](docs/PostNet_Architecture.md).
- `noise_amplitude_attenuation` and `sines_amplitude_attenuation` are registered but currently
  **inert** (reserved for future use).

## Style-pad terrain (visual map of the XY pad)

The Style/Territory XY pad can be exported as a 2-D **terrain heatmap** so a performer can *see* the
landscape they navigate — where the material is rhythmic, percussive, bright, and so on, with the style
embeddings sitting on peaks. For a grid of points across the pad it generates audio at that interpolated
style, measures audio features (rhythmicity, onset density, percussiveness, loudness, brightness,
noisiness), and rasterizes each into the pad's `[0,1]²` space. The output is a JSON (for a Max/PureData
JS renderer) plus PNG previews.

```zsh
# Render a terrain for a trained style model. ALWAYS pass --from_ts pointing at the model you load in
# Max, so the terrain lands on the exact same pad layout (the pad geometry is baked per export).
python -m scripts.render_style_terrain --config <name> --from_ts models/<name>.ts \
  --cfg 3 --temperature 0.4 --seconds 30 --sample_grid 16 --avg_seeds 5 --cache_audio \
  --out terrain_previews/<name>

# Re-render the PNG previews (single-feature heatmaps + RGB composites) from the JSON — instant.
python -m scripts.preview_terrain --json terrain_previews/<name>.json --smooth 1.0

# Tweak a feature definition and recompute the terrain from the cached audio — no GPU.
python -m scripts.recompute_terrain --cache terrain_previews/<name>_audio.npy
```

`cli/export.py` also renders a matching terrain into the `.plaud` it writes (`--emit_terrain`, on by
default; `--no_emit_terrain` to skip); `tools/plaud_to_legacy.py` writes it out as `<name>.json` + `_terrain.png`. A `jsui` renderer for Max/PureData ships at `max/terrain.js`
(resizable; `umenu` to pick the feature/RGB view; a `cfg 0..20` message controls display contrast). See
**[docs/terrain_format.md](docs/terrain_format.md)** for the JSON schema, the pad coordinate convention,
the Max patch wiring, and the `--from_ts` requirement.

## Continuous vs discrete prior

`prior.discrete.enabled` selects the prior:

- **`true` (default, `configs/template.yaml`)** — the discrete codec + style prior described above.
  Uses the `compressor` section.
- **`false` (`configs/experiment*.yaml`)** — a simpler **continuous mu-law** Transformer prior over
  the control trajectory (no codec). Uses the mu-law `prior.model` keys (`quantization_channels`,
  `embedding_dim`, `nhead`, `num_layers`, `dim_feedforward`, `dropout`, `max_len`).

## Configuration

- Configs are Hydra YAML files in `configs/`. **[`configs/template.yaml`](configs/template.yaml)** is
  the annotated canonical template: everything uncommented is a minimal working discrete-prior recipe,
  and every optional block is commented with an explanation.
- Top-level sections: `experiment`, `audio`, `data`, `model` (ControlSpace + synths + decoder),
  `losses`, `adversarial`, `trainer`, `prior` (+ `prior.discrete`), and `compressor`.
- Override existing fields with `++path.to.field=value`; add new ones with `+path.to.field=value`.

### ControlSpace

`model.control_space` is a list of fields; each has `name`, `dim`, `source` (`feature` or `latent`),
and — for features — an `extractor` (registry name) plus `params`. `feature_dim` and `latent_dim` are
the sums of the respective fields; their total is the control vector the prior generates.

## Factory datasets

`cli/source_*.py` collect openly licensed audio and `cli/build_factory.py` turns it into training sets
(48 kHz mono, level-normalised, with `manifest.jsonl` and `CREDITS.md` per set):

- `cli.source_ucsb`: public-domain (pre-1923) cylinders from the UCSB Cylinder Audio Archive, by
  keyword, optionally without voices.
- `cli.source_cassini`: Cassini RPWS wideband electric-field waveforms (NASA PDS, public domain),
  joined into audio.
- Citizen DJ (Library of Congress) packs are downloaded as zips from
  `https://citizen-dj.labs.loc.gov/<collection>/use/`.

`configs/factory1/` trains the first batch from them.

## Multichannel

`audio.n_channels` (default `1`) sets how many audio channels the model synthesizes.

- **Decoder per-channel heads**: one shared latent/feature stream drives `n_channels` independent sets
  of synth parameters. The encoder and feature extractors consume a **mono downmix** of the input.
- **Data**: preprocess with channels preserved (`utils/dataset_converter.py` keeps the source layout by
  default; `--channels N` forces one). At load time, files with fewer channels are zero-padded and
  files with more are cropped to the first `n_channels`.
- **Adversarial**: the discriminator runs per channel and is averaged.
- **Export**: `decode` exposes `n_channels` audio outlets; `encode` accepts `n_channels` inputs.
- **Mono default**: at `n_channels=1` the model is a standard single-channel model. Changing
  `n_channels` rebuilds the dataset cache (it is part of the cache key).

## Testing

```zsh
python -m pytest -q
```

## Troubleshooting

- **“No control windows produced”** when building the prior cache: your dataset chunks are too short
  for `prior.model.max_len`; reduce `max_len`, increase `audio.chunk_duration_s`, or use longer files.
- **Hydra struct-mode errors** when adding keys: prefix new-key overrides with `+`.
- **CPU-only runs**: set the Trainer `accelerator='cpu'` and ensure CUDA defaults are disabled.
- **Groove “comes and goes”**: the codec token rate is too coarse for the beat. Use finer strides
  (e.g. `[4,2,2]` ≈ 43 ms/token) rather than a coarse `[5,5,3]`; see DISCRETE_PRIOR.md §2.

## Max/MSP and PureData

PLAUD exports are compatible with the `nn~` external for Max/MSP and PureData. Install it from the
[nn~ repository](https://github.com/acids-ircam/nn_tilde) and load the exported `.ts` model.

> **Pin `nn~` to version 1.5.6.** Newer releases are known to run the model noticeably slower and can
> break realtime performance — use 1.5.6, not the latest.

### Ready-made Max for Live device

A finished **Max for Live device** (`PLAUD DEV.amxd`) — full performance UI, XY pads, LFO/CFG/temperature
controls, latent looper, and terrain visualizer — ships in **[`max/PLAUD DEV.zip`](max/PLAUD%20DEV.zip)**.
Unzip it and drop `PLAUD DEV.amxd` onto a track in Ableton Live (it bundles the `.maxpat` patchers and
the JS renderers it needs); point its `nn~` object at your exported `models/<name>.ts`.

The JS renderers are also checked in unpacked under `max/` for editing: `max/terrain.js` (the style-pad
terrain heatmap `jsui`) and `max/bending_visual.js` (the spectral-bend/limiting visualizer).
```
