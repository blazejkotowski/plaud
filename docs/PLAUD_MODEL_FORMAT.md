# PLAUD model format (`.plaud`), schema version 1

Every PLAUD model ships as **one file**: the synth (decoder, synths, encoder), its prior when it has one, and everything
a player needs to know about them. There are no loose `.ts` files, no sidecar JSON and no terrain files. A player
loads any `.plaud` through one loader. The loader checks the schema version and reads everything from the file, so it
hard-codes nothing that belongs to a model: control count, rates, ranges, prior inputs, synth kind, frequencies, the
bend page's layers.

The container, metadata, version check, growth and threading rules are shared with PLANC (`.planc`):
[`MODEL_CONTAINER.md`](MODEL_CONTAINER.md). This spec adds what is PLAUD's own.

- Made by `cli/export.py`, the end of every training pipeline (`cli/train_multiple.py` exports to
  `models/<set>/<name>.plaud`). Old exports are converted with `tools/ts_to_plaud.py`. Both go through
  `ddsp/plaud_format.py`, which verifies the file and refuses to write one that fails.
- Checked by `tools/check_plaud.py` (needs only torch): `python tools/check_plaud.py FILE.plaud`, and
  `--pair SYNTH.plaud PRIOR.plaud` for a pairing.
- For nn~ and the Max for Live device, `tools/plaud_to_legacy.py` unpacks a `.plaud` into the old files (§9).
- C++ load, timing, threading and pairing test: `tools/cpp/plaud_load_test.cpp`.
- File name: `<id>.plaud`.

## 1. Loading (libtorch 2.11.0)

```cpp
torch::jit::ExtraFilesMap extra{{"model.json", ""}, {"terrain.json", ""}, {"terrain_preview.png", ""}};
torch::jit::Module m = torch::jit::load(path, torch::kCPU, extra);   // fills extra[...]; absent files stay ""
m.eval();
// check extra["model.json"]: format "plaud-model", schema_version <= 1 (section 8)
torch::jit::Module synth = m.attr("synth").toModule();
if (m.run_method("has_prior").toBool()) { torch::jit::Module prior = m.attr("prior").toModule(); }
```

Python: `torch.jit.load(path, map_location='cpu', _extra_files=extra)`, with the same three names in `extra`.

## 2. What it replaces: the old export, inventoried (7 Dec 2026)

**The code.** The training repository is `~/code/plaud` (`ddsp/`, `cli/`). `cli/export.py` wrapped the trained
`DDSP` (synths + decoder + encoder), its prior and an optional post-net in `ScriptedDDSP`, an `nn_tilde.Module`, and
saved it with `export_to_ts` as **one `<name>.ts`**. The prior was never a separate file at run time: the flow prior's
checkpoint (`training/.../flow_prior/<set>_c64/last.pt`) went into the `.ts` through `--flow_prior`. The exporter then
wrote `<name>.json` and `<name>_terrain.png` (`cli/terrain.py`, `cli/control_stats.py`). `cli/train_multiple.py`
called it as the pipeline's last stage. Nothing else wrote the format.

**The files of an export.**

| file | holds |
|---|---|
| `<name>.ts` | `ScriptedDDSP`: submodules `pretrained` (DDSP: `synths` ModuleList, `encoder` VariationalEncoder, `decoder` Decoder), `stage2` (post-net or Identity), `prior_model` (FlowPriorWrapper, PriorDiscreteWrapper, PriorWrapper or FakePrior) |
| `<name>.json` | the terrain (`resolution`, `orientation`, `axes`, `generation` {cfg, temperature, seed, seconds, pad, prior, sample_grid, steps / avg_seeds}, `feature_names`, `default_rgb`, `styles` [{index, x, y}], `features` {6 grids 128 × 128}, `elevation` 128 × 128; `docs/terrain_format.md`), and `controls` (`version`, `fs`, `n_channels`, `downmix`, `resampling_factor`, `dataset_seconds`, `features` [{name, function, librosa_defaults, center, low/high_percentile, lo, hi, smoothing_kernel_size, normalization, max_abs_error_vs_training}], `latents` {method, dim}, `decode_inputs`) |
| `<name>_terrain.png` | a matplotlib preview of the terrain: six labelled panels plus a composite, 1320 × 1320 (not drawable as a map) |

**The `.ts` module** (factory v2, `harbour_flow.ts`; nn~ conventions):

| member | signature |
|---|---|
| `decode` | `(Tensor params [B, C, n]) -> Tensor audio [B, channels, n·hop]`; C = features + latents (4) |
| `encode` | `(Tensor audio [B, channels, N]) -> Tensor [B, C, N / hop]`, streaming (batch 1) |
| `reset_encoder` | `() -> None` |
| `prior` | `(Tensor x [B, inputs, n]) -> Tensor [B, C, n]`; calls `prior_model.set_options(ode_steps, clock_div)` first (flow) |
| `get_X() -> float`, `set_X(float) -> int` | for X in `waveshaping`, `limit_components`, `limit_mode`, `spectral_roll`, `spectral_stretch`, `spectral_warp`, `bend_range_lo`, `bend_range_hi`, `harmonise_amount`, `harmonise_notes`, `harmonise_focus`, `harmonise_cents_0..11`, `partial_merge`, `tonal_balance`, `postnet_mix`, `noise_amplitude_attenuation`, `sines_amplitude_attenuation`, `ode_steps`, `clock_div` (fewer on older exports) |
| `get_methods`, `get_attributes` | `() -> List[str]` (nn~) |
| buffers `decode_params`, `prior_params`, `encode_params` | `[in_ch, in_ratio, out_ch, out_ratio]` (nn~), e.g. decode `[4, 256, 1, 1]`, prior `[11, 256, 4, 256]` |
| buffers `<attr>_params`, `_enc_*`, `_feat_*` | nn~ attribute mirrors; encode()'s stream state and feature statistics |
| streaming state | `pretrained.decoder._hidden_state` (GRU), synth state (`_theta`, `_a_prev`, `_fifo`, `_s_prev`, `_phi_prev`, `_tail`, `_rise_prev`, `_tb_energy`, `_merge_smooth`, `_phases`), prior state (flow: `past`, `x0`, `x`, `k`, `ready`, ...; discrete: `token_buffer`, KV caches, ...) |

**Who read what.**

| consumer | reads |
|---|---|
| the PLAUD plugin (JUCE, libtorch 2.11.0; its code is not on this machine) | the `.ts` (`decode`, `prior`, the `get_` / `set_` attributes), the sidecar `generation.prior` and the control ranges, the terrain JSON and PNG |
| the Max for Live device (`max/PLAUD DEV.zip`) | `nn~ <model> decode 8192` and `nn~ <model> prior 8192`: two separate loads of the same `.ts`. `set <attr> $1` messages. `terrain.js` reads `<base>_terrain.json` or `<base>.json`. The file dialog accepts `.ts` only. It hard-codes the control ranges (loudness and centroid 0..1, latents −1..1), temperature 0..5 and the model list |
| the ESMUC demo (`esmuc-demos/models/plaud.ts`) | `pretrained.decoder`, `pretrained._synthesize`, `prior_model.reset_state()`, buffer `pretrained.synths.0._freqs`; resets the GRU state by hand |

**The kinds of model on this machine.** 286 exports were found by `tools/inventory_exports.py`, which reads the
archives' code and not their weights (CSV: `docs/plaud_inventory_2026-12-07.csv`).

| count | synth | prior | dates | notes |
|---|---|---|---|---|
| 125 | noise bands (filterbank) | none | 2024-08 – 2026-06 | no terrain, no controls block |
| 63 | noise bands | discrete (KV transformer + latent compressor) | 2026-04 – 2026-12 | 31 with terrain; 23 with controls; 4 with a post-net; includes factory1-3 (16) |
| 61 | noise bands | mu-law (`PriorWrapper`, older autoregressive) | 2024-12 – 2026-06 | no terrain |
| 20 | sine bank + STFT noise (both: tonal balance) | flow | 2026-10 – 2026-12 | the factory flow models; 17 with terrain |
| 8 | sine bank + STFT noise | none | 2026-10 | synth-only research exports |
| 9 | older synth classes (`synths.py` sine / spectral) | none or discrete | 2024-12 – 2026-07 | |

The format covers all of these: one or more synth components of any kind, with or without encoder, post-net, prior
and terrain. Converted so far: the factory models (§10). The flow, discrete and no-prior kinds are implemented. A
mu-law prior has no `reset_state()`, so the exporter refuses it until a reset is written for it (§11).

## 3. Modules

All tensors float32, CPU, batch first, `[batch, channels, frames]`. C = `controls.count`, hop = `audio.hop_samples`,
ch = `audio.channels`, I = `prior.input_count`.

### Top level

| member | signature |
|---|---|
| `synth` | submodule |
| `prior` | submodule, only when `has_prior()` |
| `schema_version()` | `() -> int`, equal to `model.json` `schema_version` |
| `has_prior()` | `() -> bool`, equal to `model.json` `prior != null` |

### `synth`: the decoder and its synths (streaming)

| method | signature | |
|---|---|---|
| `decode` | `(Tensor params [1, C, n]) -> Tensor [1, ch, n·hop]` | the controls in `controls.list` order, one column per control frame; consecutive calls are consecutive audio |
| `encode` | `(Tensor audio [1, ch, N]) -> Tensor [1, C, N / hop]` | only when `synth.encode`: audio to the controls `decode` takes, streaming |
| `reset_encoder` | `() -> None` | only when `synth.encode`: encode's stream starts from silence |
| `reset` | `() -> None` | clears all streaming state (decoder GRU, oscillator phases and amplitudes, delay line, STFT overlap tail and phases, tonal-balance follower, Shape smoothing, the encoder's history). The next `decode` sounds as from a freshly loaded file. Weights and settings are untouched |
| `get_X` / `set_X` | `() -> float` / `(float value) -> int` | for each X in `synth.params[].id`; set takes effect at the next `decode` |
| `params` | `() -> List[str]` | the same ids |

`decode` draws noise from libtorch's global CPU generator (the STFT noise part's phases, the noise bands). For
reproducible output: `reset()`, then `torch::manual_seed(seed)`, on one thread.

`synth.core` is the complete compiled model that the `.ts` used to be, kept so `plaud_to_legacy.py` can write it back
out. Its weights are the ones `synth` and `prior` run on. A player uses it only to reach the bend page's weights (§4.6)
and never calls its methods: `synth.core.prior` and `synth.core.set_ode_steps` are the old nn~ entry points, and
`synth.core.prior_model` is the same object as `prior.model`.

### `prior`: generates the controls (streaming)

| method | signature | |
|---|---|---|
| `forward` | `(Tensor x [1, I, n]) -> Tensor [1, C, n]` | one row per input in `prior.inputs` order, one column per control frame; returns the next n frames of controls, de-standardised, for `decode` |
| `reset` | `() -> None` | the next call starts a new phrase, as from a freshly loaded file (for the discrete prior this includes the pad style it starts from) |
| `get_ode_steps` / `set_ode_steps` | `() -> float` / `(float) -> int` | only when `prior.ode_steps.supported`; Euler steps per chunk, from the next chunk |
| `get_clock_div` / `set_clock_div` | `() -> float` / `(float) -> int` | only when `prior.clock_div.supported`; every generated control held for N frames |

`forward` reads its inputs as the old `prior` method did. The flow prior reads them once per chunk
(`prior.chunk_frames`), at the chunk's first frame; the reseed trigger fires on a rising edge through 0.5 anywhere in
the call. It draws from the global generator: the flow prior at each chunk start, the discrete prior on every token.

## 4. `_extra_files`

| entry | required | content |
|---|---|---|
| `model.json` | yes | everything below (§4.1-4.8) |
| `terrain.json` | when `model.json` `terrain` is not null | the pad terrain, exactly the old JSON minus `controls` (schema: `docs/terrain_format.md`) |
| `terrain_preview.png` | no (`terrain.preview`) | the old matplotlib preview, kept for people and for `plaud_to_legacy.py`. A player draws the map from `terrain.json`'s grids, not from this image |

### 4.1 `model.json`, top

"req." = required in schema 1. Optional keys may be absent or null.

| key | type | req. | meaning |
|---|---|---|---|
| `format` | string | yes | `"plaud-model"` |
| `schema_version` | int | yes | 1 |
| `id` | string | yes | stable identifier, also the file stem (`harbour_flow`) |
| `name` | string | yes | display name |
| `description` | string | no | one line |
| `audio.sample_rate_hz` | int | yes | decode's output rate (48000) |
| `audio.channels` | int | yes | decode's output channels and encode's input channels (1 or 2) |
| `audio.hop_samples` | int | yes | samples per control frame (256 on the flow models, 128 on factory1-3) |
| `audio.frame_rate_hz` | number | yes | sample_rate / hop (187.5, 375) |
| `controls` | object | yes | §4.2 |
| `synth` | object | yes | §4.3 |
| `prior` | object or null | yes | §4.4; null = no prior in the file |
| `terrain` | object or null | yes | §4.5 |
| `bend` | object | yes | §4.6 |
| `host` | object | yes | §4.7 |
| `provenance` | object | yes | §4.8 |

### 4.2 `controls`: what `decode` takes and `prior` gives

| key | type | req. | meaning |
|---|---|---|---|
| `count` | int | yes | C |
| `frame_rate_hz` | number | yes | = `audio.frame_rate_hz` |
| `list[]` | C objects | yes | in channel order |
| `list[].index` | int | yes | 0..C−1 |
| `list[].id` | string | yes | `loudness`, `brightness`, `learned_1`, `learned_2` (features first, then latents) |
| `list[].name` | string | yes | display name |
| `list[].kind` | string | yes | `feature` (measured from audio) or `latent` (learned by the encoder) |
| `list[].source` | string | no | the training name (`loudness`, `centroid`, `latent_0`, ...) |
| `list[].analysis` | string | no | `rms`, `spectral_centroid`, `encoder mean` |
| `list[].unit` | string | no | in words. Features: 0 = the corpus's 5th percentile, 1 = its 95th; values outside occur |
| `list[].range` | object or null | yes | `{min, p1, p5, p50, p95, p99, max}` of the control's values (`range_source`); null = unknown. Knob ranges: p1..p99; the full span is min..max |
| `list[].default` | number | yes | a resting value (p50 when the range is known) |
| `range_source` | string or null | yes | `"flow prior training controls (its control cache)"`: the training data itself. `"the prior's own output: ..."`: measured from 2 minutes of generation when the training controls were not at hand |
| `analysis` | object or null | yes | the old JSON's `controls` block, unchanged (encode's feature statistics) |

### 4.3 `synth`

| key | type | req. | meaning |
|---|---|---|---|
| `kind` | string | yes | `sine_bank` (oscillators only), `noise_bands` (noise bands only), `noise` (other noise synths only), `both` (oscillators and a noise part: tonal balance works), `other` |
| `components[]` | list | yes | the synths, in the order of the decoder's output |
| `components[].index` | int | yes | |
| `components[].kind` | string | yes | `sine_bank` (SineBankSynth), `noise_stft` (StftSynth), `noise_bands` (BendableNoiseBandSynth), or the class name |
| `components[].class` | string | yes | the Python class |
| `components[].count` | int or null | yes | oscillators, STFT bins or bands |
| `components[].freqs_hz` | list or null | yes | each component's frequency (oscillator, bin centre, band centre), for drawing the bank |
| `components[].n_fft` | int | no | StftSynth's FFT size |
| `components[].params_offset` | int | yes | the component's first level in the decoder's output, per channel |
| `band_count` | int | yes | sum of the counts (1431 = 918 oscillators + 513 bins on the flow models; 1000 bands on factory1-3) |
| `tonal_balance` | bool | yes | `set_tonal_balance` does something (kind `both`) |
| `postnet` | bool | yes | a post-net is in the file (`postnet_mix` acts) |
| `encode` | bool | yes | `encode` and `reset_encoder` exist and work |
| `params[]` | list | yes | decode's runtime parameters: `id`, `default`, `min` / `max` (null = not bounded by the code), `unit`, `description`, `get`, `set` (the method names) |
| `randomness` | string | no | |

The parameters on the factory flow models (defaults in brackets): `waveshaping` (Shape, 0..1 [0]), `limit_components`
(Simplify, 0..1 [0]), `limit_mode` (0..5 [0]), `spectral_roll` (0..1 turns [0]), `spectral_warp` (−2..2 [0]),
`bend_range_lo` / `bend_range_hi` (Hz, 0..sample_rate / 2 [0, 24000]), `harmonise_amount` (0..1), `harmonise_notes` (a
12-bit pitch-class mask as a float), `harmonise_focus` (0..1), `harmonise_cents_0..11` (cents), `partial_merge` (0 / 1
[1]), `tonal_balance` (−1..1 [0]), `postnet_mix` (0..1), `spectral_stretch` (kept so old presets load; not for new
interfaces), and `noise_amplitude_attenuation` / `sines_amplitude_attenuation` (inert).

### 4.4 `prior`

| key | type | req. | meaning |
|---|---|---|---|
| `kind` | string | yes | `flow`, `discrete` or `mulaw` |
| `class` | string | no | |
| `inputs[]` | I objects | yes | `forward`'s input rows, in order |
| `inputs[].index` | int | yes | |
| `inputs[].id` | string | yes | `lfo_1..4`, `style_x`, `style_y` (or `territory_x/y`), `temperature`, `style_cfg`, `smoothing`, `reseed`, `repetition` |
| `inputs[].name` | string | yes | the old nn~ inlet label |
| `inputs[].role` | string | yes | `lfo`, `pad`, `temperature`, `cfg`, `smoothing`, `trigger`, `repetition` |
| `inputs[].min`, `max`, `default` | numbers | yes | the range a UI offers and the value to send when it does not drive the input |
| `inputs[].note` | string | no | e.g. "inert": the input is accepted and ignored |
| `input_count` | int | yes | I (11 on the flow models, 10 on factory1-3) |
| `output_count` | int | yes | = the C it gives |
| `hop_samples`, `frame_rate_hz` | int, number | yes | the prior's control rate |
| `output_ids` | list | yes | the ids of the controls it gives, in order |
| `output_range` | list or null | yes | per output, `{min, p1, p5, p50, p95, p99, max}` (as `controls.list[].range`) |
| `ode_steps` | object | yes | `{supported}`; when supported also `default` (24), `min` (1), `max` (64), `applies` |
| `clock_div` | object | yes | `{supported}`; when supported also `default` (1), `min` (1), `max` (64), `unit` |
| `chunk_frames` | int | no | frames generated per chunk (flow: 128); the inputs are read at chunk starts |
| `context_frames`, `crossfade_frames` | int | no | flow: the past it continues from (256), the seam crossfade (16) |
| `latency_frames` | int | no | flow: one chunk |
| `pad` | object | no | discrete: `{kind: style / territory, count}` |
| `randomness` | string | no | |

Flow prior inputs on the factory models: LFO 1-4 (inert, kept so the layout is stable), Style X and Y (0..1, default
0.5), Temperature (0.3..2, default 1 = as trained), Style CFG (1..3, default 1 = off and half the cost), Smoothing
(0..0.95, default 0), Reseed Trigger (rising edge), Repetition (0..1, default 0).

### 4.5 `terrain`

| key | type | req. | meaning |
|---|---|---|---|
| `file` | string | yes | `"terrain.json"` |
| `preview` | string or null | yes | `"terrain_preview.png"` or null |
| `resolution`, `orientation`, `pad`, `features`, `styles`, `generation` | | no | copies of `terrain.json`'s `resolution`, `orientation` (`row0_is_y0_bottom`), `generation.pad`, `feature_names`, the number of `styles`, and `generation` |

Draw the map from `terrain.json`: `features[name][row][col]` (0..1, row 0 = y 0 at the bottom), `elevation`, `styles`
(x, y in [0, 1]), `default_rgb`. A pad position (x, y) in [0, 1]² is what `prior.inputs` `style_x` / `style_y` take.

### 4.6 `bend`: the bend page's layers

| key | type | req. | meaning |
|---|---|---|---|
| `layers[]` | list | yes | about ten layers worth bending, decoder first, then prior |
| `layers[].id` | string | yes | stable id |
| `layers[].part` | string | yes | `synth` or `prior` |
| `layers[].label` | string | yes | for the UI |
| `layers[].module` | string | yes | the module's path from the top: `synth.core.pretrained.decoder.gru`, `prior.model.flow.in_proj` |
| `layers[].weight`, `bias` | string, string or null | yes | attribute names on that module (`weight`, `weight_ih_l0`, `bias_hh_l0`) |
| `layers[].kind` | string | yes | `linear`, `conv1d`, `conv_transpose1d`, `gru_input`, `gru_recurrent` (three gates stacked: r, z, n) |
| `layers[].shape`, `bias_shape` | int lists | yes | the tensors' shapes |
| `layers[].ranges` | object or null | yes | `{smin, smax, noise, off, lfo}` as in the ESMUC bending demo (BENDING.md §2); null = not measured yet |
| `ranges_measured` | bool | yes | false in every file so far: measure per model before offering a range |

On the flow models: decoder features in, latents in, GRU 1 input, GRU 1 recurrent, GRU 2 input, the MLP, the output
layer (component levels), then flow prior in, block 4, block 10, out. On factory1-3 the prior's layers are its token
decoder's (input, upsampling 2, output). In C++, walk the path with `attr(name).toModule()` and take
`attr(weight).toTensor()`. A prior layer is the same tensor under `synth.core.prior_model.*`. Write it in place
(`copy_`), from the thread that runs that part, between calls.

### 4.7 `host`

| key | type | req. | meaning |
|---|---|---|---|
| `decode_frames_per_call.min` / `recommended` | int | yes | 1 / 32 control frames per call. Any n ≥ 1 works; the old nn~ buffer was 8192 samples |
| `prior_frames_per_call.min` / `recommended` | int | yes | 1 / 32 |
| `warmup_calls` | int | yes | call `decode` and `forward` this many times after loading, then `reset()` both: the first calls are slow while TorchScript optimises (§6) |

### 4.8 `provenance`

| key | req. | meaning |
|---|---|---|
| `torch` | yes | the torch version that saved the file |
| `date` | yes | ISO 8601, UTC |
| `exporter`, `python`, `host` | no | |
| `config` `{path, sha256, experiment, dataset_path}` | no | the training config |
| `corpus` | no | the dataset path |
| `synth_checkpoint`, `flow_checkpoint`, `prior_checkpoint`, `compressor_checkpoint`, `postnet_checkpoint` | no | `{path, sha256, epoch, step / global_step, ...}`; a flow checkpoint also records its `config`, its synth `ckpt` and its training `args` |
| `converted_from` `{ts, ts_sha256, ts_date, json, png, ts_saved_with_torch}` | no | for a file converted from an old export |
| `export_args` | no | cli/export.py's arguments |

## 5. The parts and their state

The synth and the prior are separate objects with separate state: `decode` and `encode` change only the synth's
buffers, and `forward` changes only the prior's. The exporter checks this on every file (it lists the buffers each call
changes) and refuses a model whose state it does not know how to reset.

What `reset()` does is generated per file, from the classes in it:

- `synth.reset()` sets the synths' lazily created state back to empty, so each synth rebuilds it on the next call, as
  after loading: SineBankSynth `_theta`, `_a_prev`, `_fifo`, `_rng_prev`; StftSynth `_s_prev`, `_phi_prev`, `_tail`,
  `_rise_prev`, `_rng_prev`; BendableNoiseBandSynth `_merge_smooth` and its sine path's `_phases`; DDSP `_tb_energy`.
  It also zeroes the decoder GRU's `_hidden_state` and calls `reset_encoder()`.
- `prior.reset()` calls the prior's own `reset_state()`. On the discrete prior it first puts back the pad style the
  file was saved with.

A freshly loaded file carries the state its export run left in it, as the old `.ts` did. Call `reset()` before playing.

## 6. Threads, timing, loading

Measured with `tools/cpp/plaud_load_test.cpp`, libtorch 2.11.0, Linux x86-64 (i7-14700)
(`docs/plaud_load_test_ws145617linux.txt`):

- **`synth` on one thread and `prior` on another, one loaded module: safe.** In 20 of 20 runs on each of two flow
  models, at 1 and at 4 intra-op threads, the results were bit-identical to the same calls run one after the other.
  Each run was 40 decodes against 96 prior calls, the two threads overlapping for 82-85% of the time. Both parts draw
  from the global generator, so the test uses a window in which the flow prior integrates without drawing (one-frame
  calls inside one chunk; the test checks that the prior drew nothing). The synth then receives the same random numbers
  as when it runs alone, and any shared state would show as a difference. With both drawing (as always on the discrete
  prior) the output sounds the same but is not bit-reproducible; the discrete pair ran finite in every run.
- **Two threads on one `synth`: not safe.** Two streams through one synth at once aborted the process (heap corruption
  in one run, an internal assert on the bend-range state in another). One stream per part, one thread per part. Two
  threads on one `prior` were not tested; treat them the same.
- Load the file once per plugin instance. Give `prior` to the prior worker thread and `synth` to the audio thread; each
  thread owns its part's setters and `reset()`. For a second voice, load the file again.
- Load: 174-183 ms for a flow model (32-37 MB), 243-252 ms for factory1-3 (201 MB).
- The first two calls of each method are slow while TorchScript optimises. Flow model, 1 thread: decode at 2 frames
  (512 samples) 178 then 104 then about 1 ms, then 0.93 ms per call (8.7% of real time). Prior at 32 frames 290 then
  206 then 23 ms, then 23 ms per call (13.6% of real time; 9.1% at 4 threads). So warm up off the audio thread
  (`host.warmup_calls`), then `reset()`.

## 7. Pairing: a prior from one file, the synth from another

The plugin's `link` chip drives one model's synth with another model's prior (a loose style transfer). Load both files
and take `synth` from A and `prior` from B. The pair is compatible when:

1. B has a prior (`has_prior()`);
2. `B.prior.output_count == A.controls.count` and `B.prior.output_ids == [A.controls.list[].id]`: same controls, same
   order;
3. `B.prior.hop_samples == A.audio.hop_samples` and `B.audio.sample_rate_hz == A.audio.sample_rate_hz`: same control
   rate. A prior at another rate would play at the wrong speed.

Refuse the pair if any of these fails. Ranges do not refuse a pair: the prior gives its own corpus's values, and the
synth reads them as its own (the latents are each encoder's own, so the learned controls carry over only loosely).
When `B.prior.output_range[i]` p5..p95 reaches outside `A.controls.list[i].range` p1..p99, show it (a warning).
`check_plaud.py --pair A B` and `ddsp/plaud_format.py` `check_pairing` implement exactly this.

The eight factory flow models pair with each other (4 controls at 187.5 Hz). Factory1-3 (375 Hz) pair with each other
but not with the flow models.

## 8. Version check

As MODEL_CONTAINER.md §4: load with the three extra files; a missing or empty `model.json` means not a PLAUD model;
`format` must be `"plaud-model"`; refuse `schema_version` above 1 ("made for a newer player"); check the required keys
and shapes (`check_plaud.py` does all of it). Ignore unknown keys.

## 9. nn~ and the Max for Live device

nn~ cannot load a `.plaud`. It appends `.ts` to every path that does not end in `.ts` (`nn_tilde.cpp`: `foo.plaud`
becomes `foo.plaud.ts`), and it calls `get_methods`, `get_attributes` and `<method>_params` on the top-level module,
where a `.plaud` has only `synth` and `prior`. The device's file dialog accepts `.ts` only, and `terrain.js` reads the
terrain from `<base>_terrain.json` or `<base>.json`. Neither can read `_extra_files`.

So for the device: `python tools/plaud_to_legacy.py MODEL.plaud [--out_dir DIR]` writes `<id>.ts` (the compiled model,
`synth.core`, with the prior's `ode_steps` / `clock_div` copied in), `<id>.json` (terrain + `controls`) and
`<id>_terrain.png`, exactly the files the device loads today. The device is unchanged.

## 10. Files converted (7 Dec 2026)

See the conversion report (`docs/plaud_conversion_2026-12-07.md`): every factory model converted from its newest export,
each verified against its old `.ts` (all differences 0.0), placed next to it.

## 11. Not covered yet

- Mu-law priors (`PriorWrapper`, 2024-2026 exports) have no `reset_state()`. The exporter refuses them; a reset needs
  writing before they can be packaged.
- Post-net (`stage2`) streaming state is not in the reset table. A model with a post-net is refused until it is added
  (the exporter detects the state).
- Bend ranges are not measured (`ranges_measured: false`).

## Versions

- **1** (7 Dec 2026): first version. Submodules `synth` (decode, encode, reset_encoder, reset, params, get_/set_ per
  parameter; `core`) and `prior` (forward, reset, get_/set_ ode_steps and clock_div); `schema_version()`,
  `has_prior()`; `model.json`, `terrain.json`, `terrain_preview.png`.
