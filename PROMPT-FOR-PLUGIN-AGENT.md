# PLAUD models are now one file: `.plaud`

Your PLAUD plugin loads the old export today: `<name>.ts` (the nn~ module), `<name>.json` (terrain + `controls`) and
`<name>_terrain.png`, plus what the code hard-codes per model. That format is retired. **Every PLAUD model, from now
on, is one `<id>.plaud` file**, and the training pipeline writes nothing else. Replace the old loading with one loader
for `.plaud` files.

## What changed and why

- A `.plaud` is a `torch.jit.save` zip with two TorchScript submodules, `synth` and `prior` (when the model has one),
  and its metadata inside as extra files: `model.json` (everything about the model), `terrain.json` (the pad terrain)
  and `terrain_preview.png`.
- The weights and the code that runs are unchanged. Each factory model was converted from its newest `.ts` and checked
  against it on fixed inputs (decode, decode with bends, encode, prior, prior with ODE steps and clock-div changed,
  resets): **max difference 0.0 everywhere**.
- Why: one file per model that the plugin loads in one call, with nothing model-specific left in loose files or in your
  code. PLANC instruments get the same treatment (`.planc`) with the same container rules, so one loader pattern serves
  both.
- Read `PLAUD_MODEL_FORMAT.md` (schema version 1) and `MODEL_CONTAINER.md` (the rules shared with PLANC).
  `tools/check_plaud.py FILE.plaud` validates a file; `tools/cpp/plaud_load_test.cpp` has the exact libtorch calls below,
  with timing, threading and pairing tests. Build it on the Mac first.

## One loader, nothing per model

Write **one loader** for any `.plaud`. It loads the file with its extra files, checks `format` and `schema_version`,
and takes everything else from `model.json`. Hard-code nothing that belongs to a model: control count, ids, names and
ranges; sample rate, channels, hop; prior inputs, their order, ranges and defaults; ODE steps and clock-div support;
synth kind, component counts and frequencies; decode parameters and their ranges; terrain; bend layers. A plugin that
loads `harbour_flow.plaud` this way must load the next model unchanged, including the noise-band / discrete ones (other
rate, other prior inputs) and a model without a prior. Ignore keys you do not know: new optional keys do not bump the
version. Refuse `schema_version` > 1 with a clear message ("made for a newer PLAUD").

## Loading in C++ (libtorch 2.11.0)

```cpp
#include <torch/script.h>
torch::jit::ExtraFilesMap extra{{"model.json", ""}, {"terrain.json", ""}, {"terrain_preview.png", ""}};
torch::jit::Module m = torch::jit::load(path.toStdString(), torch::kCPU, extra);   // fills extra[...]; absent = ""
m.eval();
if (extra["model.json"].empty()) { /* not a PLAUD model: refuse */ }
auto meta = juce::JSON::parse(juce::String(extra["model.json"]));
if (meta["format"].toString() != "plaud-model") { /* refuse */ }
if ((int) meta["schema_version"] > 1) { /* refuse: made for a newer player */ }
torch::jit::Module synth = m.attr("synth").toModule();
const bool hasPrior = m.run_method("has_prior").toBool();          // == !meta["prior"].isVoid()
torch::jit::Module prior;
if (hasPrior) prior = m.attr("prior").toModule();
auto terrain = extra["terrain.json"].empty() ? juce::var() : juce::JSON::parse(juce::String(extra["terrain.json"]));
```

`m.run_method("schema_version")` returns the same int. Load and warm up off the audio thread. Then, on each part's own
thread: `at::set_num_threads(1)` (each thread that calls libtorch sets its own count), call
`synth.run_method("decode", x)` and `prior.forward({x})` `meta.host.warmup_calls` (3) times, then
`synth.run_method("reset")` and `prior.run_method("reset")`. Measured here (Linux, i7-14700, libtorch 2.11.0, 1
thread; measure on the M1): load 174-183 ms (flow models), 243-252 ms (factory1-3). The first two calls are slow
while TorchScript optimises: decode at 2 frames (512 samples) 178 then 104 ms, then 0.93 ms per call (8.7% of real
time); prior at 32 frames 290 then 206 ms, then 23 ms per call (13.6% of real time; 9.1% at 4 threads).

## Submodules and methods

All tensors float32, CPU, `[1, channels, frames]`. C = `controls.count`, hop = `audio.hop_samples`,
ch = `audio.channels`, I = `prior.input_count`.

`synth` (streaming; audio thread):

| method | signature |
|---|---|
| `decode` | `(Tensor [1, C, n]) -> Tensor [1, ch, n·hop]`: controls in `controls.list` order, one column per frame; consecutive calls are consecutive audio; any n ≥ 1 |
| `encode` | `(Tensor [1, ch, N]) -> Tensor [1, C, N/hop]`, only if `synth.encode` |
| `reset_encoder` | `() -> None`, only if `synth.encode` |
| `reset` | `() -> None`: clears every bit of streaming state (decoder GRU, oscillator phases and amplitudes, delay line, STFT overlap and phases, tonal-balance follower, encoder history); never weights or settings. Replaces zeroing `pretrained.decoder._hidden_state` by hand |
| `get_X` / `set_X` | `() -> float` / `(float) -> int`, for each `synth.params[].id` (names in `params[].get` / `.set`), as before |
| `params` | `() -> List[str]` |

`prior` (streaming; prior worker thread):

| method | signature |
|---|---|
| `forward` | `(Tensor [1, I, n]) -> Tensor [1, C, n]`: inputs in `prior.inputs` order; the next n frames of controls for `decode` |
| `reset` | `() -> None`: the next call starts a new phrase, as after loading |
| `get_ode_steps` / `set_ode_steps` | `() -> float` / `(float) -> int`, only if `prior.ode_steps.supported` (moved here from the model's top level) |
| `get_clock_div` / `set_clock_div` | the same, only if `prior.clock_div.supported` |

Do not call anything under `synth.core`. It is the old compiled model, kept so the file can be unpacked for nn~.
`synth.core.prior` and `synth.core.set_ode_steps` are the old entry points. Use `prior` and its setters.
`synth.core` is only the path to bendable weights (below).

Both parts draw random numbers from libtorch's global CPU generator: the STFT noise part and the noise bands on every
decode, the flow prior at each chunk start, the discrete prior on every token. For reproducible tests: `reset()`, then
`torch::manual_seed(seed)`, one thread.

## Threads: how to load

Tested with libtorch 2.11.0 on Linux (`docs/plaud_load_test_ws145617linux.txt`):

- `synth` on the audio thread and `prior` on the prior thread, **one loaded module: safe**. In 20 of 20 runs on two
  flow models, at 1 and 4 intra-op threads, with the two threads overlapping 82-85% of the time, the results were
  bit-identical to the same calls run one after the other. The parts share no state: decode changes only synth
  buffers and forward only prior buffers, and the exporter checks this for every file.
- **Two threads on one part: not safe.** Two streams through one `synth` at once aborted the process (heap
  corruption in one run, an internal assert in another). One stream per part, one thread per part. For a second voice,
  load the file again.
- With both parts drawing random numbers at once, the output sounds the same but is not bit-reproducible.

So: load the file once per plugin instance; the prior worker owns `prior` (and calls its setters and `reset`), and the
audio thread owns `synth` (and its setters and `reset`). Send parameter changes to the owning thread; don't call a
setter from the UI thread while that part runs.

## Pairing: the `link` chip

Take `synth` from file A and `prior` from file B (load both). Before linking, check:

1. B has a prior.
2. `B.prior.output_count == A.controls.count`, and `B.prior.output_ids` equals the ids of `A.controls.list`, in order.
3. `B.prior.hop_samples == A.audio.hop_samples` and `B.audio.sample_rate_hz == A.audio.sample_rate_hz`.

Refuse the link if any fails, saying which. Do not refuse on ranges: when B's `prior.output_range[i]` p5..p95 falls
outside A's `controls.list[i].range` p1..p99, show a warning. It is a loose style transfer; the latents are each
encoder's own. The eight factory flow models pair with each other (4 controls at 187.5 Hz). The factory1-3 discrete
models (375 Hz) pair with each other but not with the flow models. `tools/check_plaud.py --pair A.plaud B.plaud` runs
the same check.

## Metadata keys and what they replace

| `model.json` key | replaces |
|---|---|
| `format`, `schema_version`, `id`, `name`, `description` | the loader's check; the model's name in the UI (was the file name) |
| `audio.sample_rate_hz`, `channels`, `hop_samples`, `frame_rate_hz` | the nn~ buffers `decode_params` / `prior_params` / `encode_params`; hard-coded 48000, 256, mono / stereo |
| `controls.count`, `controls.list[]` (`id`, `name`, `kind`, `range` {min, p1, p5, p50, p95, p99, max}, `default`) | hard-coded 4 controls and their names (loudness, centroid, latent 1, latent 2); the knob ranges (the M4L device's 0..1 / −1..1, the demo's 1-99 % of excerpts): use p1..p99 for knobs, min..max for the full span |
| `controls.analysis` | the sidecar JSON's `controls` block (encode's feature statistics), unchanged |
| `controls.range_source` | (new) whether the ranges are the training data or measured from the prior |
| `synth.kind`, `synth.tonal_balance` | whether to show tonal balance (sine bank + noise = `both`) |
| `synth.components[]` (`kind`, `count`, `freqs_hz`, `params_offset`), `synth.band_count` | the buffer `pretrained.synths.0._freqs` / `_sine_synth._base_freqs`, 918 oscillators / 513 bins / 1000 bands: drawing the bank |
| `synth.params[]` (`id`, `default`, `min`, `max`, `unit`, `get`, `set`) | the hard-coded decode attribute list and ranges (Shape, Simplify, roll, warp, bend range 0..fs/2, harmonise, tonal balance, ...). Show only the params a file lists |
| `synth.encode`, `synth.postnet` | whether to offer encode / postnet_mix |
| `prior` null or object | "has a prior" |
| `prior.kind` | the sidecar `generation.prior` |
| `prior.inputs[]` (`id`, `name`, `role`, `min`, `max`, `default`, `note`) | the hard-coded inlet layout (11 inputs flow, 10 discrete), the labels, and the defaults (temperature 1, CFG 1, smoothing 0, repetition 0, pad 0.5) and ranges (temperature 0.3..2, CFG 1..3, smoothing 0..0.95). Inputs noted "inert" may be hidden |
| `prior.ode_steps` {supported, default, min, max}, `prior.clock_div` {supported, default, min, max} | the hard-coded ODE steps 24 (1..64) and clock-div; now methods of `prior` |
| `prior.chunk_frames`, `context_frames`, `latency_frames` | the flow prior's 128-frame chunk (its inputs are read at chunk starts) |
| `prior.output_ids`, `output_range`, `hop_samples` | the pairing check |
| `terrain` + extra file `terrain.json` | `<name>.json`'s terrain part and `<name>_terrain.png`: draw from the grids `features[name][row][col]` (0..1, row 0 = bottom), `elevation`, `styles`, `default_rgb`, in the style's grey ramps. `terrain_preview.png` is a matplotlib preview with titles: do not draw it |
| `bend.layers[]` (`label`, `module`, `weight`, `bias`, `kind`, `shape`, `bias_shape`, `ranges`) | the bend page's hard-coded layer list. Walk `module` with `attr(name).toModule()`; take `attr(weight).toTensor()` and write in place (`copy_`) on the owning part's thread between calls. GRU weights stack three gates (r, z, n). `ranges` is null and `ranges_measured` false: measure per model before offering ranges (BENDING.md) |
| `host.decode_frames_per_call`, `prior_frames_per_call`, `warmup_calls` | the 8192-sample nn~ buffer and the warm-up count |
| `provenance.*` | (information) corpus, checkpoints, epochs, configs, the torch that saved the file, the date |

## Where the models are

On ws145617linux, each next to the old export it came from:

- The eight factory flow models (universal synth: 918 oscillators + 513 STFT bins; flow prior; terrain):
  `~/code/plaud/experiments/factory_univ/export_v2/<set>/<set>_flow.plaud` for drone_sampled, percussion, harbour,
  machine_halls, underground, contact_structure, drone_ambient, jukebox_jazz (32-37 MB each). These are the ones to
  ship. They are also in the download pack `plaud_models_v1.tar.gz`, with the specs and tools.
- The sixteen factory1-3 models (1000 noise bands; discrete prior; 375 Hz controls; terrain):
  `~/code/plaud/models/factory{1,2,3}/<name>.plaud` (about 201 MB each; not in the pack).

## What the plugin no longer reads

- `<name>.ts`, `<name>.json`, `<name>_terrain.png`: everything is in the `.plaud`.
- The nn~ buffers `decode_params`, `prior_params`, `encode_params`, and `get_methods` / `get_attributes`.
- `pretrained.decoder._hidden_state` and other buffers zeroed by hand: use `reset()`.
- Every per-model constant in your code (see the table).

## Not tested

Nothing ran on macOS arm64, and the JUCE snippet above is not compiled. The C++ test ran on Linux x86-64 with the
libtorch from the torch 2.11.0 wheel. Bend ranges are not measured. The Max for Live device was not run with files
unpacked by `tools/plaud_to_legacy.py`: they load in torch 2.1.2 and 2.11 and give the same output as the originals,
but nn~ itself was not tried.
