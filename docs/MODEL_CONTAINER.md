# One-file model container: shared rules (PLAUD `.plaud`, PLANC `.planc`)

PLAUD models and PLANC instruments ship the same way: one file per model, which a player loads in one call and reads
everything from. This page holds the rules the two formats share: the container, metadata, version check and
growth, and how a file is made. Each format's own spec adds its submodules, methods and keys:

- PLAUD: `docs/PLAUD_MODEL_FORMAT.md` in the PLAUD repository (`model.json`, schema 1).
- PLANC: `docs/PLANC_INSTRUMENT_FORMAT.md` in the PLANC repository (`instrument.json`, schema 1).

This page is version 1 of the shared rules. It lives in the PLAUD repository; a plugin pack ships it next to the format
specs.

## 1. The file

- A `torch.jit.save` zip archive: TorchScript, CPU, float32. The extension names the family: `.plaud`, `.planc`.
- File name `<id>.<ext>`, where `id` is the model's id in its metadata. The archive's root folder is the file stem
  (the exporter saves under the final name in a scratch folder, then moves the file).
- Saved by PyTorch X (`provenance.torch`); load it with libtorch X or newer. The plugins use libtorch 2.11.0, and files
  are saved with torch 2.11.0 or older.
- Nothing loose at run time: every weight, table, map and constant a player needs is inside.

## 2. Modules

- The top module holds the model's parts as named submodules: lowercase nouns, one per part a player drives on its own
  (PLAUD: `synth`, `prior`; PLANC: `prior`, `decoder`). A part keeps the methods and signatures it had before the
  format, so code that calls it keeps working.
- The top module has `schema_version() -> int`, equal to the metadata's `schema_version`.
- A part that keeps streaming state between calls has `reset()`, which sets that state back to the state of a freshly
  loaded file and touches nothing else (no weight, no setting). A player never zeroes buffers itself.
- Optional parts: the top module says whether it has them (PLAUD `has_prior() -> bool`), and the metadata says the same.

## 3. Metadata: `_extra_files`

- Stored with `torch.jit.save(..., _extra_files={...})`, read with `torch::jit::load(path, device, extra_files)` (C++)
  or `torch.jit.load(path, _extra_files=extra)` (Python), where `extra` maps every name the player knows to an empty
  string. A name the file lacks comes back empty.
- One main file, `<thing>.json` (PLAUD `model.json`, PLANC `instrument.json`), UTF-8 JSON. Its first keys are `format`
  (the family's string: `"plaud-model"`, `"planc-instrument"`), `schema_version` (int), `id` and `name`. It names the
  other extra files it relies on.
- Other extra files: lowercase `snake_case.json` for data, other extensions for binary data (PNG and so on).
- Units are in key names: `_hz`, `_samples`, `_frames` (control or latent frames), `_db` (relative), `_dbfs`, `_bpm`,
  `_s`. Floats taken from tensors are their exact float32 values.
- `provenance.torch` (the torch version that saved the file) and `provenance.date` (ISO 8601, UTC) are required;
  everything else under `provenance` is information.
- A key the spec marks optional may be absent or `null`; the spec says what a player does then.

## 4. The version check (every player, every load)

1. Load with the extra files. A missing or empty main file means the file is not of this family: refuse.
2. `format` must be the family's string.
3. If `schema_version` is above the newest version the player implements, refuse with a message ("made for a newer
   player"). It may read an older version it still supports by that version's rules.
4. Check the required keys of that version and that the shapes agree with the module. Each family has a checker that
   does all of this: PLAUD `tools/check_plaud.py`, PLANC `cli/check_instrument.py`.

A player has one loader for the whole family, which hard-codes nothing that belongs to a model.

## 5. Growing a format

- **Not breaking** (the schema version stays): adding a key, an extra file, a method or a submodule. New keys are
  optional. A player ignores keys it does not know and works when an optional key is absent.
- **Breaking** (bump `schema_version`): removing or renaming a required key; changing a key's type, unit or meaning;
  changing a method's signature or behaviour; changing what `reset()` does.
- The checker holds the required keys of the version it implements and changes with the spec. Each spec lists every
  version, newest first, with what changed.

## 6. Making a file

- One exporter per family writes the format, and it is the only writer: training pipelines end with it.
- The exporter builds the file under a temporary name in the target folder, loads it back, runs the checker, and checks
  it against its source on fixed inputs (every method, the reset, the extra files). Only if every check passes does it
  rename the file into place. Otherwise it writes nothing and says why.
- Converting a file of the old loose format is the same: the source is the old file, and outputs must match it.

## 7. Threads and randomness

- Parts with separate state may run on separate threads on one loaded module. One part's state belongs to one
  thread: never call one stateful part from two threads at once. Each spec gives its measured answer.
- Every part that draws random numbers uses libtorch's global CPU generator. Output is reproducible only when one thread
  calls, after `torch::manual_seed`. With parts on several threads it sounds the same but is not bit-reproducible.
- The intra-op thread pool: each thread that calls libtorch calls `at::set_num_threads(n)` before its first call.
- Load, then warm up off the audio thread: the first calls of a method are slow while the TorchScript executor
  optimises it. Each spec gives the number of warm-up calls.
