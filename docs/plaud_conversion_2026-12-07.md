# PLAUD models converted to `.plaud`, 7 Dec 2026

Every factory model was converted from its newest export with `tools/ts_to_plaud.py` (`experiments/factory_univ/to_plaud.sh`,
`to_plaud_discrete.sh`): no retraining, no weight changed. Each `.plaud` sits next to the `.ts` it came from. The
old files are untouched.

Each conversion checked the new file against the old `.ts` on fixed inputs: synth decode (24 calls of 32 frames, as
loaded), decode with nine bends set (Shape, Simplify, roll, warp, bend range, harmonise, tonal balance where present),
encode, prior forward (24 calls with the pad moving, CFG, smoothing, temperature and a reseed), the prior with
`ode_steps` 12 and `clock_div` 4 (flow), and both `reset()`s (a reset after one history equals a reset after
another). Then `check_plaud.py`. The **max difference is 0.0 in every check of every file** (columns: the number
of checks, all 0.0).

Load = `torch.jit.load` with the extra files, best of 3, Python, torch 2.11.0, 1 thread (the C++ load test gives
the same: 174-183 ms flow, 243 ms discrete). "old files" = the `.ts` plus its `.json` and `_terrain.png`.

| model | file | synth | prior | ch | controls Hz | old files MB | .plaud MB | load old .ts ms | load .plaud ms | checks, max diff |
|---|---|---|---|---|---|---|---|---|---|---|
| contact_structure_flow | `~/code/plaud/experiments/factory_univ/export_v2/contact_structure/contact_structure_flow.plaud` | sine_bank 918+noise_stft 513 | flow | 2 | 187.5 | 36.0 | 36.1 | 132 | 183 | 7, 0 |
| drone_ambient_flow | `~/code/plaud/experiments/factory_univ/export_v2/drone_ambient/drone_ambient_flow.plaud` | sine_bank 918+noise_stft 513 | flow | 2 | 187.5 | 36.0 | 36.1 | 132 | 181 | 7, 0 |
| drone_sampled_flow | `~/code/plaud/experiments/factory_univ/export_v2/drone_sampled/drone_sampled_flow.plaud` | sine_bank 918+noise_stft 513 | flow | 1 | 187.5 | 31.8 | 31.8 | 129 | 181 | 7, 0 |
| harbour_flow | `~/code/plaud/experiments/factory_univ/export_v2/harbour/harbour_flow.plaud` | sine_bank 918+noise_stft 513 | flow | 1 | 187.5 | 31.8 | 31.9 | 130 | 182 | 7, 0 |
| jukebox_jazz_flow | `~/code/plaud/experiments/factory_univ/export_v2/jukebox_jazz/jukebox_jazz_flow.plaud` | sine_bank 918+noise_stft 513 | flow | 2 | 187.5 | 36.6 | 36.6 | 131 | 182 | 7, 0 |
| machine_halls_flow | `~/code/plaud/experiments/factory_univ/export_v2/machine_halls/machine_halls_flow.plaud` | sine_bank 918+noise_stft 513 | flow | 2 | 187.5 | 36.0 | 36.1 | 132 | 182 | 7, 0 |
| percussion_flow | `~/code/plaud/experiments/factory_univ/export_v2/percussion/percussion_flow.plaud` | sine_bank 918+noise_stft 513 | flow | 1 | 187.5 | 31.9 | 31.9 | 130 | 181 | 7, 0 |
| underground_flow | `~/code/plaud/experiments/factory_univ/export_v2/underground/underground_flow.plaud` | sine_bank 918+noise_stft 513 | flow | 2 | 187.5 | 36.0 | 36.0 | 132 | 183 | 7, 0 |
| jukebox_jazz | `~/code/plaud/models/factory1/jukebox_jazz.plaud` | noise_bands 1000 | discrete | 1 | 375 | 201.2 | 201.3 | 188 | 244 | 6, 0 |
| jukebox_jazz_silence | `~/code/plaud/models/factory1/jukebox_jazz_silence.plaud` | noise_bands 1000 | discrete | 1 | 375 | 201.2 | 201.2 | 193 | 249 | 6, 0 |
| drone_ambient | `~/code/plaud/models/factory2/drone_ambient.plaud` | noise_bands 1000 | discrete | 1 | 375 | 201.2 | 201.2 | 191 | 252 | 6, 0 |
| drone_ambient_nosilence | `~/code/plaud/models/factory2/drone_ambient_nosilence.plaud` | noise_bands 1000 | discrete | 1 | 375 | 201.2 | 201.2 | 192 | 247 | 6, 0 |
| drone_sampled | `~/code/plaud/models/factory2/drone_sampled.plaud` | noise_bands 1000 | discrete | 1 | 375 | 201.2 | 201.2 | 189 | 247 | 6, 0 |
| drone_sampled_nosilence | `~/code/plaud/models/factory2/drone_sampled_nosilence.plaud` | noise_bands 1000 | discrete | 1 | 375 | 201.2 | 201.2 | 193 | 248 | 6, 0 |
| percussion | `~/code/plaud/models/factory2/percussion.plaud` | noise_bands 1000 | discrete | 1 | 375 | 201.2 | 201.3 | 188 | 250 | 6, 0 |
| percussion_nosilence | `~/code/plaud/models/factory2/percussion_nosilence.plaud` | noise_bands 1000 | discrete | 1 | 375 | 201.2 | 201.3 | 196 | 250 | 6, 0 |
| contact_structure | `~/code/plaud/models/factory3/contact_structure.plaud` | noise_bands 1000 | discrete | 1 | 375 | 201.2 | 201.2 | 193 | 247 | 6, 0 |
| contact_structure_nosilence | `~/code/plaud/models/factory3/contact_structure_nosilence.plaud` | noise_bands 1000 | discrete | 1 | 375 | 201.2 | 201.2 | 192 | 247 | 6, 0 |
| harbour | `~/code/plaud/models/factory3/harbour.plaud` | noise_bands 1000 | discrete | 1 | 375 | 201.2 | 201.2 | 192 | 246 | 6, 0 |
| harbour_nosilence | `~/code/plaud/models/factory3/harbour_nosilence.plaud` | noise_bands 1000 | discrete | 1 | 375 | 201.2 | 201.2 | 191 | 247 | 6, 0 |
| machine_halls | `~/code/plaud/models/factory3/machine_halls.plaud` | noise_bands 1000 | discrete | 1 | 375 | 201.2 | 201.2 | 192 | 243 | 6, 0 |
| machine_halls_nosilence | `~/code/plaud/models/factory3/machine_halls_nosilence.plaud` | noise_bands 1000 | discrete | 1 | 375 | 201.2 | 201.2 | 193 | 247 | 6, 0 |
| underground | `~/code/plaud/models/factory3/underground.plaud` | noise_bands 1000 | discrete | 1 | 375 | 201.2 | 201.2 | 188 | 242 | 6, 0 |
| underground_nosilence | `~/code/plaud/models/factory3/underground_nosilence.plaud` | noise_bands 1000 | discrete | 1 | 375 | 201.2 | 201.2 | 193 | 243 | 6, 0 |

Control ranges (`controls.list[].range`): the flow models take them from their flow prior's training controls
(the control cache); factory1-3 measure them from 2 minutes of their own prior's output (`controls.range_source`).

Also checked:

- **The pipeline:** `cli/export.py` run from the harbour checkpoints (synth e349 + flow prior, `ddsp` env, torch
  2.1.2) writes `harbour_flow.plaud`, 31.9 MB. Its terrain and `model.json` equal the converted file's, apart from
  `provenance`, and its decode and prior outputs after `reset()` are identical (max diff 0).
- **The legacy round trip:** `tools/plaud_to_legacy.py` on harbour gives a `.ts` with the same methods and nn~
  buffers as the original, identical decode and prior output in torch 2.11.0 and 2.1.2, an identical JSON
  (key for key) and a byte-identical PNG.
- **C++ (libtorch 2.11.0):** `docs/plaud_load_test_ws145617linux.txt`.
