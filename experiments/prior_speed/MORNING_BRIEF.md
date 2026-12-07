# Morning brief — controllable coherent prior

## TL;DR
The controllable mechanism works. **M3** = one prior with **territory selection + interpolation + LFO control**,
on a coherent base. Audition clips in `outputs/m3/`. Realtime export of these controls needs a
wrapper-interface decision (below) — left for your sign-off. Harmsworth (texture) version trained
overnight to check the approach generalizes to the synth's strong domain.

## What to listen to (outputs/m3/, morelli)
- `m3_terr0.wav` … `m3_terr5.wav` — the 6 territories (distinct zones). Per-territory mean controls
  span loudness 0.12–0.50, centroid 0.17–0.70, distinct latents → genuinely different material.
- `m3_morph_0to3.wav`, `m3_morph_5to1.wav`, `m3_morph_1to4.wav`, `m3_morph_0to5_long.wav` (40s)
  — **continuous interpolation** between territories (embedding blend). The long one is the clearest demo.
- `m3_lfo1.wav` / `m3_lfo2.wav` / `m3_lfo3.wav` — **LFO drive** at 1/2/3 Hz (groove speed should track).
- `m3_terr2_lfo2.wav`, `m3_terr4_lfo2.wav` — **territory + LFO together**.

## How it works (and how to drive it offline now)
`cli/generate_prior_discrete_audio.py` flags:
- `--territory K` (discrete zone), or `--territory_a I --territory_b J` (morph I→J over the clip).
- `--cond_lfo --cond_lfo_beat_hz HZ` (LFO envelope drive).
Model: `configs/morelli_rt_m3.yaml` (cond_envelope + cond_augment + num_territories 6, len512).
The prior conditions on a slow control envelope (the win that gave coherence) AND a territory
embedding (added per position). Interpolation = blend territory embeddings (free).

## DECISION NEEDED: nn~ control layout for realtime export
The KV inference path already supports cond + interpolated-territory (parity-tested). The realtime
wrapper (`cli/export.py PriorDiscreteWrapper`) needs its input tensor redefined. Proposed layout
`x: [B, C, steps]`:
- channels `[0 : cond_dim(4)]` = LFO envelope per control channel (loudness, centroid, lat0, lat1)
- channels `[cond_dim : cond_dim+num_territories(6)]` = territory weights (blend → interpolation; one-hot = pick one)
- channel `[-2]` = temperature
- channel `[-1]` = prediction strength
Per generated token, the wrapper samples cond + territory-weights at the current frame, computes
territory_vec = weights · territory_table, and calls `kv.decode(token, cond=…, territory_vec=…)`.
Open Qs for you: keep `transposition` (post-hoc output bias) too? expose territory as 6 weights or
as a 2-D map? smoothing of the incoming LFO? I'll build it once you confirm.

## WS4 (joint codebook) — quality pass, plan
Independent per-codebook sampling can produce off-manifold frames (timbre grain). Plan: depth-AR
head (predict cb_i | cb_<i within each step) — transformer/KV unchanged, only the output head +
sampling. Build head + `_step` (teacher-forced over codebooks) + sequential offline sampling, train,
audition; then port joint sampling to KV/wrapper. Orthogonal quality win; do together.

## Overnight runs (both complete)
- M3 (morelli): done, acc 0.998. 15 clips in `outputs/m3/`.
- harmsworth_m3 (textures): done, acc 0.998. 8 clips in `outputs/hw_m3/`
  (hwm3_terr0..5, hwm3_morph_0to4, hwm3_lfo2) — check whether territory+LFO control reads
  even more clearly on textures (the synth's strong domain) than on morelli beats.

## Notes / caveats
- Autocorr period-tracking is an unreliable screen (fine structure fools peak-picking) — judge by ear.
- No git actions taken. All configs/models under `configs/` and `training/…_m3`.
