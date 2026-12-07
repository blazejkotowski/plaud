# Discrete prior — realtime speedup sweep (harmsworth_stereo)

**Goal:** make the codec (discrete) prior generate tokens fast enough for realtime
in nn~, without meaningfully hurting control-curve reconstruction. Baseline =
`harmsworth_stereo.yaml` (`e64 l4 ff1024 len256`, 3.24M params).

## Realtime budget

The prior runs autoregressively in `PriorDiscreteWrapper` with **no KV cache** —
every generated token is a full forward over the current context. Context grows
as a sawtooth from `max_len//4` to `max_len`, so the **worst case is a full
`max_len`-token forward**.

```
control_rate = fs / resampling_factor = 48000 / 32          = 1500 Hz
token_rate   = control_rate / compression_ratio = 1500 / 16 = 93.75 tokens/s
budget       = 1000 / 93.75                                  = 10.67 ms / token
```

RTF = budget / ms_per_step. **rtf_full** (worst case, full context) is the metric
that matters for dropout-free realtime; rtf_mean alone is misleading because the
sawtooth spends time at short contexts.

CPU benchmark: `scripts/bench_prior_rtf.py` (replicates the wrapper's inner loop).

## Method

- One fixed, already-trained LatentCompressor (compression 16x) → token cache is
  shared, so only the prior is retrained per config (cheap).
- Quality metric: **train token accuracy** (next-control-token prediction =
  reconstruction fidelity). `val` has only 1 held-out sequence here, so it is
  noise; this prior memorizes a single artist's corpus.
- Fairness: every config trained to **10,000 optimizer steps**, and the token
  **stride is fixed at 2** (`stride_factor = 2/max_len`) so all configs see the
  same ~80k windows. (First pass had a confound: `int(seq_len*0.01)` shrinks the
  stride for short `seq_len`, doubling the dataset and tanking accuracy — fixed.)
- Plateau acc = mean per-step train acc over steps [8000, 10000].
- RTF re-measured cleanly (no concurrent load), single-thread (conservative; an
  audio callback is effectively one core) and 4-thread (bracket).

## Results (single-thread RTF)

| config            | max_len | params | plateau acc | full-ctx ms | rtf_full | rtf_mean | realtime |
|-------------------|--------:|-------:|------------:|------------:|---------:|---------:|:--------:|
| **baseline**      |     256 | 3.24M  |   **0.911** |        14.8 | **0.72** |     1.36 |  ❌ no    |
| **len128** ★      |     128 | 3.24M  |   **0.899** |         7.0 | **1.52** |     2.47 |  ✅ yes   |
| **len96**         |      96 | 3.24M  |   **0.892** |         5.3 | **2.00** |     3.12 |  ✅ yes   |
| d128 (½ d_model)  |     256 | 1.36M  |       0.557 |         7.6 |     1.40 |     2.96 |  ✅ yes   |
| l2 (½ layers)     |     256 | 1.66M  |       0.719 |         7.5 |     1.42 |     2.98 |  ✅ yes   |
| e48 l3 len128     |     128 | 1.69M  |       0.682 |         3.9 |     2.75 |     4.66 |  ✅ yes   |
| e32 l4 ff512 len128 | 128   | 0.83M  |       0.335 |         2.6 |     4.11 |     6.84 |  ✅ yes   |

4-thread RTF (for reference): baseline rtf_full 2.31, len128 4.37, len96 5.56.

## Conclusion

**Shortening the context window is the right lever; shrinking the architecture is not.**

- Reducing `max_len` 256→128 makes the model realtime (rtf_full 0.72→1.52) at the
  cost of **1.2% accuracy** (0.911→0.899). Architecture, param count, and weights
  are otherwise untouched — a **one-line config change**.
- Every architecture shrink (½ d_model, ½ layers, smaller FFN) collapses accuracy
  to 0.56–0.72 for *less* speed gain than the context cut. Next-control-token
  prediction is dominated by local context, so capacity is precious and long
  context is nearly free to drop.

## Convergence check (longer training)

The 10k-step numbers above are a *matched-budget* comparison, not full convergence.
Trained longer, `len128` keeps climbing well past the baseline's 10k plateau:

| config        | 10k steps | 30k steps (plateau 20k–30k) |
|---------------|----------:|----------------------------:|
| baseline 256  |     0.911 |            0.952            |
| len128        |     0.899 |            0.949            |

At full convergence the two are **identical within single-batch noise** (0.952 vs
0.949). The context cut has **no real accuracy cost**; the 10k-step gap was just
undertraining (shorter sequences optimize slightly slower early, then catch up).

### Recommendation

Primary: **`max_len = 128`** (`configs/harmsworth_stereo_rt.yaml`). 1.5x worst-case
headroom single-thread, 4.4x on 4 threads, –1.2% acc, ~1.36s token memory.

Safety option for slower CPUs: **`max_len = 96`** — 2.0x headroom, –1.9% acc, ~1.0s
memory. Trade a hair more accuracy / long-range coherence for margin.

Do **not** touch the compressor / latents: prior-only context reduction already
clears realtime with margin, so the latents keep their full information.
