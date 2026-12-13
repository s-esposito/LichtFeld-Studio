# The optgs optimizer with MRNF and IGS+

Status: implemented. `--optimizer optgs` runs with `--strategy mcmc`, `igs+` and `mrnf`. Results are in section 6.

## 1. What has to change, and where

optgs keeps state for every Gaussian, indexed by row: a latent state, and the Adam state of its input normalizer
(moments m, v and step t). Whenever a strategy adds, overwrites, removes or reorders rows, it must record the change in
the `RowMap` (`src/training/optimizer/row_map.hpp`), which the optimizer hands to optgs.cpp at its next step.

**optgs.cpp: no change.** Its row origins (API v2, unchanged in v3) already express every operation of the PyTorch reference
(`optgs/scene_trainer/optimizer/layer.py`, `optimizer_knn_based.py`, defaults in `refiner/*.yaml`):

| Operation | PyTorch optgs (reference) | optgs.cpp, as LichtFeld records it |
|---|---|---|
| clone | child: latent copied; m, v, t zero. Parent untouched | child `CHILD`, parent `KEPT` |
| split | parent dropped; each child: latent copied; m, v, t zero | every child `CHILD` of the parent; no row `KEPT` from it |
| prune | row dropped; survivors keep everything | row not named by a `KEPT` row; survivors `KEPT` |
| MCMC relocate | both rows: latent copied; m, v, t zero | both `CHILD` |
| MCMC add | latent random; m, v, t zero | `NEW` |
| opacity reset | opacity moments of every row zero; t kept | flag `OPTGS_RESET_OPACITY_MOMENTS` |
| reorder | (none) | `KEPT` with a permuted source |

**LichtFeld: all the work.** Three parts: new `RowMap` operations, hooks in each strategy, and a few fixes in the
trainer that the survey of the code turned up.

## 2. What MRNF and IGS+ do to rows

Both use soft deletion and the same split. Line numbers are of the fork at 89f5ee531.

| Mutation | IGS+ | MRNF | Record as |
|---|---|---|---|
| Soft delete (row stays, marked free) | `remove` :966 | `soft_delete_rows` :1498 (prune, retire, exchange victims, `prune_at_step`) | `clear(rows)`: `FRESH` |
| Split: the parent row is overwritten by child A; child B goes to a free slot, or is appended once free slots run out | `LAS_densify` :382, per chunk | `split_parents_into_children` :1968, per chunk | parent and child B both `CHILD` of the parent (PyTorch's split) |
| Seeds with no parent (free slots, then appended) | none | `append_blob_seeds` :2866 | `seed(rows)`: `NEW` (D2) |
| Compaction (stable gather, fewer rows) | none | `compact_splats` :2135 (`enforce_max_cap`, `remove_gaussians`) | `select(survivors)`: `KEPT` (D1) |
| Opacity reset | `reset_opacity` :650 | none | the opacity-moments flag |
| Morton reorder | `for_each_gaussian_row` :834 | `for_each_gaussian_row` :1222 | permute the map (as MCMC, done) |
| Position noise | none | `inject_noise` :2441, and a fused variant | once per optgs step (as MCMC, done there) |

Both strategies reset the Adam moments of a split's parent and child, which is what `CHILD` does in optgs. Neither has a
clone.

## 3. Phases

### Phase 0: common groundwork

1. `RowMap` operations, each with a unit test on small tensors:
   - `split(parents, child_rows)`: grows the map when `child_rows` go past its end, then marks parents and children
     `CHILD` of the parent's source. A child of a `FRESH` or `NEW` row keeps that origin, as `relocate` does now.
   - `mark_children(rows)`: for a parent that was shrunk and reset but whose child was dropped (failed capacity
     preflight).
   - `append_unparented(count)`: for seeds (D2).
   - `select(keep_rows)`: gathers the map to fewer rows, for compaction.
   - `reset_opacity_moments()`: a flag the optimizer passes to `set_gaussians_device` and clears at `reset`.
2. `set_row_map` moves to `IStrategy` (default: ignore), replacing the `dynamic_cast<MCMC*>` in the trainer.
3. **Refine on step boundaries.** A refine runs at the start of an iteration, while optgs may hold up to 7 views of
   gradient for its next step. The strategies zero the gradient rows of the rows they touch, and a compaction drops
   the whole buffer, so that step sees a partial gradient for those rows. In PyTorch optgs, densification runs between
   steps. First measure how often this happens with MCMC today; then run the strategy's row changes only when no
   gradient is pending. This affects MCMC too.
4. Trainer fixes found by the survey, all affecting MCMC too:
   - Live parameter edits (`setParams`) and checkpoint load replace the parameters without re-applying
     `apply_optgs_settings` or `optgs_unsupported`: re-apply both.
   - Frozen rows and crop damping are masks on Adam's step, which optgs replaces: refuse them under optgs for now.
   - Resume: nothing of optgs is saved, and a resumed run starts a new session without saying so. Log a warning now;
     saving the state is T3 (checkpoints) of the main plan.
   - An OOM between a strategy's row change and its `RowMap` call leaves a stale map: record in the map first.

### Phase 1: IGS+

The smaller one: no compaction, no seeds, no noise.

1. Hooks: `clear` in `remove`; `split` per chunk in `LAS_densify`, after the free-slot fill and after the append, so
   that the early return on a failed preflight leaves map and model equal; `mark_children` for the parents whose child
   was dropped; the map in `for_each_gaussian_row`; the opacity flag in `reset_opacity`.
2. Check whether a free row can be drawn as a split parent (the sampling clamps every score to 1e-12); exclude free
   rows if so.
3. Allow `igs+` in `optgs_unsupported`.

### Phase 2: MRNF

1. Hooks: `clear` in `soft_delete_rows`; `split` per chunk in `split_parents_into_children` (the aligned parent and
   child rows are already built there for ray depth); `mark_children`; seeds in `append_blob_seeds`, using the count
   actually appended; `select` in `compact_splats`; the map in `for_each_gaussian_row`.
2. Noise once per optgs step, as MCMC. Check first what the fused noise path does when the backward is deferred: it
   may mark the noise as done without adding it.
3. Allow `mrnf` in `optgs_unsupported`. LiDAR priors, which add MRNF's external seeds, stay refused (they need depth
   or normal losses).

### Phase 3: validation, per strategy

1. `RowMap` unit tests (phase 0).
2. A debug check at every optgs step: the map's size equals the model's; every source is in range; soft-deleted rows
   are `FRESH`.
3. Garden 4x, 16000 views, from `init.ply`, LichtFeld's eval: the strategy with Adam, with optgs, and with optgs where
   every refine marks all rows `FRESH` (a control: carrying the state should not score below dropping it).
4. One run in the GUI.

The model was not trained with densification, so the scores check that nothing breaks, not that optgs beats Adam.

## 4. Decisions

- **D1. Compaction (MRNF).** LichtFeld's Adam zeroes every row's moments when it compacts. PyTorch optgs's prune keeps
  the survivors' state. Decided: follow PyTorch, survivors stay `KEPT`.
- **D2. Seeds with no parent (MRNF's blob seeds).** PyTorch optgs has no such operation. `FRESH` gives a zero latent
  state; `NEW` gives a random one, as a Gaussian has at scene start, but optgs.cpp requires a `NEW` row to name an
  existing source row (it takes nothing from it). Decided: `NEW`, naming row 0 (`FRESH` before the first step, when
  there is no row 0 yet).
- **D3. Order.** Decided: IGS+ first, because it needs a subset of MRNF's hooks, then MRNF.

## 5. Not in this plan

- Edits of the training model from the GUI or the Python API while training (delete, crop, `apply_deleted`). A
  compaction is caught by the size check and stops the run; a mask-only delete is not seen. They corrupt Adam training
  in the same way.
- Saving optgs's state in checkpoints (T3).

## 6. What was done, and results

- `RowMap` gained `grow_to`, `mark_children`, `seed`, `select` and the opacity-moments flag (`split` is `grow_to` plus
  the existing `relocate`); 10 unit tests in `tests/test_row_map.cpp`. `IStrategy::set_row_map` replaces the
  `dynamic_cast<MCMC*>`.
- Refines on step boundaries: with several views per update (8 under optgs), `refine_every` is rounded to a multiple
  of them and `stop_refine` floored to one, so a refine (which runs at the start of an iteration) never meets a
  pending gradient. Every MRNF and IGS+ row
  change runs at a refine or at `stop_refine`. On garden with MCMC and `refine_every` 96 this moved PSNR by +0.02 dB.
- Trainer: live parameter edits and checkpoint load re-apply the optgs settings and refusals; frozen rows (`--add-splat`,
  noise infill) are refused; a resume logs that optgs's state restarts; crop damping is off (`cropbox_lr_scale` 1).
- Extra parameters keep their own Adam: exposure correction, bilateral grid, PPISP, pose refinement and calibration
  correction run with optgs, which steps only the Gaussians (as LichtFeld's Adam steps those parameters separately).
  Still refused: depth and normal losses (they add to the Gaussians' gradient, like the regularizers that the optgs
  settings zero), colors-only training and the PPISP controller's distillation (both freeze Gaussians in Adam's step),
  and any SH degree but 3, the model's; choosing optgs in the panel sets it.
- MRNF noise: once after each optgs step, as MCMC; the fused noise of the backward is off under optgs.
- Not changed: an OOM between a strategy's row change and its `RowMap` call. Either order leaves a window; the model's
  OOM undo truncates rows, which the size check catches.
- IGS+ draws split parents with every score clamped to at least 1e-12, so a free row could in principle be drawn; with
  real scores near 1 and at least k nonzero rows, the Gumbel top-k does not pick it in practice. Same under Adam; left.
- LichtFeld uses optgs.cpp API v6 (bound columns since v4; `-DOPTGS_CUDA=ON`): the session reads the gradients in AdamOptimizer's buffers
  and updates the model's tensors in place (bound columns), with no copy of either on either side. It is created once
  from a host copy; its per-row state is remapped only when the strategy changed the rows (`RowMap::changed`). shN is
  bound in place when stored as fp32, as it is for a run launched with optgs; 16-bit codes (optgs chosen later in
  the GUI) go through a canonical fp32 copy each step.
- Settings: optgs's two step variants, as optgs.cpp's `all_rows`: by default (setting A) only the Gaussians with a
  gradient, their neighbours searched every step (the model's released config); `--optgs-all-rows` (setting B) every
  Gaussian, their neighbours searched every `--optgs-knn-every N` steps (default 100).
  Backend and device stay fixed (CUDA device 0, where LichtFeld's tensors are).
- Views per update (`--views-per-update N`, `views_per_update`), for either optimizer: each iteration still renders one
  view, and `AdamOptimizer` adds up the gradients of N iterations and updates at the last (iteration % N == N - 1),
  through optgs's step under optgs. 0, the default, is the optimizer's own: 1 for Adam, 8 for optgs, what its model
  was trained on. With N > 1 the fused backward+Adam path is off, MCMC's and MRNF's noise is added once per update,
  and refinement is aligned to updates as above.
- GUI: the training panel has an Optimizer select (Adam, optgs) under Strategy; with optgs, the library and model
  (with file pickers filtered to `.so`/`.dll`/`.dylib` and `.gguf`, showing `$OPTGS_LIBRARY`/`$OPTGS_MODEL` when
  unset) and the two step settings. They are structural: fixed once training starts.
- Choosing optgs in the panel: a dialog lists the settings it cannot run with (depth/normal loss, GUT, sparsity, the
  PPISP controller's distillation, SH degree) and changes them on confirmation; the settings it was trained for
  (regularizers off, SH interval 1, refinement aligned, no crop damping) are written into the panel, and switching back
  to Adam restores each one not edited since. The library and model chosen with Browse are remembered
  (`optgs.json` in the data folder) and filled in when optgs is chosen with them unset. The status bar shows
  "(Strategy/3DGS, optgs)".

Garden 4x, 16000 views, from `init.ply`, LichtFeld's eval:

| Strategy | Optimizer | Max Gaussians | PSNR | SSIM | LPIPS | Wall |
|---|---|---|---|---|---|---|
| MCMC | optgs | 1M | 25.58 | 0.793 | 0.218 | 458 s |
| IGS+ | Adam | 4M (default) | 27.83 | 0.877 | 0.091 | 125 s |
| IGS+ | optgs | 4M (default) | 26.06 (after the 2026-12-12 memory work; before it, out of GPU memory at 1.3M Gaussians on a shared GPU) | 0.825 | 0.142 | 454 s, peak 11.0 GiB |
| IGS+ | Adam | 1M | 26.93 | 0.837 | 0.157 | 95 s |
| IGS+ | optgs | 1M | 25.43 | 0.778 | 0.239 | 352 s |
| MRNF | Adam | 5M (default), exposure correction | 28.23 | 0.883 | 0.083 | 225 s |
| MRNF | Adam | 1M, no exposure correction | 27.10 | 0.846 | 0.148 | 89 s |
| MRNF | optgs | 1M, no exposure correction | 26.06 | 0.803 | 0.212 | 228 s |

Every optgs run trained to the end with its strategy densifying, with no size mismatch between the map and the model.
optgs scores below Adam here, as expected of a model trained without densification; earlier MCMC runs scored 25.22 to
25.49 as the row recording was fixed. IGS+'s 4M cap did not run with optgs: the run above shared the GPU; alone,
optgs.cpp's session estimates about 3.5 to 3.9M Gaussians in 24 GB (3.5 KB per Gaussian in the engine). The wall times
were measured on a GPU shared with other jobs at times, so only compare them within a pair.

Matched pairs: the Adam run loads the optgs run's `training_config.json` and overrides only `--optimizer adam`, so the
settings (optgs's included: no regularizers, SH interval 1, aligned refinement) are the same. Garden 4x, 16000 views,
1M Gaussians:

| Strategy | optgs PSNR | optgs wall | Adam PSNR | Adam wall |
|---|---|---|---|---|
| MCMC | 25.46 | 278 s | 25.74 | 90 s |
| IGS+ | 25.87 | 262 s | 26.97 | 84 s |
| MRNF | 26.19 | 268 s | 27.45 | 84 s |

Views per update, MCMC with the same settings: Adam with 1 view per update 25.66 (115 s), with 8 views per update
24.85 (100 s; an eighth of the updates at the same learning rates); optgs with its default 8 25.44 (288 s), as before
the change (25.46).

Bound columns (API v4), the same optgs configs as the table above:

| Strategy | v3 PSNR | v3 wall | v4 PSNR | v4 wall | v4 peak VRAM |
|---|---|---|---|---|---|
| MCMC | 25.46 | 278 s | 25.61 | 224 s | 3940 MiB |
| IGS+ | 25.87 | 262 s | 25.54, 25.49, 25.75 | 192 s | 3820 MiB |
| MRNF | 26.19 | 268 s | 26.22 | 203 s | 3950 MiB |

The time saved is v3's per-step copies of the model and gradients and its state remap. The IGS+ v4 runs above were
below v3: v3 clamped every value into the engine's ranges and normalized the quaternions before each step, while v4
clamps only the update, so the values the strategies write between steps reached the network out of range. With the
same clamp and normalization in place before each step, IGS+ 25.67, 26.26, 25.77 (mean 25.90, 193 s): v3's again.

Change log of the optgs performance and memory work (one commit each, so any can be reverted alone):

| Commit | Change | Check |
|---|---|---|
| 3085bb7a9 | API v4: bound columns, no per-step copies | table above |
| 4bc802b06 | Clamp and normalize the inputs before each step | IGS+ mean 25.59 to 25.90, wall unchanged |
| 407831949 | API v5; active_only still searches every step | MCMC 25.50, 226 s |
| 55abefd8b | RowMap marked changed only by real changes: the refine undo snapshot read it every iteration, so every step remapped the engine's state | MCMC 25.50, 226 to 206 s; IGS+ 25.63, 193 to 179 s; update step 27.8 to 25.0 ms, 310 to 28 MB copied |
| a65606a08 | No Adam moments under optgs (the engine keeps its own): AdamConfig::moments off, gradients only | peak VRAM MCMC 3940 to 3790, IGS+ 3852 to 3698, MRNF 3950 to 3834 MiB; PSNR 25.42 / 25.73 / 26.15; Adam unchanged (IGS+ 26.91, MRNF 27.44) |
| 982a48392 | SH-rest kept fp32 for runs launched with optgs (no 16-bit codes, so no fp32 scratch and no decode/encode per step) | peak VRAM MCMC 3790 to 3666, IGS+ 3698 to 3582, MRNF 3834 to 3740 MiB; PSNR 25.57 / 25.81 / 26.10; Adam unchanged |
| 9c731fd8c | API v6 (setting A optgs.cpp's default); LichtFeld sets both fields, keeping B by default and A with --optgs-active-only | MCMC B 25.48, 197 s, 3700 MiB |
| 5fdd85508 | Setting A LichtFeld's default too (user's choice, after the A/B runs below): `optgs_active_only` renamed `optgs_all_rows` as in optgs.cpp, `--optgs-all-rows` for B | MCMC 25.09, IGS+ 25.26, MRNF 26.08, 170 to 172 s |
| 4a0a8be3a | Review: the external step returns nothing; deleted rows kept dead by a masked fill (no GPU sync per step); one AdamOptimizer helper for the per-row resets; stubs for the panel's optgs calls | same runs as above |

Settings A and B on v6, garden 4x 16k (A: only the Gaussians with a gradient, neighbours searched every step,
`--optgs-active-only`; B: every Gaussian, neighbours every 100 steps, LichtFeld's default). A: 3 runs, `--seed` 42, 1
and 2 (image order). B: today's runs, all seed 42, so its range is run-to-run noise only:

| Strategy | B PSNR | B wall | A PSNR | A wall | A peak VRAM |
|---|---|---|---|---|---|
| MCMC | 25.42 to 25.61 | 197 to 209 s | 24.88 to 25.22 | 171 to 172 s | 3574 to 3628 MiB |
| IGS+ | 25.59 to 26.26 | 174 to 179 s | 25.03 to 26.15 | 168 to 172 s | 3576 to 3608 MiB |
| MRNF | 26.10 to 26.22 | 184 to 190 s | 26.07 to 26.16 | 171 to 172 s | 3696 to 3744 MiB |
