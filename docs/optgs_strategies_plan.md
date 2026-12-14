# The optgs optimizer with MRNF and IGS+

Status: implemented. `--optimizer optgs` runs with `--strategy mcmc`, `igs+` and `mrnf`. What was done and the
results are in section 5; the change log of the later performance work is at its end.
Setting it up (the library and the model) is in [optgs_setup.md](optgs_setup.md).
The results below were measured with the paper's checkpoint, `joint`; the setup now makes `joint_resplat_v2` by
default (same architecture, trained with another sparse-view initializer).

## 1. What has to change, and where

optgs keeps state for every Gaussian, indexed by row: a latent state, and the Adam state of its input normalizer
(moments m, v and step t). Whenever a strategy adds, overwrites, removes or reorders rows, it must record the change in
the `RowMap` (`src/training/optimizer/row_map.hpp`), which the optimizer hands to optgs.cpp at its next step.

**optgs.cpp: no change.** Its row origins (since API v2) already express every operation of the PyTorch reference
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

**LichtFeld: all the work.** New `RowMap` operations, hooks in each strategy, and a few fixes in the trainer.

## 2. What MRNF and IGS+ do to rows

Both use soft deletion and the same split.

| Mutation | IGS+ | MRNF | Record as |
|---|---|---|---|
| Soft delete (row stays, marked free) | `remove` | `soft_delete_rows` (prune, retire, exchange victims, `prune_at_step`) | `clear(rows)`: `FRESH` |
| Split: the parent row is overwritten by child A; child B goes to a free slot, or is appended once free slots run out | `LAS_densify`, per chunk | `split_parents_into_children`, per chunk | parent and child B both `CHILD` of the parent (PyTorch's split) |
| Seeds with no parent (free slots, then appended) | none | `append_blob_seeds` | `seed(rows)`: `NEW` (D2) |
| Compaction (stable gather, fewer rows) | none | `compact_splats` (`enforce_max_cap`, `remove_gaussians`) | `select(survivors)`: `KEPT` (D1) |
| Opacity reset | `reset_opacity` | none | the opacity-moments flag |
| Morton reorder | `for_each_gaussian_row` | `for_each_gaussian_row` | permute the map (as MCMC, done) |
| Position noise | none | `inject_noise`, and a fused variant | once per optgs step (as MCMC, done there) |

Both strategies reset the Adam moments of a split's parent and child, which is what `CHILD` does in optgs. Neither has a
clone.

## 3. Decisions

- **D1. Compaction (MRNF).** LichtFeld's Adam zeroes every row's moments when it compacts. PyTorch optgs's prune keeps
  the survivors' state. Decided: follow PyTorch, survivors stay `KEPT`.
- **D2. Seeds with no parent (MRNF's blob seeds).** PyTorch optgs has no such operation. `FRESH` gives a zero latent
  state; `NEW` gives a random one, as a Gaussian has at scene start, but optgs.cpp requires a `NEW` row to name an
  existing source row (it takes nothing from it). Decided: `NEW`, naming row 0 (`FRESH` before the first step, when
  there is no row 0 yet).
- **D3. Order.** Decided: IGS+ first, because it needs a subset of MRNF's hooks, then MRNF.

## 4. Not supported

- Edits of the training model from the GUI or the Python API while training (delete, crop, `apply_deleted`). A
  compaction is caught by the size check and stops the run; a mask-only delete is not seen. They corrupt Adam training
  in the same way.
- Saving optgs's state in checkpoints (T3).

## 5. What was done, and results

- `RowMap` gained `grow_to`, `mark_children`, `seed`, `select` and the opacity-moments flag (`split` is `grow_to` plus
  the existing `relocate`); unit tests in `tests/test_row_map.cpp`. `IStrategy::set_row_map` replaces the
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
  and refinement is aligned to updates as above. Refinement runs at a multiple of N, before that iteration's
  step: only its own view's gradient is pending, the least the order (backward, refine, step) allows. The first
  update of a run has N - 1 views, since iterations start at 1.
- Combine Views (`--view-loss-reduction sum|mean`, `view_loss_reduction`): `sum` (default) gives the update the
  gradients of its views added up, as optgs's model was trained (each view's loss a mean over pixels, summed over
  the step's views); `mean` divides them by the views in the update. Temporal camera batches (views at one capture
  time, one iteration each) always average within the batch.
- GUI: the training panel has an Optimizer select (Adam, optgs) under Strategy; with optgs, the library and model
  (with file pickers filtered to `.so`/`.dll`/`.dylib` and `.gguf`, showing `$OPTGS_LIBRARY`/`$OPTGS_MODEL` or the
  installed files when unset) and the two step settings. They are structural: fixed once training starts.
- Choosing optgs in the panel: a dialog lists the settings it cannot run with (depth/normal loss, GUT, sparsity, the
  PPISP controller's distillation, SH degree) and changes them on confirmation; the settings it was trained for
  (regularizers off, SH interval 1, refinement aligned, no crop damping) are written into the panel, and switching back
  to Adam restores each one not edited since. The library and model chosen with Browse are remembered
  (`optgs.json` in the data folder) and filled in when optgs is chosen with them unset. The status bar shows
  "(Strategy/3DGS, optgs)".
- Setup: `scripts/setup_optgs.sh` builds optgs.cpp at a pinned commit for the machine's GPU and installs
  `liboptgs.so` and the model under `<data folder>/optgs`; with no path and no environment variable set, the loader
  uses those ([optgs_setup.md](optgs_setup.md)).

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
| 1edbc22b7 | Setup in one command: `scripts/setup_optgs.sh` builds and installs the library and the model; the loader finds them with no path set | script run in a fresh data folder (build 30 s), then MCMC 2000 iterations with no optgs path: 24.21 dB |
| 17c6bfe67 | Setup makes the model: optgs.cpp's `get_model.sh` downloads the released checkpoint from Hugging Face and converts it; no model to hand over | setup with no arguments in a fresh data folder: library built, model byte-identical to the reference (sha256 350fd87d), both load |
| 62bdaaf10 | Default model `joint_resplat_v2` (Learn2Splat trained with the released ReSplat-Base initializer); `--checkpoint joint` for the paper's | setup in a fresh data folder with each: both byte-identical to their reference GGUF (e7f825c9, 350fd87d), both load; not yet trained with (GPU reserved) |
| 429923608 | Panel: the Views per Update select writes its value (it raised AttributeError and stayed Auto) | new panel test fails before, passes after; panel and property tests 179 passed |
| f503ae7e5 | Panel: the optgs Update Every Gaussian checkbox writes its value too (same AttributeError); properties with a binding still write through it | new panel test fails before, passes after; panel and property tests 180 passed |
| 5f97cd423 | Panel: Views per Update shows the number in use (Adam 1, optgs 8) instead of an Auto entry; choosing an optimizer resets it to that optimizer's own | panel tests 181 passed (new: defaults and reset on switch, no Auto option); app built |
| 1e7e6aab7 | optgs sets the SSIM weight its model was trained with (`lambda_dssim` 0.2; MRNF's preset had 0.22) | new C++ test passes (CPU) |
| 68e452f8b | Combine Views: `--view-loss-reduction sum\|mean` and a panel select below Views per Update; sum (default) as before, mean divides by the views in the update | panel tests 182 passed; app and tests built; `--help` lists it; the C++ sum/mean test is not run yet (GPU reserved) |
| 3e8202a65 | Review: the panel's checkboxes and number selects write through the registry's `set()` (the property view's path, with its training checks); the attribute-or-set helper goes | panel tests 182 passed |

Settings A and B on v6, garden 4x 16k (A: only the Gaussians with a gradient, neighbours searched every step,
LichtFeld's default since 5fdd85508; B: every Gaussian, neighbours every 100 steps, `--optgs-all-rows`; until
5fdd85508 B was the default and A `--optgs-active-only`). Paired by `--seed` (the image order); seed 42 is the
default, where B ran several times (range):

| Strategy | Seed | A PSNR | B PSNR | B - A | A wall | B wall |
|---|---|---|---|---|---|---|
| MCMC | 42 | 25.22 | 25.42 to 25.61 | +0.2 to +0.4 | 172 s | 197 to 209 s |
| MCMC | 1 | 24.88 | 25.50 | +0.62 | 172 s | 199 s |
| MCMC | 2 | 25.07 | 25.64 | +0.57 | 171 s | 199 s |
| IGS+ | 42 | 26.15 | 25.59 to 26.26 | -0.6 to +0.1 | 168 s | 174 to 179 s |
| IGS+ | 1 | 25.23 | 25.39 | +0.16 | 171 s | 178 s |
| IGS+ | 2 | 25.03 | 25.44 | +0.41 | 172 s | 178 s |
| MRNF | 42 | 26.07 | 26.10 to 26.22 | +0.0 to +0.2 | 171 s | 184 to 190 s |
| MRNF | 1 | 26.16 | 26.14 | -0.02 | 172 s | 183 s |
| MRNF | 2 | 26.07 | 26.08 | +0.01 | 171 s | 183 s |

B is better with MCMC at every seed (about +0.6 dB at seeds 1 and 2), mostly better with IGS+, and equal with MRNF;
A is 4 to 14% faster. Peak VRAM is about the same (A 3574 to 3758, B 3612 to 3740 MiB). IGS+ varies most with the
seed (A 25.03 to 26.15).
