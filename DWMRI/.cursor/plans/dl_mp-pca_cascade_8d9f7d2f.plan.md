---
name: DL MP-PCA cascade
overview: Add a CPU-first K=16 experiment that reuses existing Hybrid RGS arrays, applies MP-PCA in the dataset’s [0,1] domain as a second stage, and compares cascade arms against standalone MP-PCA and DL-only arms on D-Brain and Stanford.
todos:
  - id: apply-norm-helper
    content: Add utils.data.apply_normalization (fixed params) + roundtrip unit test vs invert_normalization
    status: completed
  - id: cascade-module
    content: Create paper_eval.cascade_mppca using critical snippets (Stanford full-4D; D-Brain DWI-only; save_arm contract)
    status: completed
  - id: metrics-pass
    content: Unified metrics via fixed renorm then eval protocol (+ D-Brain DTI); JSON/CSV
    status: completed
  - id: shell-driver
    content: Add experiments/rerun_k16_dl_mppca_cascade.sh with fail-fast require() checklist and env overrides
    status: completed
  - id: validate
    content: Ruff + smoke path-check against required array/norm_params files
    status: completed
isProject: false
---

# DL → MP-PCA cascade experiment

## Summary

Build a **reuse-only** experiment (no training, no default re-export) that takes existing physical-intensity Hybrid RGS arrays for **DRCNet-3D** and **Restormer-3D**, applies **DIPY MP-PCA** after re-normalizing to **[0,1] with the dataset’s `norm_params`**, and compares against **MP-PCA alone** and **DL alone** on both **D-Brain** and **Stanford**. Deliver a new `paper_eval` cascade runner plus a `rerun_k16_*` shell driver that fail-fasts if source arrays are missing.

## Decisions (resolved)

| Topic                 | Decision                                                                                | Rationale                                                                                                                     |
| --------------------- | --------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| Goal                  | Cascade DL→MP-PCA vs MP-PCA vs DL-only                                                  | Answers whether classical PCA still helps after Hybrid RGS                                                                    |
| Arms (per dataset)    | `noisy`, `mppca`, `drcnet3d`, `restormer3d`, `drcnet3d_mppca`, `restormer3d_mppca`      | Full matrix you confirmed                                                                                                     |
| Training              | None; reuse existing arrays                                                             | Already trained/exported on Lightning                                                                                         |
| Missing arrays        | Fail-fast; `RUN_EXPORT=0` by default                                                    | Avoid accidental GPU re-inference                                                                                             |
| Intensity domain      | Renorm → `mppca` → denorm with dataset `norm_params`                                    | Matches Stanford baseline path; fair vs standalone MP-PCA                                                                     |
| Stanford MP-PCA scope | Full 4D (incl. b0s)                                                                     | Same as [`export_stanford_baseline_arms.export_mppca`](experiments/../src/paper_eval/export_stanford_baseline_arms.py)        |
| D-Brain MP-PCA scope  | DWI-only PCA; preserve b0s from source arm                                              | Matches staged baseline shape in [`stage_dbrain_baseline_arrays.stage_mppca`](src/paper_eval/stage_dbrain_baseline_arrays.py) |
| Eval                  | Image metrics (full+ROI) both datasets; DTI MAE on D-Brain only; no Stanford CSD/fixels | Matches prior eval scope; fixels deferred                                                                                     |
| Package               | Extend `paper_eval`                                                                     | Baselines / array I/O already live there                                                                                      |
| J-invariance          | N/A                                                                                     | No new SSL training; post-process only                                                                                        |
| `patch_radius`        | `2` (env override)                                                                      | Same default as existing MP-PCA scripts                                                                                       |

## Out of scope

- Retraining Hybrid RGS / Restormer-2D / large models
- Stanford fixel/CSD for cascade arms
- Paper TeX updates (until metrics exist)
- Default `--skip-train` re-export (`RUN_EXPORT` left unimplemented or stubbed off)

## Architecture

```mermaid
flowchart LR
  srcArrays["Existing arrays physical"]
  renorm["Renorm with norm_params"]
  mppca["DIPY mppca"]
  denorm["Denorm"]
  save["Save cascade arm"]
  metrics["Unified metrics vs GT"]
  srcArrays --> renorm --> mppca --> denorm --> save --> metrics
  srcArrays --> metrics
```

**Source defaults** (override with env):

- Stanford: `tmp/paper_final_k16_stanford_fixels/arrays/`
- D-Brain: `tmp/paper_final_k16_dbrain_exports/arrays/`
- D-Brain `norm_params`: `tmp/paper_final_shared_npy/norm_params.npy` (and GT from `arrays/gt/` or shared npy)
- Stanford `norm_params`: `arrays/noisy/norm_params.npy` if present, else recover via `recover_stanford_norm_params` / loader

**Output tree:** `tmp/paper_final_k16_dl_mppca/`

- `arrays/<dataset>/<arm>/denoised_<arm>.npy` (symlink or copy of sources + new cascade arms)
- `metrics/<dataset>/<arm>/{metrics.json,metrics_roi.json,...}`
- `paper_tables/cascade_summary.csv`
- `runs/*.log`

## Files and packages to touch

- [`src/paper_eval/cascade_mppca.py`](src/paper_eval/cascade_mppca.py) — **create** — CLI: load physical arm → fixed-param renorm → MP-PCA → denorm → `save_arm`; then evaluate all listed arms with shared eval protocol
- [`src/utils/data.py`](src/utils/data.py) — **add** `apply_normalization(data, norm_params)` (forward map with **fixed** params; inverse of `invert_normalization`)
- [`src/paper_eval/export_denoised.py`](src/paper_eval/export_denoised.py) — **reuse** `save_arm` only (do not call `assemble_denorm_4d` for cascade; arrays are already full 4D physical)
- [`src/paper_eval/baselines/mppca_run.py`](src/paper_eval/baselines/mppca_run.py) — **reuse** metrics / DTI / eval-protocol patterns via shared imports
- [`experiments/rerun_k16_dl_mppca_cascade.sh`](experiments/rerun_k16_dl_mppca_cascade.sh) — **create** — staged driver (`RUN_STANFORD`, `RUN_DBRAIN`, `RUN_METRICS`)
- Optional tiny pytest for `apply_normalization` ↔ `invert_normalization` roundtrip

## Critical implementation code (avoid these bugs)

### Bug 1 — Never recompute min/max from the DL volume

`normalize_spatial_dimensions_with_params(data)` **recomputes** per-volume min/max from whatever array you pass. Using it on a DL-denoised physical volume changes the domain and breaks comparability with standalone MP-PCA.

**Do this instead** — add and use a fixed-param forward map (mirror of existing invert):

```python
# utils/data.py — NEW helper (pair with invert_normalization)
def apply_normalization(data_phys, norm_params):
    """Map physical intensities to [0,1] with FIXED per-volume (min,max)."""
    if data_phys.ndim != 4:
        raise ValueError(f"apply_normalization expects 4D, got ndim={data_phys.ndim}")
    if len(norm_params) != data_phys.shape[-1]:
        raise ValueError(
            f"norm_params length {len(norm_params)} != V={data_phys.shape[-1]}"
        )
    out = np.empty_like(data_phys, dtype=np.float32)
    for i, (min_val, max_val) in enumerate(norm_params):
        scale = float(max_val) - float(min_val) + 1e-6
        out[..., i] = (data_phys[..., i] - float(min_val)) / scale
    return out
```

Existing invert (reuse as-is):

```190:204:src/utils/data.py
def invert_normalization(data_01, norm_params):
    if data_01.ndim != 4:
        raise ValueError(
            f"invert_normalization expects 4D data, got ndim={data_01.ndim}"
        )
    if len(norm_params) != data_01.shape[-1]:
        raise ValueError(
            "invert_normalization requires one (min,max) pair per volume: "
            f"got {len(norm_params)} for V={data_01.shape[-1]}"
        )
    data_original = np.zeros_like(data_01, dtype=np.float32)
    for i, (min_val, max_val) in enumerate(norm_params):
        scale = float(max_val) - float(min_val) + 1e-6
        data_original[..., i] = data_01[..., i] * scale + float(min_val)
    return data_original
```

### Bug 2 — Cascade core must match dataset MP-PCA conventions

**Stanford** (full 4D, same as baseline export):

```python
# Pattern from export_stanford_baseline_arms.export_mppca
vol_01 = apply_normalization(dl_phys.astype(np.float64), norm_params)
denoised_01, sigma = mppca(vol_01, patch_radius=patch_radius, return_sigma=True)
vol_phys = invert_normalization(denoised_01.astype(np.float64), norm_params)
save_arm(out_dir, arm_out, vol_phys.astype(np.float32), affine, bvals, bvecs, nb0)
```

**D-Brain** (DWI-only PCA; keep b0s from the DL arm — matches staged baseline):

```python
# Pattern aligned with stage_dbrain_baseline_arrays.stage_mppca
nb0 = 6  # D-Brain paper crop
dwi_01 = apply_normalization(dl_phys[..., nb0:], norm_params[nb0:])
dwi_den_01, sigma = mppca(dwi_01.astype(np.float64), patch_radius=2, return_sigma=True)
dwi_phys = invert_normalization(dwi_den_01.astype(np.float64), norm_params[nb0:])
vol_phys = np.concatenate([dl_phys[..., :nb0], dwi_phys], axis=-1).astype(np.float32)
save_arm(out_dir, arm_out, vol_phys, affine, bvals, bvecs, nb0)
```

Constants for D-Brain shared crop (do not invent new shapes):

```46:48:src/paper_eval/stage_dbrain_baseline_arrays.py
TX, TY, TZ = 128, 128, 96
NB0 = 6
TAKE_VOLUMES = 66
```

### Bug 3 — Do not feed eval-protocol-rescaled arrays into MP-PCA

Hybrid exports are **physical**, captured from native recon **before** `apply_reconstruction_eval_protocol` (see `export_denoised` correctness rule 2). Cascade input = `denoised_<arm>.npy` only. Never run MP-PCA on metrics-rescaled `[0,1]` copies.

### Bug 4 — `save_arm` contract (bvals/bvecs/nb0)

Always go through `save_arm`; copy `bvals`/`bvecs`/`affine` from the source arm directory. Asserts that will fire if wiring is wrong:

```132:145:src/paper_eval/export_denoised.py
    if vol_4d.ndim != 4:
        raise ValueError(f"save_arm expects a 4D volume, got ndim={vol_4d.ndim}")
    bvals = np.asarray(bvals, dtype=np.float64)
    bvecs = np.asarray(bvecs, dtype=np.float64)
    assert bvals.shape[0] == vol_4d.shape[-1], (
        f"bvals length ({bvals.shape[0]}) must match assembled volume count "
        f"({vol_4d.shape[-1]})"
    )
    assert bvecs.shape == (vol_4d.shape[-1], 3), (
        f"bvecs shape {bvecs.shape} must be (V, 3) = ({vol_4d.shape[-1]}, 3)"
    )
    assert nb0 >= 1 and np.all(bvals[:nb0] < 50), (
        f"first nb0={nb0} volumes must be b0s (bval < 50), got {bvals[:nb0]}"
    )
```

Note: on-disk FSL `bvecs` from `save_arm` is **3×V**; when reloading for `save_arm`, transpose back to `(V, 3)`.

### Bug 5 — Metrics space must match `mppca_run`

Standalone MP-PCA metrics start from loader/`[0,1]` domain, then apply the paper eval protocol. For physical arms:

```python
pred_01 = apply_normalization(pred_phys, norm_params)
gt_01 = apply_normalization(gt_phys, norm_params)
pred_eval = apply_reconstruction_eval_protocol(
    pred_01, gt_01,
    rescale_to_01=True, rescale_mode="per_volume", clip_to_range=True,
)
# compare pred_eval vs gt_01 (ROI from gt_01, threshold=0.02)
```

Do **not** skip the fixed `apply_normalization` and only call `rescale_reconstruction_to_01` on physical intensities — that would use different dynamic ranges per arm and break ranking vs MP-PCA.

For DTI on D-Brain: compute on **physical** (or invert after eval) with `norm_params` like `mppca_run` (`invert_normalization` before `try_compute_dti_errors`).

### Bug 6 — Fail-fast path checklist (shell + Python)

Required files per dataset before cascade:

```text
{SRC}/{noisy,mppca,drcnet3d,restormer3d}/denoised_<arm>.npy
{SRC}/drcnet3d/bvals, bvecs   # copy sidecars for cascade save_arm
norm_params.npy  # Stanford: arrays/noisy/norm_params.npy
                 # D-Brain: tmp/paper_final_shared_npy/norm_params.npy
D-Brain GT: arrays/gt/denoised_gt.npy  (or shared gt + invert)
```

```bash
# shell pattern
require() { [[ -f "$1" ]] || { echo "MISSING: $1" >&2; exit 1; }; }
require "$STANFORD_ARRAYS/restormer3d/denoised_restormer3d.npy"
```

### Bug 7 — Output layout vs existing export layout

Existing exports use `arrays/<arm>/` (flat). This experiment uses `arrays/<dataset>/<arm>/` under `tmp/paper_final_k16_dl_mppca/`. Symlink/copy sources into that layout; do not write cascade arms back into the Stanford fixel or D-Brain qualitative trees.

## Implementation steps (ordered)

1. Add `apply_normalization` to [`src/utils/data.py`](src/utils/data.py) + tiny roundtrip unit test.
2. **Cascade core** in `paper_eval.cascade_mppca` using the Stanford/D-Brain snippets above; fail if required npy / `norm_params` missing.
3. **Unified metrics pass** using Bug-5 recipe; D-Brain DTI only; CSV summary.
4. **Shell driver** with env overrides + `require` checklist; stages `RUN_STANFORD` / `RUN_DBRAIN` / `RUN_METRICS`.
5. Ruff + smoke path-check on a machine that has the Lightning arrays mounted/copied.

## Validation / test plan

- [ ] Script exits non-zero with clear message when `denoised_restormer3d.npy` is absent
- [ ] Cascade arms appear under `arrays/.../drcnet3d_mppca` and `restormer3d_mppca`
- [ ] Summary CSV has all 6 arms × 2 datasets (Stanford may omit DTI columns)
- [ ] Cascade vs standalone `mppca` uses same `[0,1]` + `patch_radius=2` convention per dataset
- [ ] `ruff check src` / `ruff format src` clean for touched files

## Risks and tech-debt notes

- **Highest-severity bug:** calling `normalize_spatial_dimensions_with_params` on DL output (recomputes mins/maxes). Mitigated by mandatory `apply_normalization`.
- **Norm params source** must match the export that produced the hybrid arrays; prefer on-disk `norm_params.npy` over `recover_stanford_norm_params`.
- **D-Brain historical MP-PCA** is DWI-only in staged arrays; cascade mirrors that.
- Reloading FSL `bvecs` as `(V,3)` vs on-disk `(3,V)` is a common assert failure in `save_arm`.
- MP-PCA after DL can over-smooth — scientific risk, not an implementation bug.
- Arrays live on Lightning; fail-fast by design.

## Suggested skills for execution

- Domain rule: deep-learning / DWMRI expert context for interpreting cascade results
- After implementation: optional `dwmri-handoff` if continuing in another session
