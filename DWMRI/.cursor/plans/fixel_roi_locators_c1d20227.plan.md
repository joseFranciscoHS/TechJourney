---
name: Fixel ROI locators
overview: Replace the large CSF-contaminated Stanford fixel ROIs with three 10×10 white-matter patches (axial CC, coronal corona radiata, sagittal gyral WM), add a noisy full-slice locator column with a red box, and regenerate `stanford_fixel_glyphs.png` without re-running CSD if peaks exist in the cloud.
todos:
  - id: sync-cloud-arrays
    content: On the cloud machine, ls-inventory arrays/CSD first; CSD-only for missing peaks (--skip-proxy). Never run the full stanford_fixel_arms.sh (it retrains).
    status: completed
  - id: scout-cli
    content: "Add scout_fixel_rois.py: 10×10 high-FA WM candidates + locator preview PNGs"
    status: completed
  - id: freeze-yaml
    content: Freeze 10×10 axial/coronal/sagittal boxes in stanford_fixel_rois.yaml after inspecting scout PNGs
    status: completed
  - id: plot-locators
    content: Extend plot_fixels.py with noisy FA locator column and GridSpec width_ratios; write paper PNG
    status: completed
  - id: caption-tests
    content: Update tex caption; add tests for roi_slice and locator rectangle coords; ruff + pytest
    status: completed
isProject: false
---

# Smaller WM fixel glyphs with noisy locators

## Summary

The current figure at [paper/Sepulveda_dwmri_restormer.tex](paper/Sepulveda_dwmri_restormer.tex) lines 763–768 was built from **placeholder ROIs** in [src/paper_eval/stanford_fixel_rois.yaml](src/paper_eval/stanford_fixel_rois.yaml) that are ~40–55 voxels on a side on the Stanford training crop (`80×106×76`). Those boxes cover most of a mid-slice and therefore include ventricles/CSF (“water”). Glyphs are already drawn for the noisy arm, but a 10×10 crop cannot show anatomy.

**Change:** freeze three **10×10 WM** ROIs (one axial, one coronal, one sagittal), draw a **noisy full-slice locator + red box** as the first column, then the eight arm glyph crops. Reuse existing CSD peaks; do not retrain or re-fit CSD unless peaks are missing.

A new agent can execute from this plan alone if they read **Cloud agent pitfalls** before touching data or running shell scripts.

## Decisions (resolved)

- **Goal:** paper-figure revision only (ROI scout + plot + caption). Out of scope: retraining, CSD protocol changes, proxy-metric recompute (proxies in `csd_fixels.py` use the full mask, not this YAML), MDS2S, full-FOV recon.
- **DIPY CSD reconstruction:** already the [DIPY 1.12 CSD tutorial](https://docs.dipy.org/1.12.0/examples_built/reconstruction/reconst_csd.html) in [`src/paper_eval/csd_fixels.py`](src/paper_eval/csd_fixels.py): `auto_response_ssst` (`roi_radii=10`, `fa_thr=0.7`) → `ConstrainedSphericalDeconvModel` → `peaks_from_model`. Intentional deltas vs the tutorial: `relative_peak_threshold=0.2` and `npeaks=3` (LNNN-matched; tutorial uses 0.5), SH order 8, fit on the Stanford **training crop** not native FOV. Do **not** re-fit CSD for this figure change.
- **Visualization (user-confirmed):** keep matplotlib 2D in-plane glyphs in [`src/paper_eval/plot_fixels.py`](src/paper_eval/plot_fixels.py). Do **not** switch to `dipy.viz.actor.peak_slicer` / `odf_slicer` (FURY). The tutorial’s small Stanford crop (`data[20:50, 55:85, 38:39]`, 30×30×1) is the right *size* idea; we still freeze our own 10×10 WM boxes in crop coordinates.
- **Layout (user-confirmed):** 3 rows × 9 columns = locator | noisy | MP-PCA | P2S | DRCNet-Hybrid-RGS | Restormer-Hybrid-RGS | Restormer3D-large | Res-CNN-2D | Restormer-2D.
- **ROIs:** `callosal_crossing` axial 10×10; `corona_radiata_crossing` coronal 10×10; `gyral_blade` sagittal 10×10. CSF excluded via high-FA / low-b0 heuristics during scout.
- **Locator:** noisy **FA** (fallback: noisy CSD GFA) of the **full slice** at `roi.index`, red rectangle on `bbox`. Glyph backgrounds stay per-arm GFA as today.
- **Package:** extend [`src/paper_eval/`](src/paper_eval/) only.
- **Training / J-invariance:** N/A — visualization of existing Stanford CSD outputs.
- **Data inventory is machine-specific.** Laptop check 2026-08-17 (Cursor Glob **misses** `.npy`/`.nii.gz`; always `ls -lah`): volumes for `noisy`, `mppca`, `drcnet3d`, `restormer3d`; CSD peaks only for `mppca`; missing volumes `p2s`, `res_cnn_2d`, `restormer2d`, `restormer3d_large`. **On Lightning, re-inventory first** under `$PWD/tmp/paper_final_k16_stanford_fixels/` — the missing files may already be there. Study root default in [experiments/rerun_k16_stanford_fixel_arms.sh](experiments/rerun_k16_stanford_fixel_arms.sh) is `/teamspace/studios/this_studio/TechJourney/DWMRI`.

## Cloud agent pitfalls (read before coding)

Do not treat the laptop inventory as the cloud inventory. First command: `ls -lah tmp/paper_final_k16_stanford_fixels/arrays/*/ denoised_* tmp/paper_final_k16_stanford_fixels/csd/*/` (Glob/rg often skip these binaries).

**Do not run** `bash experiments/rerun_k16_stanford_fixel_arms.sh` with default flags. Defaults set `RUN_TRAIN_2D=1` and `RUN_TRAIN_LARGE=1` and will retrain Stanford 2D/large arms. This task is figure-only. If CSD peaks are missing for arms that already have `denoised_*.npy`, run only:

```bash
cd src
python -m paper_eval.csd_fixels --study-root ../tmp/paper_final_k16_stanford_fixels --arms <missing_arms> --skip-proxy
```

Never change `DEFAULT_REL_PEAK_THRESHOLD` (0.2) or `npeaks` (3). Do not switch plotting to `dipy.viz.actor.peak_slicer`.

**Wrong FOV is the #1 anatomy mistake.** YAML coordinates are in the **training crop** (`take_x=80, take_y=106, take_z=76` in Stanford `config.yaml`), not native Stanford HARDI. Do **not** paste the DIPY tutorial slice `data[20:50, 55:85, 38:39]` into `stanford_fixel_rois.yaml`.

**Do not ship the current YAML as-is.** [src/paper_eval/stanford_fixel_rois.yaml](src/paper_eval/stanford_fixel_rois.yaml) is still marked PLACEHOLDER; boxes are ~40–55 voxels and include CSF. That is why the tutor saw “water”. New boxes must be `bbox` hi−lo = 10 on each in-plane axis.

**The CSD `mask.npy` is not a WM mask.** `csd_fixels.py` builds it as `b0 > 0.05 * max(b0)`, which keeps ventricles. Using it as the scout “inside brain” constraint will again pick CSF. Scout on **FA** (high FA ≳ 0.4, reject FA ≲ 0.2 / very bright b0). Inspect `scout_*.png` before freezing YAML; if the red box is dark on FA, it is still water — nudge, do not enlarge.

**Locator rectangle must match glyph indexing.** [plot_fixels.py](src/paper_eval/plot_fixels.py) does `imshow(background_2d.T, origin="lower")` with `bbox` applied to `_other_axes(axis)` in ascending axis order (`axis=2` axial → bbox is `[x-range, y-range]`). A matplotlib `Rectangle` that ignores `.T` will box the wrong tissue.

`load_csd_outputs` reads **`peaks_dirs.npy`** (not `peak_dirs.npy`). `load_arm_volume` currently requires `denoised_<arm>.npy`; if the cloud only has `.nii.gz`, add the same npy-or-nii fallback as [plot_stanford_stage1.py](src/paper_eval/plot_stanford_stage1.py) rather than re-exporting.

Do not recompute `proxy/` metrics, do not add new Markdown guides, do not commit unless the user asks. Caption language stays qualitative (no fixel GT; no “improved microstructure”). Arm column order must stay: noisy, mppca, p2s, drcnet3d, restormer3d, restormer3d_large, res_cnn_2d, restormer2d (matches the tex caption labels). If any CSD arm is still missing after inventory, **do not** overwrite `paper/figures/stanford_fixel_glyphs.png` with a partial grid.

## Figure geometry

```mermaid
flowchart LR
  Cloud[Cloud arrays plus CSD peaks] --> Scout[Scout 10x10 WM boxes]
  Scout --> YAML[Freeze stanford_fixel_rois.yaml]
  YAML --> Plot[plot_fixels locator plus glyphs]
  Plot --> PNG[paper/figures/stanford_fixel_glyphs.png]
  PNG --> Tex[Update figure caption]
```

Each row: full noisy FA slice with box, then 10×10 glyphs for all arms. Use `GridSpec` `width_ratios` so the locator column is ~2× wider than a glyph cell (full slices are 80×106 / 80×76 / 106×76; glyphs are 10×10). Keep `imshow(..., origin="lower")` and the existing `background.T` convention so the box matches `roi_slice`.

## Files and packages to touch

- [src/paper_eval/plot_fixels.py](src/paper_eval/plot_fixels.py) — **modify**: `full_slice()` helper; locator panel (FA/GFA + `Rectangle`); `plot_fixel_figure` first column; slightly thicker glyph lines for 10×10; CLI `--locator-vol` optional.
- [src/paper_eval/stanford_fixel_rois.yaml](src/paper_eval/stanford_fixel_rois.yaml) — **modify**: freeze 10×10 boxes after scout; drop PLACEHOLDER status; copy to `tmp/paper_final_k16_stanford_fixels/rois/`.
- **Create** `src/paper_eval/scout_fixel_rois.py` — CPU scout: load noisy volume + DTI FA (same path as [plot_stanford_stage1.py](src/paper_eval/plot_stanford_stage1.py)) or GFA; for each named ROI/axis search 10×10 windows that (1) lie inside the brain mask, (2) have high mean FA (e.g. FA≳0.4), (3) have few CSF-like voxels (FA≲0.2 or very high b0); write `tmp/.../figures/scout_<roi>.png` (locator preview) and print candidate YAML. Mark the FA/CSF thresholds with `# TODO: tech debt — …` because they are heuristic.
- [experiments/rerun_k16_stanford_fixel_arms.sh](experiments/rerun_k16_stanford_fixel_arms.sh) — **modify** `RUN_FIGURE` stage only (copy updated YAML, call `plot_fixels`); do not change train/CSD stages.
- [paper/Sepulveda_dwmri_restormer.tex](paper/Sepulveda_dwmri_restormer.tex) — **modify** caption for Fig. `fig:stanford_fixels`: 10×10 WM patches, three views, noisy locator boxes, training-crop FOV, no GT.
- **Create** `tests/test_plot_fixels.py` — `roi_slice` 10×10 shape; locator rectangle coords vs bbox under the `imshow.T` / `origin=lower` convention.

## Implementation steps (ordered)

1. **Inventory on this machine** with `ls` (not Glob). If the four missing volumes and seven missing CSD dirs are already on Lightning, skip any copy. If peaks are still missing for arms that have volumes, CSD-only as above (`--skip-proxy`). Scout can start as soon as `arrays/noisy/denoised_noisy.npy` exists.
2. **Scout CLI** → three locator preview PNGs. Prefer windows in: mid-axial CC / crossing; mid-coronal corona radiata; sagittal gyral WM (peripheral high-FA, not ventricle).
3. **Human freeze:** inspect scout PNGs; write exact `axis` / `index` / `bbox` (hi-lo = 10) into `stanford_fixel_rois.yaml`. If a candidate still looks like CSF or empty glyphs, nudge the window — do not enlarge back to 40+.
4. **Plot:** extend `plot_fixels.py`; regenerate `tmp/.../figures/fixel_glyphs.png` and copy to `paper/figures/stanford_fixel_glyphs.png`.
5. **Caption** in the tex file (methods text can stay; this figure is qualitative only).
6. **Ruff + pytest** on touched Python.

## Validation / test plan

- Scout PNGs show WM (bright FA) inside the red box, not ventricle.
- Glyph PNG is 3×9, locator column readable, 10×10 glyphs not clipped.
- All eight arms present; skip/warn if one CSD dir is still missing.
- `ruff check` / `ruff format` on `src/paper_eval` and new test.
- Caption matches the new geometry.

## Risks and tech-debt notes

- Exact voxel indices cannot be frozen until noisy DWI (or GFA/FA) is on the machine running scout.
- FA/CSF thresholds are unvalidated heuristics — one tech-debt comment at the scout constants.
- Crop FOV may clip an ideal gyral blade; stay in the training crop (same constraint as the original fixel plan).
- Locator FA vs glyph GFA are different contrasts; caption should say the locator is noisy FA (anatomy) and glyphs are CSD peaks on GFA.

## Suggested skills for execution

- Domain: `.cursor/rules/dl-expert.mdc`
- J-invariance reviewer: N/A (no training / masking change)
- Do not invoke `dwmri-implementation-planning` again unless the user changes scope; decisions above are frozen.
