---
name: Tier 0b Lightning readiness
overview: "Close the four local blockers (supervised rows with clean targets, Plain-CNN-2D export, equal 192 inference passes, batch generator) so Tier 0b part B runs in Lightning in resumable waves. The waves are: smoke, inference of 24 hybrid rows plus MD-S2S, retraining of FiLM, supervised and any missing MD-S2S sigma, and CPU post-processing. Every step has pytest tests and proposed code."
todos:
  - id: supervised-clean-target
    content: "Paso 1: supervised con target limpio (validate_supervised_settings, dataset DRCNet/Restormer, _training_sample_kwargs, llamadas en los 4 runners, manifest mask_p=0 con 192x1). Tests: tests/test_supervised_targets.py"
    status: completed
  - id: plain2d-export
    content: "Paso 2: maybe_export_denoised en drcnet_hybrid_rgs/run2d_hybrid.py antes de las metricas. Tests: test_hybrid_runners_export_before_metrics, test_hybrid_runners_validate_supervised"
    status: completed
  - id: manifest-192-passes
    content: "Paso 3: manifest con 192 pases (secuencial/spatial con pred_chunk_size=12, angular, 2D n_preds=12), job restormer_dbrain_3d_large2M_k16, script 2D con n_preds=12, test_run_paths checked==24. Tests: tests/test_inference_passes.py"
    status: completed
  - id: batch-generator
    content: "Paso 4: src/paper_eval/tier0b_batch.py (olas smoke/infer/retrain/promote, MD-S2S, guardas de pases/rutas/checkpoints). Tests: tests/test_tier0b_batch.py"
    status: completed
  - id: edge-report
    content: "Paso 5: src/paper_eval/sequential_edge_report.py (borde 0..K-2 vs interior, retrain_edge). Tests: tests/test_sequential_edge_report.py"
    status: completed
  - id: lightning-script
    content: "Paso 6: experiments/tier0b_lightning.sh con STAGE=preflight|smoke|infer|retrain|post (post con --rows y --root .). Tests: tests/test_tier0b_script.py"
    status: completed
  - id: inventory-unblock
    content: "Paso 7: quitar los blocked_by resueltos en dbrain_dti_rows.yaml y extender RESOLVED_BLOCKERS. Test: test_inventory_has_no_resolved_blockers"
    status: completed
  - id: validate-push
    content: "LOCAL (sin experimentos): ruff check/format + pytest -q completos; dry-run del generador (24 filas, 192 pases, no ejecuta nada); commit + push main"
    status: completed
  - id: lightning-run
    content: "LIGHTNING, mismo studio: pull; con GPU preflight, smoke, infer y retrain; con CPU post; traer tmp/tier0b (CSV/JSON/logs); checkpoint de la bitacora y voltear status del inventario"
    status: pending
isProject: false
---

# Tier 0b parte B: dejar la tanda de Lightning lista y correrla

## Veredicto

**Todavía no estamos listos.** `main` está limpio y sincronizado con `origin/main`, pero hay cuatro bloqueos locales:

1. Las filas "supervised" siguen entrenando contra el target ruidoso.
2. Plain-CNN-2D no exporta su array.
3. Los pases de inferencia no están igualados entre filas.
4. No existe un runner que arme los comandos `--skip-train` por fila.

Los pasos 1 a 7 son locales (unas horas). Después, la tanda está lista.

## Dónde corre cada cosa

- **Laptop local (sin GPU): solo código y tests.**
  - Editar el código, el manifest, el inventario y el `.sh`.
  - Correr `ruff` y `pytest` con fixtures sintéticas (segundos).
  - Correr el generador en `--dry-run --no-require-checkpoints`: imprime los comandos y no ejecuta nada.
  - Hacer commit y push.
  - Ningún experimento corre aquí. Los checkpoints del paper solo existen en Lightning (en local solo hay pilotos en `tmp/paper_pilot`), y los arrays nuevos pesan unos 700 MB por fila.
  - Opcional: el test real opt-in (`DWMRI_REAL_DATA=1`), porque `dbrain/` está en local.
- **Lightning con GPU (T4, o L4 para Restormer-large):** `preflight`, `smoke`, `infer` y `retrain`.
- **Lightning con CPU, mismo studio:** `post`.
  - Lee los arrays del disco del studio, así que tiene que ser el mismo studio.
  - Antes de `post` se cambia el hardware a CPU (verificar que el cambio conserva el disco).
  - Solo procesa las filas de la tanda (`--rows`) y escribe en `tmp/tier0b/`. Las filas que ya están listas (MP-PCA, P2S y el input ruidoso) se recalcularon en local y sus archivos no existen en Lightning.
- **MD-S2S** va en la ola `infer`; acepta `--device cpu` si se quiere mover.
- **De vuelta a local** solo vienen CSV, JSON y logs. La tabla final es la unión de `tmp/dti_v2/` (6 filas listas en local) y `tmp/tier0b/dti_v2/` (filas de la tanda).

## 1. Objetivo y alcance

- **Ítem:** Tier 0b parte B de [experiments/tesis_cierre_progreso.md](experiments/tesis_cierre_progreso.md). Cubre:
  - las 29 filas `pending_*` de [experiments/dbrain_dti_rows.yaml](experiments/dbrain_dti_rows.yaml);
  - MD-S2S en las cuatro σ;
  - la decisión sobre el borde secuencial.
- **Entra:**
  - el arreglo de "supervised";
  - la exportación de Plain-CNN-2D;
  - el protocolo de 192 pases;
  - el generador de la tanda;
  - el reporte del borde;
  - el script de etapas;
  - la ejecución en Lightning.
- **Queda fuera:**
  - el `.tex`, que espera todos los números v2;
  - la tabla de barrido de K de Stanford (en rescale) y el schedule progresivo en 2D, que son Tier 1 o caveat del texto;
  - las figuras cualitativas;
  - el `run_stanford_fewvol.py`, que no alimenta tablas de D-Brain;
  - Tier 1 y Tier 2.

## 2. Diagnóstico (código real)

- **Supervised.** `src/drcnet_hybrid_rgs/fit.py:163` y `src/restormer_hybrid_rgs/fit.py:131` hacen MSE contra `noisy_target_volume`. El dataset solo usa `clean_data` para filtrar parches (DRCNet `data.py:180-232`, Restormer `data.py:167-206`), y su target es `window[tc:tc+1]`, que es ruidoso (DRCNet `data.py:342-346`, Restormer `data.py:280-284`).
- **Plain-CNN-2D.** `src/drcnet_hybrid_rgs/run2d_hybrid.py:294-302` calcula métricas sin `maybe_export_denoised`. En cambio, `restormer_hybrid_rgs/run2d_hybrid.py:381` sí exporta.
- **Pases por volumen** en [experiments/paper_manifest_final.yaml](experiments/paper_manifest_final.yaml):
  - RGS: 16×12 = 192.
  - Res-CNN-2D y Restormer-2D: 16×5 = 80 (`:883`, `:927`).
  - Secuencial: 12. Angular: 16. Spatial: 12.
- **Memoria.** `pred_chunk_size` toma por defecto `n_preds` (DRCNet `reconstruction.py:97-98`, Restormer `reconstruction.py:80` y `:290`). Con `n_preds=192` sin chunk, la GPU recibiría 192 volúmenes completos en un solo batch.
- **Rutas.** `apply_output_root` (`utils/experiment_runtime.py:53`) reubica checkpoints, métricas e imágenes. Usar la `output_root` vieja sobrescribiría los `metrics.json` viejos.
- **Restormer-large** no tiene job en el manifest. `tests/test_run_paths.py:166-190` lo trata como caso especial (23 filas).
- **MD-S2S.** Su `checkpoint_dir` es `mds2s/checkpoints/dbrain`, relativo a `src/`. Las σ 0.05 y 0.10 están en `tmp/paper_final_k16_out/mds2s/`; las σ 0.15 y 0.20 probablemente están en `src/mds2s/checkpoints/dbrain` en Lightning. El export escribe `denoised_mds2s.npy` y `denoised_mds2s_native_xyzv.npy` (`mds2s/evaluation.py:12,97`).
- **Ya está bien:**
  - FiLM usa la gtab decodificada (`drcnet_hybrid_rgs/run.py:491`).
  - `test_batch_rows_derive_lightning_checkpoint` valida 23 rutas.
  - El colector recorre `metrics.json` por ruta.
- **Costo medido (T4):**
  - DRCNet 3D: 35 min por fila.
  - Restormer 3D: 2.1 h por fila.
  - Restormer-large: 6 h en L4.
  - Total de la inferencia: unas 32 GPU-h.

## 3. Decisiones

**Resueltas:**

- **Supervised = referencia supervisada clásica** (elegida por el usuario): target visible y limpio, MSE en todo el volumen, e inferencia con `mask_p=0.0`, `n_context_samples=192` y `n_preds=1`.
- **192 pases por volumen en toda fila híbrida.** Se fija en el manifest. Si `n_preds` pasa de 12, se fija también `pred_chunk_size=12`.
- **La tanda usa `--checkpoint` explícito** (el del inventario), una `--output-root` nueva por fila (`<out>/rows/<id>`) y el id de la fila como `--job-id`.
- **El generador emite un manifest para `experiments/driver.py`**, con `append_registry_flags: false` y `cwd` absoluto a `src/`.
- **`post` corre en Lightning con CPU**, solo sobre las filas de la tanda.
- **Orden:** smoke, infer, retrain, post. `post` se puede correr también entre `infer` y `retrain`.
- **MD-S2S:** se re-infiere con los checkpoints que existan; las σ sin checkpoint pasan a retrain.

**Diferidas:**

- Re-entrenar el borde secuencial (depende del paso 5).
- La variante MC-dropout de MD-S2S.
- El secuencial con `N_p=12`.
- El `.tex` y voltear `status` en el inventario canónico.

```mermaid
flowchart TD
  localFix["Local: pasos 1-7 + pytest"] --> push["commit + push main"]
  push --> pull["Lightning: git pull + uv sync"]
  pull --> preflight["GPU: STAGE=preflight"]
  preflight --> smoke["GPU: STAGE=smoke, 3 filas, 1 pase"]
  smoke --> infer["GPU: STAGE=infer, 24 hibridas + MD-S2S"]
  infer --> retrain["GPU: STAGE=retrain, FiLM x2, supervised x2, MD-S2S faltante"]
  retrain --> post["CPU: STAGE=post, solo filas de la tanda"]
  post --> edgeCheck{"Borde secuencial mueve la conclusion?"}
  edgeCheck -->|si| edgeRetrain["Re-entrenar secuencial clamped"]
  post --> back["Traer tmp/tier0b + bitacora"]
```

## 4. Pasos de corrección (con código propuesto)

Los números de línea son del commit actual (`9087da4`). En el manifest se edita por `id` y de abajo hacia arriba, para que las inserciones no corran las líneas.

### Paso 1. Supervised con target limpio

**1a. Validador compartido.** En [src/utils/experiment_runtime.py](src/utils/experiment_runtime.py), debajo de `apply_output_root`:

```python
def validate_supervised_settings(settings, dataset: str, *, supports_clean_target: bool) -> bool:
    """Supervised rows train on the clean phantom target with the target channel visible."""
    if not bool(getattr(settings.train, "supervised", False)):
        return False
    if not supports_clean_target:
        raise ValueError("supervised_not_supported_by_runner")
    if dataset != "dbrain":
        raise ValueError(f"supervised_requires_clean_reference dataset={dataset!r}")
    objective = str(getattr(settings.train, "objective_mode", "hybrid")).lower()
    if objective != "hybrid":
        raise ValueError(f"supervised_requires_hybrid_objective objective_mode={objective!r}")
    mask_p = float(settings.reconstruct.mask_p)
    if mask_p != 0.0:
        raise ValueError(f"supervised_requires_unmasked_inference reconstruct.mask_p={mask_p}")
    return True
```

**1b. Dataset DRCNet** ([src/drcnet_hybrid_rgs/data.py](src/drcnet_hybrid_rgs/data.py)).

Firma (`:117-133`): se agrega al final, después de `bvals`, para no romper llamadas posicionales:

```python
        bvals: Optional[np.ndarray] = None,
        supervised: bool = False,
    ):
```

Después del bloque `clean_data_transposed` (`:180-183`):

```python
        self.supervised = bool(supervised)
        self.clean_transposed = None
        if self.supervised:
            if clean_data is None or clean_data.shape != data.shape:
                raise ValueError(
                    f"supervised_requires_clean_data noisy={data.shape} "
                    f"clean={None if clean_data is None else clean_data.shape}"
                )
            if shell_sampling_mode not in {"rgs", "sequential"} or self.objective_mode != "hybrid":
                raise ValueError(
                    f"supervised_requires_hybrid mode={shell_sampling_mode} "
                    f"objective={self.objective_mode}"
                )
            self.clean_transposed = clean_data_transposed  # (V, X, Y, Z), same order as data_transposed
```

En `__getitem__` se reemplaza la rama `:342-346`. `indices[tc]` es el volumen global del canal target, tanto en RGS como en secuencial:

```python
        elif self.shell_sampling_mode in {"rgs", "sequential"}:
            tc = self.target_channel
            if self.supervised:
                g = int(indices[tc])
                mask = torch.ones_like(mask)
                noisy_target_volume = torch.from_numpy(
                    self.clean_transposed[g : g + 1, x : x + px, y : y + py, z : z + pz].copy()
                ).float()
            else:
                volume_masked = x_masked[tc] * mask.squeeze(0)
                x_masked[tc] = volume_masked
                noisy_target_volume = window[tc : tc + 1]
```

**1c. Dataset Restormer** ([src/restormer_hybrid_rgs/data.py](src/restormer_hybrid_rgs/data.py)). Es el mismo cambio, en tres puntos:

- la firma (`:131`);
- el bloque de validación después de `:167-170`, sin la condición de `objective_mode` (este dataset no la tiene);
- la rama `:280-284`.

**1d. Kwargs del dataset.** En `_training_sample_kwargs` de [src/drcnet_hybrid_rgs/run.py](src/drcnet_hybrid_rgs/run.py) (`:169-172`) y de [src/restormer_hybrid_rgs/run.py](src/restormer_hybrid_rgs/run.py) (`:139-142`):

```python
def _training_sample_kwargs(settings):
    kw = _dataset_kwargs(settings)
    kw["sample_rng_seed"] = int(getattr(settings.train, "seed", 42))
    kw["supervised"] = bool(getattr(settings.train, "supervised", False))
    return kw
```

Las dos rutas de entrenamiento (`fit_progressive` y la estándar) ya pasan `clean_data=original_data` y `**_training_sample_kwargs(settings)`. Hay que verificar que ningún `TrainingDataSet(` de los runners 3D construya el dataset sin `_training_sample_kwargs`.

**1e. Llamada en los cuatro runners.** Se agrega `validate_supervised_settings` al bloque `from utils.experiment_runtime import (...)` de cada archivo y se llama así:

- `drcnet_hybrid_rgs/run.py`, después de `:412` (`objective_mode = _validate_objective_settings(settings)`):
  `validate_supervised_settings(settings, dataset, supports_clean_target=True)`
- `restormer_hybrid_rgs/run.py`, después de `:379` (`apply_output_root(...)`):
  `validate_supervised_settings(settings, dataset, supports_clean_target=True)`
- `drcnet_hybrid_rgs/run2d_hybrid.py`, después de `:128`:
  `validate_supervised_settings(settings, "dbrain", supports_clean_target=False)`
- `restormer_hybrid_rgs/run2d_hybrid.py`, después de `:174`:
  `validate_supervised_settings(settings, dataset, supports_clean_target=False)`

`fit.py` no cambia: su rama `supervised_mode` ya calcula la MSE completa, y ahora recibe el target limpio.

**1f. Manifest.** En los jobs `drcnet_dbrain_supervised_upperbound_final` (`:452-495`) y `restormer_dbrain_supervised_upperbound_final` (`:496-539`), se agrega después de `compute_dti=true` (sangría de 2 espacios):

```yaml
- --set
- dbrain.reconstruct.mask_p=0.0
- --set
- dbrain.reconstruct.n_context_samples=192
- --set
- dbrain.reconstruct.n_preds=1
```

**No olvidar:**

- `train.mask_p` se queda en 0.3. Así la ruta del checkpoint no gana `_var_maskp`; el dataset ignora la máscara en modo supervisado.
- El retrain va a una raíz nueva. `ensure_training_dir` rechaza los pesos viejos (no tienen fingerprint).

**Hecho cuando:** `tests/test_supervised_targets.py` pasa y los dos jobs supervised pasan el validador con 192 pases.

### Paso 2. Plain-CNN-2D exporta su array

En [src/drcnet_hybrid_rgs/run2d_hybrid.py](src/drcnet_hybrid_rgs/run2d_hybrid.py), agregar el import junto a `:26`:

```python
from paper_eval.export_denoised import maybe_export_denoised
```

Insertar entre `:294` (`recon_xyzv_native = recon_xyzv`) y `:295` (`roi_thr = ...`):

```python
        # Export before metrics so a metric failure cannot drop a finished inference.
        maybe_export_denoised(
            settings,
            "dbrain",
            args.job_id or "plain_cnn_2d",
            recon_xyzv_native,
            original_xyzv_b0,
            data_loader,
            take_volumes,
        )
```

`original_xyzv_b0` (b0 de la GT limpia), `data_loader` y `take_volumes` ya existen en ese scope (`:146-151`). El arm queda en `<denoised_out_dir>/<job_id>/denoised_<job_id>.npy`.

**Hecho cuando:** la guarda AST confirma que `maybe_export_denoised(` aparece antes de `evaluate_image_canonical(` en los cuatro runners.

### Paso 3. Protocolo de 192 pases en el manifest

Ediciones por `id`, de abajo hacia arriba.

**Nuevo job, después de `restormer_dbrain_restormer2d_rgs_k16_ablation`** (antes de `- id: drcnet_dbrain_k5_ablation`, `:940`). Es igual a `rerun_k16_restormer3d_large.sh`:

```yaml
- id: restormer_dbrain_3d_large2M_k16
  recipe: capacity_scaling_3d
  cwd: null
  command:
    - python
    - -m
    - restormer_hybrid_rgs.run
    - --dataset
    - dbrain
    - --regime
    - self_supervised
    - --no-wandb
    - --set
    - dbrain.train.seed=91021
    - --set
    - dbrain.train.reproducible=true
    - --set
    - dbrain.train.subset_fraction=0.6
    - --set
    - dbrain.data.shell_sampling_mode=rgs
    - --set
    - dbrain.data.num_input_volumes=16
    - --set
    - dbrain.data.shell_gradient_volumes=60
    - --set
    - dbrain.data.target_channel=15
    - --set
    - dbrain.reconstruct.mask_p=0.3
    - --set
    - dbrain.reconstruct.n_preds=12
    - --set
    - dbrain.reconstruct.n_context_samples=16
    - --set
    - dbrain.reconstruct.metrics_roi_threshold=0.02
    - --set
    - dbrain.reconstruct.compute_dti=true
    - --set
    - dbrain.model.dim=24
    - --set
    - "dbrain.model.num_blocks=[2,4,10]"
    - --set
    - "dbrain.model.heads=[1,2,4]"
    - --set
    - dbrain.model.ffn_expansion_factor=2.66
    - --set
    - dbrain.model.num_refinement_blocks=4
    - --set
    - 'dbrain.train.progressive.stages=[{"patch_size":32,"batch_size":24,"epochs":120,"step":8},{"patch_size":24,"batch_size":24,"epochs":120,"step":6},{"patch_size":16,"batch_size":64,"epochs":120,"step":4}]'
```

**Jobs 2D** (sangría de 6 espacios):

- `restormer_dbrain_restormer2d_rgs_k16_ablation`: `:927` pasa de `n_preds=5` a `n_preds=12`. Después de `:939` se agrega:

```yaml
- --set
- dbrain.reconstruct.slice_chunk_size=8
```

- `restormer_dbrain_2d_rgs_k16_ablation`: `:883` pasa de `n_preds=5` a `n_preds=12`.

**Jobs secuenciales y spatial-only** (sangría de 2 espacios). En `restormer_dbrain_seq_k16_ablation` (después de `:773`), `drcnet_dbrain_seq_k16_ablation` (después de `:701`) y `drcnet_dbrain_spatial_only_ablation` (después de `:161`):

```yaml
- --set
- dbrain.reconstruct.n_preds=192
- --set
- dbrain.reconstruct.pred_chunk_size=12
```

**Angular-only:** en `drcnet_dbrain_angular_only_k16_ablation`, después de `:117`. El batch ya es 1 por contexto, así que no necesita chunk:

```yaml
- --set
- dbrain.reconstruct.n_context_samples=192
```

**Script 2D.** En [experiments/rerun_k16_restormer2d_ablation.sh](experiments/rerun_k16_restormer2d_ablation.sh), cambiar `:40` y `:68` de `n_preds=5` a `n_preds=12`.

**Test existente.** En [tests/test_run_paths.py](tests/test_run_paths.py) `:166-190`, quitar la rama `if job is None:` y sustituirla por `assert job is not None, row["id"]`. Cambiar `checked == 23` por `checked == 24`. `mds2s_s010` sigue saltándose porque su módulo no está en `RUNNERS`.

**No olvidar:**

- Ningún `--set` de este paso toca `train.*`, `data.*` ni `model.*` en los jobs existentes, así que las rutas de checkpoint no cambian.
- Las únicas claves de modelo están en el job nuevo de Restormer-large, y son las mismas del script con el que se entrenó.

**Hecho cuando:** `tests/test_inference_passes.py` y `tests/test_run_paths.py` pasan.

### Paso 4. Generador de la tanda: [src/paper_eval/tier0b_batch.py](src/paper_eval/tier0b_batch.py)

Módulo nuevo, completo:

```python
"""Tier 0b Lightning batch: driver manifests for the pending D-Brain rows.

Waves (each writes <out-root>/driver_manifest.yaml for experiments/driver.py):
  smoke    3 rows, 1 forward pass per volume; checks export, b0 assembly, registry
  infer    pending_lightning hybrid rows (--skip-train, inventory checkpoint) + MD-S2S
  retrain  pending_retrain rows into a fresh output root + MD-S2S sigmas without checkpoint
  promote  copies of both inventories with rows whose arrays exist marked ready

Usage (from DWMRI/):
  python -m paper_eval.tier0b_batch --wave infer --data-root . --out-root tmp/tier0b/infer
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import yaml

from mds2s.evaluation import NATIVE_NPY
from paper_eval.dbrain_dti_rows import load_inventory
from paper_eval.dbrain_image_rows import validate_image_inventory
from utils.experiment_runtime import apply_overrides
from utils.utils import load_config

INVENTORY = Path("experiments/dbrain_dti_rows.yaml")
IMAGE_INVENTORY = Path("experiments/dbrain_image_rows.yaml")
MANIFEST = Path("experiments/paper_manifest_final.yaml")
HYBRID_MODULES = frozenset({
    "drcnet_hybrid_rgs.run",
    "restormer_hybrid_rgs.run",
    "drcnet_hybrid_rgs.run2d_hybrid",
    "restormer_hybrid_rgs.run2d_hybrid",
})
EXPECTED_PASSES = 192
BEST = "best_loss_checkpoint.pth"
FORBIDDEN = ("--skip-train", "--checkpoint", "--output-root", "--resume",
             "--registry-path", "--exp-id", "--job-id")
SMOKE_ROWS = ("drcnet_rgs_k16_s010", "restormer_rgs_k16_s010", "plain_cnn_2d_k16")
SMOKE_SETS = ("dbrain.reconstruct.n_preds=1", "dbrain.reconstruct.n_context_samples=1")
NOISE_SEED = 91021
MDS2S_SIGMAS = (0.05, 0.1, 0.15, 0.2)
MDS2S_TRAIN_JOB = {
    0.05: "mds2s_dbrain_sigma_050_final",
    0.1: "mds2s_dbrain_sigma_100_final",
    0.15: "mds2s_dbrain_sigma_150_final",
    0.2: "mds2s_dbrain_sigma_200_final",
}
# TODO: tech debt — sigma 0.15/0.20 checkpoint location on Lightning is unverified; preflight lists them with find.
MDS2S_CKPT_ROOTS = ("tmp/paper_final_k16_out/mds2s/checkpoints/dbrain", "src/mds2s/checkpoints/dbrain")


def load_manifest_jobs(path: Path) -> Dict[str, dict]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    jobs = loaded["jobs"] if isinstance(loaded, dict) else loaded
    return {job["id"]: job for job in jobs}


def module_of(cmd: Sequence[str]) -> str:
    cmd = [str(tok) for tok in cmd]
    return cmd[cmd.index("-m") + 1]


def set_items(cmd: Sequence[str]) -> List[str]:
    cmd = [str(tok) for tok in cmd]
    return [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--set"]


def effective_settings(cmd: Sequence[str], src_root: Path):
    """Config the runner will see: package config.yaml plus every --set, in order."""
    cfg = load_config(str(src_root / module_of(cmd).split(".")[0] / "config.yaml"))
    apply_overrides(cfg, set_items(cmd))
    return cfg.dbrain


def passes_per_volume(settings) -> int:
    rc = settings.reconstruct
    n_ctx, n_preds = int(rc["n_context_samples"]), int(rc["n_preds"])
    mode = str(settings.data.shell_sampling_mode)
    objective = str(getattr(settings.train, "objective_mode", "hybrid")).lower()
    if mode == "sequential" or objective == "spatial":
        return n_preds
    if objective == "angular":
        return n_ctx
    return n_ctx * n_preds


def _inside(data_root: Path, path: Path) -> Path:
    data_root, path = data_root.resolve(), path.resolve()
    if data_root not in path.parents:
        raise ValueError(f"batch_path_outside_data_root {path} data_root={data_root}")
    return path


def _training_command(job: dict) -> List[str]:
    cmd = [str(tok) for tok in job["command"]]
    found = [flag for flag in FORBIDDEN if flag in cmd]
    if found:
        raise ValueError(f"batch_job_not_a_training_command {job['id']}: {found}")
    return cmd


def _driver_job(job_id: str, recipe: str, cmd: List[str], data_root: Path) -> dict:
    return {
        "id": job_id,
        "recipe": recipe,
        "cwd": str(data_root.resolve() / "src"),
        "append_registry_flags": False,
        "command": cmd,
    }


def _hybrid_tail(job_id: str, recipe: str, out_root: Path, exp_id: str) -> List[str]:
    return [
        "--no-images",
        "--registry-path", str(out_root / "registry.jsonl"),
        "--exp-id", exp_id, "--job-id", job_id, "--recipe", recipe,
        "--set", "dbrain.reconstruct.save_denoised_npy=true",
        "--set", f"dbrain.reconstruct.denoised_out_dir={out_root / 'arrays'}",
    ]


def _runnable(row: dict, status: str) -> None:
    if row["status"] != status or row.get("blocked_by"):
        raise ValueError(
            f"batch_row_not_runnable {row['id']} status={row['status']} "
            f"blocked_by={row.get('blocked_by')}"
        )


def build_infer_job(row, job, *, data_root, out_root, exp_id, extra_sets=(), suffix="") -> dict:
    _runnable(row, "pending_lightning")
    cmd = _training_command(job)
    if module_of(cmd) not in HYBRID_MODULES:
        raise ValueError(f"batch_row_not_hybrid {row['id']} module={module_of(cmd)}")
    job_id, recipe = row["id"] + suffix, str(job.get("recipe", job["id"]))
    cmd += [
        "--skip-train",
        "--checkpoint", str(data_root.resolve() / row["checkpoint"] / BEST),
        "--output-root", str(out_root / "rows" / job_id),
    ]
    cmd += _hybrid_tail(job_id, recipe, out_root, exp_id)
    for item in extra_sets:
        cmd += ["--set", item]
    return _driver_job(job_id, recipe, cmd, data_root)


def build_retrain_job(row, job, *, data_root, out_root, retrain_root, exp_id) -> dict:
    _runnable(row, "pending_retrain")
    if row.get("output_root") != "new":
        raise ValueError(f"retrain_row_has_weights {row['id']} output_root={row.get('output_root')}")
    cmd = _training_command(job)
    recipe = str(job.get("recipe", job["id"]))
    cmd += ["--output-root", str(retrain_root)]
    cmd += _hybrid_tail(row["id"], recipe, out_root, exp_id)
    return _driver_job(row["id"], recipe, cmd, data_root)


def mds2s_id(sigma: float) -> str:
    return f"mds2s_s{int(round(float(sigma) * 100)):03d}"


def mds2s_checkpoint(data_root: Path, sigma: float) -> Optional[Path]:
    leaf = Path("bvalue_2500", "num_volumes_60", f"noise_sigma_{float(sigma)}",
                "learning_rate_0.0001", BEST)
    for base in MDS2S_CKPT_ROOTS:
        path = data_root.resolve() / base / leaf
        if path.is_file():
            return path
    return None


def build_mds2s_job(sigma, *, data_root, out_root, ckpt=None, train_job=None, mc_dropout=False) -> dict:
    job_id = mds2s_id(sigma) + ("_mcdropout" if mc_dropout else "")
    head = ["env", f"MDS2S_SAVE_VOLUME_DIR={out_root / 'arrays' / job_id}"]
    if ckpt is not None:
        cmd = head + [
            "python", "-m", "mds2s.run", "--dataset", "dbrain", "--skip-train",
            "--checkpoint", str(ckpt), "--seed", str(NOISE_SEED), "--reproducible", "true",
            "--no-wandb", "--no-images", "--noise-sigma", str(float(sigma)),
        ]
    elif train_job is not None:
        cmd = head + _training_command(train_job) + ["--no-images"]
        given = float(cmd[cmd.index("--noise-sigma") + 1])
        if not math.isclose(given, float(sigma)):
            raise ValueError(f"mds2s_train_job_sigma_mismatch {train_job['id']} {given} != {sigma}")
    else:
        raise ValueError(f"mds2s_job_needs_checkpoint_or_train_job sigma={sigma}")
    if mc_dropout:
        cmd.append("--mc-dropout")
    return _driver_job(job_id, "mds2s_tier0b", cmd, data_root)


def build_wave(wave, inv, jobs, *, data_root: Path, out_root: Path, exp_id: str,
               src_root: Optional[Path] = None, rows: Optional[Sequence[str]] = None,
               require_checkpoints: bool = True, retrain_root: Optional[Path] = None) -> List[dict]:
    data_root = data_root.resolve()
    out_root = _inside(data_root, out_root)
    src_root = (src_root or data_root / "src").resolve()
    by_id = {row["id"]: row for row in inv["rows"]}

    def hybrid(row) -> bool:
        job = jobs.get(row["job"])
        return job is not None and module_of(job["command"]) in HYBRID_MODULES

    kw = dict(data_root=data_root, out_root=out_root, exp_id=exp_id)
    emitted: List[dict] = []
    if wave == "smoke":
        for rid in SMOKE_ROWS:
            row = by_id[rid]
            emitted.append(build_infer_job(row, jobs[row["job"]], extra_sets=SMOKE_SETS,
                                           suffix="__smoke", **kw))
    elif wave == "infer":
        for row in inv["rows"]:
            if row["status"] == "pending_lightning" and hybrid(row):
                emitted.append(build_infer_job(row, jobs[row["job"]], **kw))
        for sigma in MDS2S_SIGMAS:
            ckpt = mds2s_checkpoint(data_root, sigma)
            if ckpt is None:
                logging.warning("%s has no checkpoint; it goes to the retrain wave", mds2s_id(sigma))
                continue
            emitted.append(build_mds2s_job(sigma, data_root=data_root, out_root=out_root, ckpt=ckpt))
            if math.isclose(sigma, 0.1):
                emitted.append(build_mds2s_job(sigma, data_root=data_root, out_root=out_root,
                                               ckpt=ckpt, mc_dropout=True))
    elif wave == "retrain":
        root = _inside(data_root, retrain_root or out_root / "retrain_root")
        for row in inv["rows"]:
            if row["status"] == "pending_retrain":
                emitted.append(build_retrain_job(row, jobs[row["job"]], retrain_root=root, **kw))
        for sigma in MDS2S_SIGMAS:
            if mds2s_checkpoint(data_root, sigma) is None:
                emitted.append(build_mds2s_job(sigma, data_root=data_root, out_root=out_root,
                                               train_job=jobs[MDS2S_TRAIN_JOB[sigma]]))
    else:
        raise ValueError(f"unknown_wave {wave!r}")

    if rows is not None:
        wanted = set(rows)
        base = {job["id"].removesuffix("__smoke") for job in emitted}
        if wanted - base:
            raise ValueError(f"batch_unknown_rows {sorted(wanted - base)}")
        emitted = [job for job in emitted if job["id"].removesuffix("__smoke") in wanted]

    missing = []
    for job in emitted:
        cmd = job["command"]
        if "--checkpoint" in cmd and not Path(cmd[cmd.index("--checkpoint") + 1]).is_file():
            missing.append(job["id"])
        if wave != "smoke" and module_of(cmd) in HYBRID_MODULES:
            passes = passes_per_volume(effective_settings(cmd, src_root))
            if passes != EXPECTED_PASSES:
                raise ValueError(f"batch_passes_mismatch {job['id']} passes={passes}")
    if missing and require_checkpoints:
        raise FileNotFoundError(f"batch_missing_checkpoints {sorted(missing)}")
    return emitted


def array_path(out_root: Path, row_id: str) -> Path:
    name = "denoised_mds2s.npy" if row_id.startswith("mds2s_") else f"denoised_{row_id}.npy"
    return out_root / "arrays" / row_id / name


def promote(inv, image_inv, sources: Sequence[Path], data_root: Path):
    """Inventory copies with every pending row whose array exists marked ready."""
    data_root = data_root.resolve()
    dti, image = copy.deepcopy(inv), copy.deepcopy(image_inv)
    dti_ids, image_ids = [], []
    for row in dti["rows"]:
        if row["status"] not in {"pending_lightning", "pending_retrain"}:
            continue
        for src in sources:
            arr = array_path(src.resolve(), row["id"])
            if arr.is_file():
                row["status"] = "ready"
                row["source"] = {"kind": "array", "path": str(arr.relative_to(data_root))}
                dti_ids.append(row["id"])
                break
    have = {row["id"] for row in image["rows"]}
    for sigma in MDS2S_SIGMAS:
        rid = mds2s_id(sigma)
        for src in sources:
            native = src.resolve() / "arrays" / rid / NATIVE_NPY
            if native.is_file() and rid not in have:
                image["rows"].append({
                    "id": rid, "label": f"MD-S2S sigma={float(sigma):.2f}", "sigma": float(sigma),
                    "source": {"kind": "dwi01_npy", "path": str(native.relative_to(data_root))},
                })
                image_ids.append(rid)
                break
    validate_image_inventory(image)
    return dti, image, dti_ids, image_ids


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wave", choices=("smoke", "infer", "retrain", "promote"), required=True)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--exp-id", default=None)
    parser.add_argument("--rows", default=None, help="Comma-separated job ids subset.")
    parser.add_argument("--retrain-root", type=Path, default=None)
    parser.add_argument("--promote-from", type=Path, action="append", default=[])
    parser.add_argument("--require-checkpoints", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    data_root = args.data_root.resolve()
    out_root = _inside(data_root, args.out_root)
    inv = load_inventory(data_root / INVENTORY)

    if args.wave == "promote":
        image_inv = yaml.safe_load((data_root / IMAGE_INVENTORY).read_text(encoding="utf-8"))
        dti, image, dti_ids, image_ids = promote(inv, image_inv, args.promote_from or [out_root], data_root)
        out_root.mkdir(parents=True, exist_ok=True)
        dti_path = out_root / "dbrain_dti_rows.batch.yaml"
        dti_path.write_text(yaml.safe_dump(dti, sort_keys=False), encoding="utf-8")
        load_inventory(dti_path)
        (out_root / "dbrain_image_rows.batch.yaml").write_text(
            yaml.safe_dump(image, sort_keys=False), encoding="utf-8")
        (out_root / "promoted_rows.txt").write_text(",".join(dti_ids), encoding="utf-8")
        (out_root / "promoted_image_rows.txt").write_text(",".join(image_ids), encoding="utf-8")
        print(json.dumps({"dti_rows": dti_ids, "image_rows": image_ids}, indent=2))
        return

    jobs = load_manifest_jobs(data_root / MANIFEST)
    rows = [r.strip() for r in args.rows.split(",")] if args.rows else None
    emitted = build_wave(args.wave, inv, jobs, data_root=data_root, out_root=out_root,
                         exp_id=args.exp_id or f"tier0b_{args.wave}", rows=rows,
                         require_checkpoints=args.require_checkpoints,
                         retrain_root=args.retrain_root)
    text = yaml.safe_dump({"jobs": emitted}, sort_keys=False)
    if args.dry_run:
        print(text)
        print(json.dumps({"wave": args.wave, "jobs": [job["id"] for job in emitted]}, indent=2))
        return
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "driver_manifest.yaml").write_text(text, encoding="utf-8")
    print(json.dumps({"wave": args.wave, "jobs": len(emitted),
                      "manifest": str(out_root / "driver_manifest.yaml")}, indent=2))


if __name__ == "__main__":
    main()
```

**No olvidar:**

- `cwd` absoluto. El driver resuelve `cwd: null` como `<manifest_dir>/../src`, y el manifest emitido vive en `tmp/tier0b/<wave>/`, así que un `cwd` relativo apuntaría a otro lado.
- `post` siempre con `--root .`. Si no se pasa, `dbrain_dti_rows` toma como raíz el abuelo del inventario, que ahora está en `tmp/tier0b/`.
- `removesuffix` necesita Python 3.9 o más nuevo.

**Hecho cuando:** `tests/test_tier0b_batch.py` pasa, y en local `--dry-run --no-require-checkpoints` lista 24 ids híbridos más los de MD-S2S que encuentre.

### Paso 5. Reporte del borde secuencial: [src/paper_eval/sequential_edge_report.py](src/paper_eval/sequential_edge_report.py)

```python
"""Sequential-K edge check: clip PSNR-ROI on volumes 0..K-2 versus K-1..G-1."""

PAIRS = (("drcnet_seq_k16", "drcnet_rgs_k16_s010"), ("restormer_seq_k16", "restormer_rgs_k16_s010"))


def sequential_edge_split(g: int, k: int):
    if not 2 <= k <= g:
        raise ValueError(f"edge_split_bad_k k={k} g={g}")
    idx = np.arange(g)
    return idx[: k - 1], idx[k - 1 :]


def edge_subset_metrics(native01, gt01, *, k: int, roi_threshold: float) -> dict:
    if native01.shape != gt01.shape:
        raise ValueError(f"edge_shape_mismatch {native01.shape} != {gt01.shape}")
    roi = compute_roi_mask(gt01, roi_threshold)  # Omega_ROI^eval over all G DWIs, shared by subsets
    out = apply_reconstruction_eval_protocol(native01, gt01, **POSTPROCESS_VARIANTS[PRIMARY_POSTPROCESS])
    edge, interior = sequential_edge_split(gt01.shape[-1], k)
    res = {"roi_voxels": int(roi.sum())}
    for name, sel in (("full", slice(None)), ("edge", edge), ("interior", interior)):
        res[name] = float(compute_metrics(gt01[..., sel], out[..., sel], metrics=["psnr"], mask=roi)["psnr"])
    return res


def retrain_edge(seq: dict, rgs: dict, *, max_edge_drop_db: float = 1.0) -> bool:
    # TODO: tech debt — the 1 dB edge drop and the sign-flip rule are provisional thresholds.
    drop = seq["interior"] - seq["edge"]
    flips = (rgs["full"] > seq["full"]) != (rgs["interior"] > seq["interior"])
    return bool(drop > max_edge_drop_db or flips)
```

La CLI (`--root`, `--arrays-root`, `--k 16`, `--out`) hace esto:

1. Carga la referencia con `load_reference(load_inventory(root / INVENTORY)["reference"], root)`.
2. Convierte cada array con `array_dwi_native01(path, ref)`, que también verifica que los b0 sean los de la GT limpia.
3. Para cada par de `PAIRS` con los dos arrays presentes, escribe `{seq, rgs, retrain_edge}` en el JSON.

### Paso 6. Script de etapas: [experiments/tier0b_lightning.sh](experiments/tier0b_lightning.sh)

```bash
#!/usr/bin/env bash
# Tier 0b part B on Lightning, one stage per call:
#   STAGE=preflight|smoke|infer|retrain|post bash experiments/tier0b_lightning.sh
# GPU studio for preflight/smoke/infer/retrain; switch the same studio to CPU for post.
set -euo pipefail

ROOT="${ROOT:-/teamspace/studios/this_studio/TechJourney/DWMRI}"
cd "$ROOT"
source .venv/bin/activate

STAGE="${STAGE:?set STAGE=preflight|smoke|infer|retrain|post}"
OUT="${OUT:-tmp/tier0b}"
ROWS="${ROWS:-}"
rows_flag=()
[[ -n "$ROWS" ]] && rows_flag=(--rows "$ROWS")

require_cuda() {
  python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
    || { echo "ERROR: STAGE=$STAGE needs a GPU studio" >&2; exit 1; }
}

run_wave() {
  local wave="$1"; shift
  python -m paper_eval.tier0b_batch --wave "$wave" --data-root . --out-root "$OUT/$wave" \
    ${rows_flag[@]+"${rows_flag[@]}"}
  python experiments/driver.py --manifest "$OUT/$wave/driver_manifest.yaml" \
    --exp-id "tier0b_$wave" --output-root "$OUT/$wave" \
    --registry-path "$OUT/$wave/registry.jsonl" --resume "$@"
}

case "$STAGE" in
  preflight)
    require_cuda
    nvidia-smi --query-gpu=name,memory.total --format=csv
    [[ -e dbrain ]] || ln -s /teamspace/s3_folders/dwmri-dataset dbrain
    find /teamspace/studios -path '*mds2s*' -name best_loss_checkpoint.pth 2>/dev/null || true
    python -m pytest -q tests/test_supervised_targets.py tests/test_inference_passes.py \
      tests/test_tier0b_batch.py tests/test_run_paths.py
    python -m paper_eval.tier0b_batch --wave infer --data-root . --out-root "$OUT/infer" \
      --dry-run --require-checkpoints > "$OUT/preflight_infer.txt"
    tail -n 40 "$OUT/preflight_infer.txt"
    ;;
  smoke)   require_cuda; run_wave smoke --fail-fast ;;
  infer)   require_cuda; run_wave infer --retry-failed ;;
  retrain) require_cuda; run_wave retrain --retry-failed ;;
  post)
    python -m paper_eval.tier0b_batch --wave promote --data-root . --out-root "$OUT" \
      --promote-from "$OUT/infer" --promote-from "$OUT/retrain"
    dti_rows="$(cat "$OUT/promoted_rows.txt")"
    img_rows="$(cat "$OUT/promoted_image_rows.txt")"
    [[ -n "$dti_rows" ]] && python -m paper_eval.dbrain_dti_rows --root . \
      --inventory "$OUT/dbrain_dti_rows.batch.yaml" --out-dir "$OUT/dti_v2" --rows "$dti_rows"
    [[ -n "$img_rows" ]] && python -m paper_eval.dbrain_image_rows --root . \
      --inventory "$OUT/dbrain_image_rows.batch.yaml" --out-dir "$OUT/image_v2" --rows "$img_rows"
    python -m paper_eval.sequential_edge_report --root . --arrays-root "$OUT/infer/arrays" \
      --k 16 --out "$OUT/edge_report.json"
    for wave in infer retrain; do
      [[ -f "$OUT/$wave/registry.jsonl" ]] && python experiments/collect_paper_artifacts.py \
        --output-root "$OUT/$wave" --registry "$OUT/$wave/registry.jsonl" \
        --out-dir "$OUT/$wave/paper_tables"
    done
    tar czf "$OUT/tier0b_results.tgz" --exclude='arrays' --exclude='rows/*/*/images' "$OUT"
    ;;
  *) echo "Unknown STAGE=$STAGE" >&2; exit 1 ;;
esac
```

Notas:

- Ojo con `set -e`: si `[[ -n "" ]] && cmd` es lo último de un bloque, puede terminar el script. Hay que cerrar esas líneas con `|| true`, o envolverlas en un `if`.
- `--retry-failed` reintenta lo que falló sin rehacer lo terminado.
- `smoke` usa `--fail-fast`.

### Paso 7. Desbloquear el inventario

- En [experiments/dbrain_dti_rows.yaml](experiments/dbrain_dti_rows.yaml), borrar estas líneas `blocked_by`:
  - `[clean supervised targets]` en `drcnet_supervised_s010` y `restormer_supervised_s010`;
  - `[FiLM q_t from corrected gradient table]` en las dos filas FiLM;
  - `[n_preds=12]` en `res_cnn_2d_k16` y `restormer_2d_k16`.
- En [tests/test_manifest_inference_jobs.py](tests/test_manifest_inference_jobs.py), `RESOLVED_BLOCKERS` gana `"clean supervised targets"`, `"FiLM q_t from corrected gradient table"` y `"n_preds=12"`.

## 5. Puntos de error a vigilar

- **Ejes.** `clean_transposed` y `data_transposed` comparten el orden `(V, X, Y, Z)`. El target sale de `indices[tc]` (volumen global), no de `tc`.
- **Memoria.** Toda fila con `n_preds > 12` lleva `pred_chunk_size=12`.
- **Rutas.** Solo se agregan `--set dbrain.reconstruct.*`. La `--output-root` de inferencia queda en `tmp/tier0b/<wave>/rows/<id>` y nunca es la raíz vieja.
- **Semillas.** `91021` en entrenamiento, ruido e inferencia. MD-S2S también pasa `--seed 91021`.
- **`cwd`/raíz.** El `cwd` emitido es absoluto, y `post` usa `--root .`.
- **σ.** El segmento de MD-S2S es `noise_sigma_{float(s)}` (`0.1`, no `0.10`).

## 6. Unit tests (pytest, CPU, menos de 5 s cada uno)

### [tests/test_supervised_targets.py](tests/test_supervised_targets.py) (paso 1)

```python
def _pair(n_vols=6, s=4):
    noisy = np.zeros((s, s, s, n_vols), np.float32)
    for v in range(n_vols):
        noisy[..., v] = v + 1.0
    return noisy, noisy + 100.0


@pytest.mark.parametrize("pkg", ["drcnet_hybrid_rgs", "restormer_hybrid_rgs"])
@pytest.mark.parametrize("mode", ["rgs", "sequential"])
def test_supervised_returns_clean_target(pkg, mode):
    TrainingDataSet = importlib.import_module(f"{pkg}.data").TrainingDataSet
    noisy, clean = _pair()
    ds = TrainingDataSet(data=noisy, patch_size=(3, 2, 2, 2), step=2, mask_p=0.5,
                         clean_data=clean, shell_sampling_mode=mode, num_input_volumes=3,
                         target_channel=2, sample_rng_seed=123, supervised=True)
    for i in range(len(ds)):
        x, mask, target, _ = ds[i]
        assert torch.all(mask == 1)
        torch.testing.assert_close(target[0], x[2] + 100.0)  # clean of the same global volume


def test_supervised_manifest_jobs_valid():
    jobs = load_manifest_jobs(ROOT / "experiments/paper_manifest_final.yaml")
    for job_id in ("drcnet_dbrain_supervised_upperbound_final",
                   "restormer_dbrain_supervised_upperbound_final"):
        settings = effective_settings(jobs[job_id]["command"], ROOT / "src")
        assert validate_supervised_settings(settings, "dbrain", supports_clean_target=True)
        assert passes_per_volume(settings) == 192
```

- **Regresiones** que hoy fallan:
  - `test_supervised_returns_clean_target` (×4), con `TypeError`;
  - `test_supervised_manifest_jobs_valid`, porque hoy `mask_p=0.3`.
- `test_supervised_requires_matching_clean_data`: con `clean=None` o con otro shape, lanza `ValueError` con match `supervised_requires_clean_data`.
- `test_drcnet_supervised_rejects_angular`.
- `test_self_supervised_target_still_noisy`: con `supervised=False`, el target es el ruidoso y `x[tc] == target * mask`.
- `test_training_kwargs_forward_supervised[drcnet|restormer]`: con `dbrain.train.supervised=true`, `run._training_sample_kwargs(cfg.dbrain)["supervised"] is True`.
- `test_validate_supervised_settings`: falla para Stanford, para `mask_p=0.3`, para `supports_clean_target=False` y para el objetivo angular. Pasa para D-Brain con `mask_p=0.0`. Con `supervised=false` devuelve `False`.

### [tests/test_inference_passes.py](tests/test_inference_passes.py) (pasos 2 y 3)

```python
RUNNERS = ["drcnet_hybrid_rgs/run.py", "restormer_hybrid_rgs/run.py",
           "drcnet_hybrid_rgs/run2d_hybrid.py", "restormer_hybrid_rgs/run2d_hybrid.py"]


@pytest.mark.parametrize("rel", RUNNERS)
def test_hybrid_runners_export_before_metrics(rel):
    text = (ROOT / "src" / rel).read_text()
    assert "maybe_export_denoised(" in text, rel
    assert text.index("maybe_export_denoised(") < text.index("evaluate_image_canonical("), rel


def _table_jobs():
    inv = yaml.safe_load((ROOT / "experiments/dbrain_dti_rows.yaml").read_text())
    jobs = load_manifest_jobs(ROOT / "experiments/paper_manifest_final.yaml")
    return [(row["id"], jobs[row["job"]]["command"]) for row in inv["rows"]
            if row["job"] in jobs and module_of(jobs[row["job"]]["command"]) in HYBRID_MODULES]


def test_table_job_count():
    assert len(_table_jobs()) == 28  # 24 pending_lightning + 4 pending_retrain


@pytest.mark.parametrize("row_id,cmd", _table_jobs())
def test_every_dti_row_job_runs_192_passes(row_id, cmd):
    settings = effective_settings(cmd, ROOT / "src")
    assert passes_per_volume(settings) == EXPECTED_PASSES, row_id
    if int(settings.reconstruct.n_preds) > 12:
        assert int(settings.reconstruct.pred_chunk_size) == 12, row_id
```

- **Regresiones** que hoy fallan:
  - la exportación en `drcnet_hybrid_rgs/run2d_hybrid.py`;
  - los 192 pases en Res-CNN-2D, Restormer-2D, los dos secuenciales, angular y spatial;
  - el conteo de 28, porque Restormer-large aún no tiene job.
- `test_hybrid_runners_validate_supervised`: los cuatro runners llaman a `validate_supervised_settings(`.
- `test_passes_per_volume_formula`, con settings sintéticos de RGS, angular, spatial y secuencial.
- `test_restormer_large_job_matches_script`: los args del modelo (`dim=24`, `num_blocks=[2,4,10]`, `heads=[1,2,4]`) y los stages, iguales a los de `rerun_k16_restormer3d_large.sh`.
- `test_restormer2d_script_uses_npreds_12`: el script no contiene `n_preds=5`.

### [tests/test_tier0b_batch.py](tests/test_tier0b_batch.py) (paso 4)

```python
@pytest.fixture
def lightning_root(tmp_path):
    inv = load_inventory(ROOT / "experiments/dbrain_dti_rows.yaml")
    for row in inv["rows"]:
        if row.get("checkpoint"):
            ckpt = tmp_path / row["checkpoint"] / "best_loss_checkpoint.pth"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_bytes(b"w")
    return tmp_path, inv, load_manifest_jobs(ROOT / "experiments/paper_manifest_final.yaml")


def _wave(fx, wave, **kw):
    root, inv, jobs = fx
    return build_wave(wave, inv, jobs, data_root=root, out_root=root / "tmp/tier0b" / wave,
                      exp_id=f"t_{wave}", src_root=ROOT / "src", **kw)


def test_infer_wave_covers_pending_lightning_rows(lightning_root):
    ids = {job["id"] for job in _wave(lightning_root, "infer")}
    hybrid = {r["id"] for r in lightning_root[1]["rows"]
              if r["status"] == "pending_lightning" and not r["id"].startswith("mds2s_")}
    assert len(hybrid) == 24 and hybrid <= ids
    assert {"mds2s_s010", "mds2s_s010_mcdropout"} <= ids


def test_infer_output_root_never_reuses_row_root(lightning_root):
    root, inv, _ = lightning_root
    by_id = {r["id"]: r for r in inv["rows"]}
    for job in _wave(lightning_root, "infer"):
        cmd = job["command"]
        if "--output-root" not in cmd:
            continue
        out = Path(cmd[cmd.index("--output-root") + 1])
        assert out == root / "tmp/tier0b/infer/rows" / job["id"]
        assert out != root / by_id[job["id"]]["output_root"]
```

- `test_infer_command_uses_inventory_checkpoint`.
- `test_emitted_paths_absolute_and_cwd_src`, con `append_registry_flags is False`.
- `test_batch_sets_only_touch_reconstruct`: todo `--set` que agrega la tanda empieza con `dbrain.reconstruct.`.
- `test_require_checkpoints_lists_all_missing`: se borran 2 `.pth`, se espera `FileNotFoundError`, y los dos ids aparecen en el mensaje.
- `test_blocked_or_wrong_status_rows_rejected`.
- `test_smoke_wave_three_rows_one_pass`.
- `test_retrain_wave_never_resumes_or_skips`: comprueba que no aparecen `--resume` ni `--skip-train`, y que la `--output-root` es la raíz de retrain.
- `test_mds2s_sigma_segments_and_search_order`: comprueba los ids `mds2s_s005` a `mds2s_s020`, que el segmento sea `noise_sigma_0.1`, que se prefiera `tmp/` sobre `src/`, y que sin `.pth` devuelva `None`.
- `test_mds2s_retrain_rejects_sigma_mismatch`.
- `test_out_root_outside_data_root_rejected`.
- `test_driver_keeps_emitted_command_and_cwd`: carga `experiments/driver.py` con `importlib.util.spec_from_file_location` y comprueba que `_build_command(job, ...) == job["command"]` y `_resolve_cwd(job, ...) == job["cwd"]`.
- `test_promote_marks_only_rows_with_arrays`: con arrays falsos para 2 filas y la native de `mds2s_s010`, la salida pasa `load_inventory` y `validate_image_inventory`, y el resto queda `pending_*`.

### [tests/test_sequential_edge_report.py](tests/test_sequential_edge_report.py) (paso 5)

- `test_edge_split_k16_g60`: 15 volúmenes en el borde y 45 en el interior.
- `test_edge_split_rejects_bad_k`, con `k=1` y con `k=61`.
- `test_edge_report_detects_worse_edges`. Con una GT sintética `(4,4,4,6)`, `k=3` y ruido con σ=0.01 en el interior y σ=0.2 en el borde, se espera `interior - edge > 3` dB y `roi_voxels == compute_roi_mask(gt).sum()`.
- `test_retrain_edge_rules`: casos para la caída mayor a 1 dB, para el cambio de signo y para ninguno de los dos.

### [tests/test_tier0b_script.py](tests/test_tier0b_script.py) (paso 6)

- `test_bash_syntax`: `subprocess.run(["bash", "-n", SCRIPT], check=True)`.
- `test_stages_present`: están las cinco etapas.
- `test_post_limits_rows_and_root`: aparecen `--root .`, `promoted_rows.txt` y `--rows`.
- `test_waves_resume`: los waves llevan `--resume`.

### Paso 7 y opt-in

- Paso 7: `test_inventory_has_no_resolved_blockers`, con las frases nuevas.
- Opt-in (`DWMRI_REAL_DATA=1`): `test_supervised_dataset_real_dbrain`. Con el loader real, crop 128×128×96, RGS K=16, el target de 5 muestras debe ser igual al de `original_data[..., indices[tc]]`, con tolerancia 0.

## 7. Riesgos y tech debt

- `save_arm` escribe el NIfTI aunque `save_denoised_nifti=false`; son unos 20 GB en el studio. Se deja `# TODO: tech debt — save_arm ignores save_denoised_nifti` en `export_denoised.py`.
- No se ha verificado la memoria de Restormer-large en inferencia sobre T4; se corre en L4.
- MD-S2S no tiene `--output-root` y sobrescribe métricas viejas en `src/mds2s/metrics`. Esas métricas ya eran inválidas; la fuente de verdad son los arrays.
- No se sabe dónde están los checkpoints de MD-S2S σ=0.15 y 0.20 (marcado con TODO en el generador). El `find` del preflight lo resuelve.
- El umbral del borde es provisional (TODO en el paso 5).
- Si la fila supervisada no supera a la auto-supervisada, hay que revisar antes de publicar. No es un assert.

## 8. Validación

Local, desde `DWMRI/`:

```bash
uv run ruff check src tests && uv run ruff format --check src tests
uv run pytest -q
uv run python -m paper_eval.tier0b_batch --wave infer --data-root . --out-root tmp/tier0b/infer --dry-run --no-require-checkpoints
```

Criterios de aceptación:

- **Local:** todo pasa (base: 251 passed y 6 omitidos, más los nuevos). Las regresiones nuevas fallan sobre `9087da4`. El dry-run lista 24 ids híbridos, sin `batch_passes_mismatch`.
- **Smoke:** tres arrays `(128,128,96,66)`. `array_dwi_native01` pasa (b0 iguales a la GT limpia). El registry trae `status success` e `image_protocol_version 2`.
- **Infer:**
  - el chequeo de ruido gana con 91021 en todas las filas;
  - el PSNR-ROI clip de DRCNet K16 a σ=0.10 supera el del input ruidoso (20.01);
  - el secuencial supera 23.60 y no deja volúmenes iguales al input;
  - el registry de 2D trae `n_preds=12` y `n_context_samples=16`.
- **Retrain:** hay `train_fingerprint.json` en la raíz nueva y los arrays de FiLM y supervised están presentes.

## 9. Cierre (Lightning y bitácora)

1. **Local:** commit y push de `main`.
2. **Lightning:**

```bash
cd /teamspace/studios/this_studio/TechJourney && git pull origin main
cd DWMRI && source .venv/bin/activate && uv sync --extra dev
# --- studio con GPU ---
STAGE=preflight bash experiments/tier0b_lightning.sh
STAGE=smoke bash experiments/tier0b_lightning.sh
STAGE=infer bash experiments/tier0b_lightning.sh     # ~32 GPU-h T4, reanudable
STAGE=retrain bash experiments/tier0b_lightning.sh   # FiLM x2, supervised x2, MD-S2S faltante
# --- mismo studio, hardware cambiado a CPU ---
STAGE=post bash experiments/tier0b_lightning.sh      # promote + DTI/imagen v2 + borde + collect
```

3. **Traer de vuelta** solo `tmp/tier0b/tier0b_results.tgz`. Incluye registries, `driver_summary.json`, logs, `dti_v2/`, `image_v2/`, `edge_report.json` y `paper_tables/`, sin arrays.
4. **Bitácora** (checkpoint de `dwmri-tesis-progreso`):
   - actualizar el snapshot y la "Meta inmediata";
   - marcar los ítems de la parte B;
   - agregar una línea al Changelog;
   - voltear `status` en el inventario canónico;
   - anotar que la tabla final es la unión de `tmp/dti_v2/` y `tmp/tier0b/dti_v2/`.
