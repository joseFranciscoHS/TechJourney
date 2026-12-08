---
name: Tier 0b run cuidadoso
overview: Correr Tier 0b parte B en este studio en tres sesiones (CPU, GPU L4 y CPU). Antes de encender la GPU se agrega un verificador de compuertas con tests (paper_eval/tier0b_gates.py). Cada compuerta deja un JSON en disco, un commit de la bitácora y una línea de estado, para que una sesión nueva retome sin rehacer trabajo ni pagar GPU de más.
todos:
  - id: s1-data-env
    content: "Sesión CPU. Paso 1: leer el NIfTI b2500, enlazar dbrain, uv sync, pytest completo (326 passed o más), dry-run de infer (29 jobs) y de retrain (4 jobs), git push --dry-run. Valida: pytest y los dos dry-run."
    status: completed
  - id: s1-gates-module
    content: "Sesión CPU. Paso 2: escribir src/paper_eval/tier0b_gates.py (status, smoke, infer, retrain, post). Valida: tests/test_tier0b_gates.py (16 tests sintéticos) y un test opt-in con datos reales."
    status: completed
  - id: s1-ledger-commit
    content: "Sesión CPU. Paso 3: copiar el plan a DWMRI/.cursor/plans, agregar la sección de ejecución a la bitácora, escribir el handoff de GPU, ruff y pytest, commit y push. Valida: ruff check, pytest, tier0b_gates --stage status."
    status: in_progress
  - id: s2-smoke
    content: "Sesión GPU L4. Paso 4: tmux, STAGE=preflight y STAGE=smoke, luego tier0b_gates --stage smoke. Si sale FAIL, no se lanza infer. Commit de la bitácora."
    status: pending
  - id: s2-infer
    content: "Sesión GPU L4. Paso 5: STAGE=infer (29 jobs), tier0b_gates --stage infer. Se reintentan solo las filas fallidas. Commit de la bitácora con las horas reales."
    status: pending
  - id: s2-retrain
    content: "Sesión GPU L4. Paso 6: STAGE=retrain (4 jobs), tier0b_gates --stage retrain, commit de la bitácora y cambio a CPU enseguida."
    status: pending
  - id: s3-post-close
    content: "Sesión CPU. Pasos 7 y 8: STAGE=post, tier0b_gates --stage post (ruido, b0, ROI y tgz sin arrays), cierre de la bitácora, push y apertura del plan de validación."
    status: pending
isProject: false
---

# Tier 0b parte B en Lightning: ejecución por sesiones, con compuertas probadas

## 1. Objetivo y alcance

- **Ítem de la hoja de ruta:** Tier 0b parte B en [experiments/tesis_cierre_progreso.md](TechJourney/DWMRI/experiments/tesis_cierre_progreso.md). Incluye la re-inferencia de las filas `pending_lightning`, MD-S2S en 4 σ y los 4 re-entrenamientos `pending_retrain`.
- **Entra:**
  - el verificador de compuertas `paper_eval/tier0b_gates.py` con sus tests;
  - correr `smoke`, `infer`, `retrain` y `post` con [experiments/tier0b_lightning.sh](TechJourney/DWMRI/experiments/tier0b_lightning.sh) sin cambiarlo;
  - registrar el avance después de cada compuerta.
- **Queda fuera:**
  - cambiar código de la tanda para que una fila pase (si hay un bug, se arregla con test, commit y `--resume`);
  - voltear `status` en el inventario canónico, el `.tex` y re-entrenar el borde secuencial (lo decide el plan de validación);
  - Tier 1.
- **Plan de origen:** [tier_0b_lightning_run_2b3b3c12.plan.md](TechJourney/DWMRI/.cursor/plans/tier_0b_lightning_run_2b3b3c12.plan.md). Este plan lo sustituye para la ejecución: mismo orden de olas, más compuertas probadas y traspaso entre sesiones.

## 2. Diagnóstico (estado verificado hoy en el studio)

- **Git:** `main` = `origin/main` en `62c0187`, árbol limpio. No hay `credential.helper` ni `~/.git-credentials`, así que el push desde Lightning no está verificado. Los commits locales sí persisten: el disco del studio sobrevive al cambio CPU/GPU.
- **Máquina:** CPU de 4 núcleos, 15 GB de RAM, sin GPU. Hay 306 GB libres en disco; la tanda usa unos 23 GB.
- **Checkpoints:** 197 `best_loss_checkpoint.pth`. Las 25 filas `pending_lightning` de [experiments/dbrain_dti_rows.yaml](TechJourney/DWMRI/experiments/dbrain_dti_rows.yaml) tienen archivo. Las 4 `pending_retrain` no tienen campo `checkpoint` (`output_root: new`), como se espera.
- **MD-S2S:** σ = 0.05, 0.1, 0.15 y 0.2 existen en `src/mds2s/checkpoints/dbrain/bvalue_2500/num_volumes_60/noise_sigma_*/learning_rate_0.0001/`. Esa es una de las dos raíces de `MDS2S_CKPT_ROOTS`, así que las 4 σ van a `infer` y la ola `retrain` no entrena MD-S2S. La bitácora (2026-12-01) dice que 0.15 y 0.20 no aparecían; está desactualizada.
- **Jobs que emite `tier0b_batch.build_wave`** ([src/paper_eval/tier0b_batch.py](TechJourney/DWMRI/src/paper_eval/tier0b_batch.py), líneas 272-326):
  - `smoke`: 3 jobs (`SMOKE_ROWS`, con 1×1 pases y sufijo `__smoke`);
  - `infer`: 24 híbridas, más `mds2s_s005`, `mds2s_s010`, `mds2s_s015`, `mds2s_s020` y `mds2s_s010_mcdropout`, en total 29;
  - `retrain`: `drcnet_supervised_s010`, `restormer_supervised_s010`, `drcnet_film_k16` y `restormer_film_k16`, en total 4.
- **Datos:** `/teamspace/s3_folders/dwmri-dataset` tiene las cáscaras b1000, b2500 y b10000. La tanda usa solo `D_BRAIN_b2500_6_60_14_HCP_nless.nii` y `D_BRAIN_b2500_6_60_HCP_b_matrix.txt`, que ya son el `nii_path` y el `bvecs_path` de los `config.yaml` y los nombres de `reference` en el inventario. **Bloqueo:** desde este proceso, abrir y listar la carpeta da `OSError [Errno 5]`. `dbrain/` todavía no existe.
- **Por qué no bastan los snippets de compuerta del plan anterior:**
  - el driver marca `succeeded` solo por el código de salida 0 ([experiments/driver.py](TechJourney/DWMRI/experiments/driver.py), línea 306);
  - MD-S2S sale con 0 aunque no escriba arrays: solo emite el warning `MDS2S_SAVE_VOLUME_DIR ignored` ([src/mds2s/run.py](TechJourney/DWMRI/src/mds2s/run.py), líneas 364-366);
  - MD-S2S no escribe en el registry (sus jobs no llevan `--registry-path`);
  - los registries acumulan una línea por intento: `restormer_dbrain_rgs_final` aparece como `failed` y luego como `success`. Si se toma la primera línea, la fila se lee mal.
- **Referencias numéricas del protocolo viejo** (registries de este studio, PSNR-ROI, en T4): DRCNet K16 26.93, Restormer K16 23.43, DRCNet secuencial 23.60, Restormer secuencial 21.64, 2D 27.11 / 26.44 / 25.25, Restormer-large 25.94 (en L4). No son comparables 1 a 1 con la tanda: el protocolo viejo mezclaba rescale, `N_p` distinto y ventana sin clamp. Sirven solo como banda de cordura.
- **PSNR-ROI clip del input ruidoso** (bitácora, protocolo v2): 26.01 / 20.01 / 16.57 / 14.17 para σ = 0.05 / 0.10 / 0.15 / 0.20. Una fila denoised por debajo de su ruidoso indica que algo está roto.

## 3. Decisiones

**Resueltas:**

- **Compuertas como módulo con tests** (respuesta del usuario): `src/paper_eval/tier0b_gates.py`, escrito y probado en la sesión CPU, y commiteado antes de encender la GPU. Solo lee artefactos y no cambia la tanda.
- **Política de severidad** (respuesta del usuario):
  - `FAIL` detiene la ola. Son errores operativos o de protocolo: job no `succeeded`, registry no `success`, protocolo distinto de v2, ROI distinto de 506452, pases distintos de 192, semilla de ruido distinta de 91021, checkpoint distinto del inventario, ventana secuencial sin clamp, array ausente o con forma mala, NaN, b0 que no son los GT y realización de ruido equivocada;
  - `WARN` deja seguir la ola y se anota en la bitácora: banda de ±3 dB contra el protocolo viejo, supervised por debajo de su auto-supervisado y FA peor que el input ruidoso;
  - única ancla numérica dura: `drcnet_rgs_k16_s010` (y su `__smoke`) con PSNR-ROI clip por encima de 20.01. Si el modelo principal no supera al ruidoso, el pipeline está roto y no vale la pena gastar unas 30 h de GPU.
- **Chequeos baratos en GPU, pesados en CPU:** las compuertas `infer` y `retrain` leen solo `driver_state.json` y el registry (segundos). Forma, b0, NaN y realización de ruido de los 33 arrays se revisan en `post`, en CPU. Ningún array se usa antes de `post`, y `smoke` sí revisa sus 3 arrays para validar la exportación antes de las olas largas.
- **Tres sesiones.** Cada cambio de máquina abre una sesión de chat nueva, que retoma leyendo la sección de ejecución de la bitácora y corriendo `tier0b_gates --stage status`.
- **Una sola L4** para smoke, infer y retrain. Restormer-large pide 20.5 GB. En L4 no hay que partir la ola ni repetir filas.
- **Solo el par b2500.** No se enlaza b1000 ni b10000 con el nombre de b2500.
- **`tmux` para todas las olas.** El proceso sigue aunque se cierre el chat; solo se corta si cambia la máquina o el studio se duerme.

**Diferidas:**

- Qué variante de MD-S2S entra al paper (por defecto o MC-dropout), el borde secuencial (`edge_report.json`) y voltear el inventario. Van al plan de validación, porque necesitan los números de esta tanda.
- Configurar credenciales de push en Lightning. Si `git push --dry-run` falla, los commits quedan en el disco del studio y el push se hace al final. No bloquea la GPU.

## 4. Traspaso entre sesiones (cómo no perder el avance)

```mermaid
flowchart TD
  subgraph sessionA [Sesion A, CPU]
    a1["Datos b2500 y entorno"] --> a2["tier0b_gates.py y tests"]
    a2 --> a3["Bitacora, handoff y commit"]
  end
  subgraph sessionB [Sesion B, GPU L4]
    b1["smoke y gate smoke"] --> b2["infer y gate infer"]
    b2 --> b3["retrain y gate retrain"]
  end
  subgraph sessionC [Sesion C, CPU]
    c1["post y gate post"] --> c2["Cierre de bitacora"]
  end
  a3 --> b1
  b3 --> c1
  c2 --> nextPlan["Plan de validacion"]
```

Hay cuatro fuentes de estado, todas en el disco del studio:

1. `tmp/tier0b/<ola>/driver_state.json` y `registry.jsonl`. Las escribe la tanda; son la verdad de qué corrió.
2. `tmp/tier0b/gates/<stage>.json`. Lo escribe `tier0b_gates`: veredicto por fila, horas y timestamp.
3. La sección "Tier 0b parte B: ejecución en Lightning" de la bitácora, con una casilla por paso, la máquina, el commit y la ruta del JSON. Se commitea después de cada compuerta.
4. El handoff `DWMRI/.cursor/handoffs/2026-12-07_tier0b_gpu.md`, escrito al cerrar la sesión A (skill `dwmri-handoff`). Indica qué leer y cuál es el primer comando.

Para retomar en cualquier sesión, desde `DWMRI/`:

```bash
source .venv/bin/activate
git log -3 --oneline
python -m paper_eval.tier0b_gates --stage status --root . --out tmp/tier0b
tmux ls
```

Reglas para no rehacer trabajo:

- No usar `--reset-state`, no borrar `tmp/tier0b/` y no cambiar `OUT`.
- Para repetir una ola, se relanza el mismo `STAGE`. El script ya pasa `--resume` (y `--retry-failed` en infer y retrain), así que se saltan los jobs `succeeded`.
- No cambiar de máquina con una ola corriendo: la L4 solo se apaga cuando su compuerta queda registrada.

## 5. Pasos

### Paso 1. Sesión A, CPU: datos y entorno (unos 20 min, sin GPU)

```bash
cd /teamspace/studios/this_studio/TechJourney/DWMRI
python - <<'PY'
import nibabel as nib
p = "/teamspace/s3_folders/dwmri-dataset/D_BRAIN_b2500_6_60_14_HCP_nless.nii"
img = nib.load(p); print(img.shape, img.get_data_dtype())
print(open("/teamspace/s3_folders/dwmri-dataset/D_BRAIN_b2500_6_60_HCP_b_matrix.txt").read()[:200])
PY
```

- Si sigue el errno 5, reiniciar el studio en CPU (stop/start desde la UI) y repetir. Si persiste, se para aquí y se reporta. No se cambia a GPU para probar.
- Con lectura OK, en orden:

```bash
[[ -e dbrain ]] || ln -s /teamspace/s3_folders/dwmri-dataset dbrain
uv sync --extra dev && source .venv/bin/activate
python -m pytest -q
python -m paper_eval.tier0b_batch --wave infer --data-root . --out-root tmp/tier0b/infer \
  --dry-run --require-checkpoints | tail -n 1
python -m paper_eval.tier0b_batch --wave retrain --data-root . --out-root tmp/tier0b/retrain \
  --dry-run | tail -n 1
DWMRI_REAL_DATA=1 python -m pytest -q tests/test_supervised_targets.py tests/test_noise_seed.py
cd .. && git push --dry-run origin main; cd DWMRI
```

**Hecho cuando:**

- `img.shape == (128, 128, 97, 66)`;
- pytest da 326 passed o más y 0 failed;
- el JSON del dry-run de `infer` lista exactamente las 24 híbridas, las 4 `mds2s_s0XX` y `mds2s_s010_mcdropout`, sin `batch_missing_checkpoints`;
- el de `retrain` lista exactamente los 4 ids supervised/FiLM y ningún `mds2s`;
- los tests opt-in con datos reales pasan (validan el target limpio y la semilla de ruido con el NIfTI real);
- el resultado de `git push --dry-run` queda anotado.

### Paso 2. Sesión A, CPU: verificador de compuertas

Archivos:

- crear `src/paper_eval/tier0b_gates.py`;
- crear `tests/test_tier0b_gates.py`.

El módulo reutiliza `tier0b_batch` (`EXPECTED_PASSES`, `NOISE_SEED`, `SMOKE_ROWS`, `MDS2S_SIGMAS`, `mds2s_id`, `array_path`, `INVENTORY`, `build_wave`) y `dbrain_dti_rows` (`load_inventory`, `load_reference`, `array_dwi_native01`, `recompute_array_row`). Así no hay una segunda copia de las constantes. La lista de jobs esperados sale de `build_wave(..., require_checkpoints=False)` y no se escribe a mano.

CLI:

```bash
python -m paper_eval.tier0b_gates --stage {status|smoke|infer|retrain|post} --root . --out tmp/tier0b
```

- Escribe `tmp/tier0b/gates/<stage>.json` e imprime un resumen de una línea (conteos de PASS, WARN y FAIL, horas GPU y filas en FAIL o WARN) para pegarlo en la bitácora.
- El código de salida es 1 si hay algún FAIL. `status` nunca falla: resume `driver_state.json` de las tres olas y lista los JSON de compuerta que ya existen.

**Hecho cuando:** los 16 tests sintéticos pasan en menos de 5 s, el test opt-in con datos reales pasa, y `ruff check src tests` está limpio.

### Paso 3. Sesión A, CPU: registro y commit

1. Copiar este plan a `TechJourney/DWMRI/.cursor/plans/tier_0b_run_cuidadoso_c6eb0642.plan.md`. El original vive fuera del repo y una sesión nueva no lo vería.
2. Agregar a la bitácora, bajo Tier 0b parte B, la sección de ejecución (el texto está en "Código crítico"), y actualizar el snapshot y la meta inmediata. La línea de MD-S2S σ = 0.15/0.20 pasa a "checkpoints encontrados en `src/mds2s/checkpoints`".
3. Escribir el handoff con el skill `dwmri-handoff`. La siguiente sesión es "GPU L4: smoke, infer y retrain".
4. Validar y commitear:

```bash
ruff check src tests && ruff format --check src tests && python -m pytest -q
python -m paper_eval.tier0b_gates --stage status --root . --out tmp/tier0b
cd .. && git add DWMRI/src/paper_eval/tier0b_gates.py DWMRI/tests/test_tier0b_gates.py \
  DWMRI/experiments/tesis_cierre_progreso.md DWMRI/.cursor/plans/tier_0b_run_cuidadoso_c6eb0642.plan.md \
  DWMRI/.cursor/handoffs/2026-12-07_tier0b_gpu.md
git commit -m "Add Tier 0b gate checks so each Lightning wave is verified before the next one."
git push origin main || echo "push pendiente: commits locales en el studio"
```

**Hecho cuando:** `git status` está limpio y `status` muestra las tres olas en `not_started`.

### Paso 4. Sesión B, GPU L4: preflight y smoke (unos 30 min)

Antes, en la UI: cambiar el studio a L4 y alargar o apagar el auto-sleep. Primer mensaje de la sesión nueva: "retomar Tier 0b: lee el handoff 2026-12-07_tier0b_gpu".

```bash
tmux new -s tier0b
cd /teamspace/studios/this_studio/TechJourney/DWMRI && source .venv/bin/activate
git log -1 --oneline
STAGE=preflight bash experiments/tier0b_lightning.sh
STAGE=smoke bash experiments/tier0b_lightning.sh
python -m paper_eval.tier0b_gates --stage smoke --root . --out tmp/tier0b
```

**Compuerta smoke (FAIL detiene todo):**

- 3 jobs `succeeded` y 3 líneas `success`;
- v2 en imagen y DTI, ROI 506452;
- `n_context_samples == n_preds == 1`;
- 3 arrays con forma `(128, 128, 96, 66)`, sin NaN, con los b0 iguales al GT (`array_dwi_native01` no lanza);
- `drcnet_rgs_k16_s010__smoke` con PSNR-ROI clip por encima de 20.01.

Checkpoint de bitácora y commit. Si sale FAIL: leer `tmp/tier0b/smoke/runs/<id>.log`, anotar y no lanzar infer.

### Paso 5. Sesión B, GPU L4: infer (unas 20-34 h, se re-estima con los primeros jobs)

```bash
STAGE=infer bash experiments/tier0b_lightning.sh
```

Seguimiento sin interrumpir (otro panel de tmux o la sesión del agente):

```bash
python -m paper_eval.tier0b_gates --stage status --root . --out tmp/tier0b
ls -t tmp/tier0b/infer/runs/ | head -1 | xargs -I{} tail -n 5 tmp/tier0b/infer/runs/{}
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv
```

Después de los dos primeros jobs, anotar `duration_s` en la bitácora y re-estimar el total. Si DRCNet 3D pasa de 1 h por fila en L4, avisar antes de seguir.

Al terminar:

```bash
python -m paper_eval.tier0b_gates --stage infer --root . --out tmp/tier0b
```

**Compuerta infer:**

- FAIL:
  - cada uno de los 29 jobs esperados en `succeeded`;
  - las 24 híbridas en `success` (última línea por `job_id`);
  - v2 y ROI 506452;
  - pases según la regla de `passes_per_volume` iguales a 192;
  - `train_config.noise_seed == 91021`;
  - `checkpoint.path` igual a la ruta del inventario;
  - secuenciales con `window_policy == "sliding_target_clamped_edges"`;
  - `res_cnn_2d_k16` y `restormer_2d_k16` con 16×12;
  - el ancla de `drcnet_rgs_k16_s010`;
  - las 5 carpetas de MD-S2S con `denoised_mds2s.npy` y `denoised_mds2s_native_xyzv.npy` (este chequeo sí mira arrays, pero solo su existencia).
- WARN:
  - banda de ±3 dB contra `LEGACY_PSNR_ROI`;
  - cualquier otra híbrida por debajo del ruidoso de su σ;
  - `drcnet_seq_k16` sin superar 23.60.

Si hay FAIL de filas: relanzar `STAGE=infer`, que solo repite las fallidas. Si falla dos veces con el mismo error, se anota y se decide (arreglo con test o exclusión con `ROWS=`), pero se termina `retrain` igual. Checkpoint de bitácora con horas reales y commit.

### Paso 6. Sesión B, GPU L4: retrain (unas 15 h en T4; menos en L4)

```bash
STAGE=retrain bash experiments/tier0b_lightning.sh
python -m paper_eval.tier0b_gates --stage retrain --root . --out tmp/tier0b
```

**Compuerta retrain:**

- FAIL:
  - 4 jobs `succeeded` y `success`;
  - un `train_fingerprint.json` en cada directorio de checkpoint bajo `tmp/tier0b/retrain/retrain_root/`;
  - supervised con `train_config.mask_p == 0.0`, `inference_config.mask_p == 0.0` y 192×1;
  - FiLM con 192 pases;
  - v2, ROI 506452 y semilla de ruido 91021.
- WARN:
  - supervised (target limpio) por debajo de su auto-supervisado de la ola infer (`drcnet_rgs_k16_s010`, `restormer_rgs_k16_s010`). Si el supervised no gana, hay que revisarlo en el plan de validación;
  - FiLM fuera de ±3 dB.

Checkpoint de bitácora y commit. **Enseguida, cambiar el studio a CPU.** La L4 no se queda encendida para `post`.

### Paso 7. Sesión C, CPU: post (1-2 h)

Si la RAM no alcanza, subir a un CPU más grande, no a GPU.

```bash
STAGE=post bash experiments/tier0b_lightning.sh
python -m paper_eval.tier0b_gates --stage post --root . --out tmp/tier0b
```

**Compuerta post:**

- FAIL:
  - `promoted_rows.txt` con las 28 híbridas/retrain más `mds2s_s010`;
  - `promoted_image_rows.txt` con las 4 `mds2s_s0XX`;
  - `dti_v2/dbrain_dti_rows.csv` con esas filas, `dti_roi_voxels == 506452`, `dti_protocol_version == 2` y `noise_corr_expected > noise_corr_alt` (si no, `dbrain_dti_rows` ya habría lanzado `noise_realization_mismatch`);
  - cada array de la tanda con forma `(128, 128, 96, 66)`, finito y con los b0 GT;
  - ningún volumen DWI idéntico al input ruidoso (`max |arm - noisy| > 1e-6` por volumen, con el ruidoso de `dbrain_image_rows.noisy_dwi01`);
  - `edge_report.json` con 2 pares y la clave `retrain_edge`;
  - `tier0b_results.tgz` sin ningún `.npy` ni `.nii.gz` dentro.
- WARN:
  - FA-MAE peor que el ruidoso de su σ (0.0237 / 0.0464 / 0.0667 / 0.0848; es informativo, porque MP-PCA y P2S ya empeoran MD);
  - MD-S2S con PSNR-ROI por debajo del ruidoso.

### Paso 8. Sesión C, CPU: cierre

- Bitácora (skill `dwmri-tesis-progreso`, modo checkpoint):
  - snapshot y meta inmediata pasan a "validar resultados Tier 0b";
  - `[~]` en los ítems de la parte B;
  - Changelog con horas de GPU reales por ola, filas en FAIL o WARN, y que MD-S2S se re-infirió con los 4 checkpoints;
  - nota de que la tabla final es la unión de `tmp/dti_v2/` y `tmp/tier0b/dti_v2/`.
- Commit y push. Si no hay credenciales, bajar `tier0b_results.tgz` a la laptop y hacer el push desde allá.
- Abrir el plan de validación con `dwmri-plan-con-tests`. Los WARN de las compuertas son su lista de entrada.

## 6. Código crítico

### 6.1 Contratos de `tier0b_gates.py`

```python
from paper_eval.tier0b_batch import (
    EXPECTED_PASSES, NOISE_SEED, SMOKE_ROWS, MDS2S_SIGMAS, INVENTORY, mds2s_id, array_path,
)

ROI_VOXELS = 506452  # leído también de inventory["reference"]["roi_voxels"]; deben coincidir
from utils.sequential_windows import is_stale_sequential  # FAIL secuencial; no se repite el literal
NOISY_PSNR_ROI_CLIP = {0.05: 26.01, 0.10: 20.01, 0.15: 16.57, 0.20: 14.17}
NOISY_FA_MAE = {0.05: 0.0237, 0.10: 0.0464, 0.15: 0.0667, 0.20: 0.0848}
ANCHOR_ROWS = ("drcnet_rgs_k16_s010",)
BAND_DB = 3.0
# TODO: tech debt — pre-fix PSNR-ROI (rescale, mixed N_p, unclamped sequential); a sanity band only.
LEGACY_PSNR_ROI = {
    "drcnet_rgs_k16_s010": 26.93, "restormer_rgs_k16_s010": 23.43,
    "drcnet_seq_k16": 23.60, "restormer_seq_k16": 21.64, "drcnet_spatial_only": 24.47,
    "drcnet_rgs_k5": 26.46, "drcnet_rgs_k10": 26.46, "drcnet_rgs_k24": 26.92, "drcnet_rgs_k30": 26.36,
    "restormer_rgs_k5": 25.88, "restormer_rgs_k10": 26.60, "restormer_rgs_k24": 25.83,
    "restormer_rgs_k30": 25.50, "plain_cnn_2d_k16": 27.11, "res_cnn_2d_k16": 26.44,
    "restormer_2d_k16": 25.25, "restormer3d_large_k16": 25.94,
    "drcnet_rgs_k16_s005": 29.76, "drcnet_rgs_k16_s015": 25.11, "drcnet_rgs_k16_s020": 23.52,
    "restormer_rgs_k16_s005": 27.19, "restormer_rgs_k16_s015": 24.63, "restormer_rgs_k16_s020": 23.02,
    "drcnet_film_k16": 26.24, "restormer_film_k16": 22.69,
}
SUPERVISED_PAIRS = {
    "drcnet_supervised_s010": "drcnet_rgs_k16_s010",
    "restormer_supervised_s010": "restormer_rgs_k16_s010",
}


@dataclass(frozen=True)
class Check:
    row: str
    name: str
    level: str  # "PASS" | "WARN" | "FAIL"
    detail: str


def load_registry(path: Path) -> dict[str, dict]:
    """Last line per job_id wins; retries append, they never rewrite."""


def expected_passes(entry: dict) -> int:
    """Same rule as tier0b_batch.passes_per_volume, from registry fields."""
    inf = entry["inference_config"]
    mode, obj = entry["sampling_mode"], entry["objective_mode"]
    if mode == "sequential" or obj == "spatial":
        return int(inf["n_preds"])
    if obj == "angular":
        return int(inf["n_context_samples"])
    return int(inf["n_context_samples"]) * int(inf["n_preds"])


def check_hybrid_entry(entry, row, *, smoke: bool, inventory_ckpt: Path | None) -> list[Check]:
    """FAIL: status, protocol v2, ROI, passes, noise seed, checkpoint path, window policy, anchor.
    WARN: legacy band, below noisy (non-anchor rows)."""


def check_array(path: Path, ref) -> list[Check]:
    """FAIL if missing, wrong shape, non-finite, or b0 != GT (array_dwi_native01 raises)."""


def run_gate(stage: str, root: Path, out: Path) -> dict:
    """Writes out/gates/<stage>.json: {stage, utc, git_head, checks, counts, gpu_hours}."""
```

Puntos delicados:

- **Forma física vs nativa.** El export físico es `(128, 128, 96, 66)`, con 6 b0 delante. Tras `array_dwi_native01` queda `(128, 128, 96, 60)`. El nativo de MD-S2S (`denoised_mds2s_native_xyzv.npy`) ya es `(128, 128, 96, 60)` y no lleva b0. No se mezclan.
- **Ids.** Los jobs de smoke llevan `__smoke`. Para buscar en el inventario se usa `removesuffix("__smoke")`, igual que `build_wave`.
- **Semillas.** La semilla de ruido sale de `train_config.noise_seed`. `inference_config.seed` sale de `resolve_inference_seed` (cae en `train.seed`) y es otra semilla: no se confunden.
- **ROI.** Se compara `image_metrics["roi_voxels"]` y `dti_metrics["dti_roi_voxels"]` contra el valor del inventario, no solo contra la constante.
- **Horas GPU.** Se suma `duration_s` de la última línea de cada job. Los intentos fallidos se reportan aparte.
- **Memoria en CPU.** `load_reference` se carga una sola vez. Los arrays se revisan uno por uno con `del` y `gc.collect()`. Cada uno pesa unos 415 MB en float32.

### 6.2 Sección nueva de la bitácora (paso 3)

```markdown
#### Tier 0b parte B: ejecución en Lightning (estado vivo)

Plan: `.cursor/plans/tier_0b_run_cuidadoso_c6eb0642.plan.md`. Retomar con
`python -m paper_eval.tier0b_gates --stage status --root . --out tmp/tier0b`.

- [ ] Paso 1-3 (CPU): datos b2500, entorno, gates, commit `<sha>`
- [ ] Paso 4 (L4): smoke, `tmp/tier0b/gates/smoke.json`, resumen: `<línea>`
- [ ] Paso 5 (L4): infer, `tmp/tier0b/gates/infer.json`, horas: `<h>`, FAIL/WARN: `<ids>`
- [ ] Paso 6 (L4): retrain, `tmp/tier0b/gates/retrain.json`, horas: `<h>`; L4 apagada a las `<hora>`
- [ ] Paso 7-8 (CPU): post, `tmp/tier0b/gates/post.json`, tgz y push
```

## 7. Unit tests (`tests/test_tier0b_gates.py`, CPU, sintéticos, < 5 s)

Fixtures: un `entry` de registry válido construido como diccionario, un `driver_state` mínimo y una `Reference` falsa con crop `(4, 4, 3)`, `nb0 = 2` y `G = 3`, construida directo con el dataclass.

1. `test_registry_last_line_wins`: líneas `failed` y luego `success` del mismo `job_id`, se lee `success`.
2. `test_expected_passes_rules`: RGS 16×12 da 192; secuencial con `n_preds = 192` da 192; angular da `n_ctx`; spatial da `n_preds`; smoke da 1.
3. `test_good_hybrid_entry_passes`: entry válido, 0 FAIL y 0 WARN.
4. `test_protocol_v1_fails`: `image_protocol_version = 1` da FAIL `image_protocol`.
5. `test_roi_voxels_mismatch_fails`: `dti_roi_voxels = 506000` da FAIL.
6. `test_sequential_without_clamped_policy_fails` (regresión): entry secuencial sin `window_policy`, con el formato de los registries viejos, da FAIL.
7. `test_noise_seed_91022_fails` (regresión): reproduce el bug de los exports cualitativos (`noise_seed = 91022`) y da FAIL.
8. `test_checkpoint_path_must_match_inventory`: `checkpoint.path` distinto da FAIL.
9. `test_anchor_below_noisy_fails_other_rows_warn`: `drcnet_rgs_k16_s010` con 19.9 da FAIL; `drcnet_rgs_k5` con 19.9 da WARN.
10. `test_legacy_band`: 3.5 dB de diferencia da WARN; 2.9 dB da PASS.
11. `test_supervised_below_selfsup_warns`: supervised 25.0 contra auto-supervisado 26.9 da WARN.
12. `test_mds2s_exit0_without_array_fails` (regresión del caso `MDS2S_SAVE_VOLUME_DIR ignored`): job `succeeded` sin `denoised_mds2s.npy` da FAIL. Hoy el driver lo da por bueno.
13. `test_missing_or_failed_driver_job_fails`: un job esperado ausente del state o en `failed` da FAIL.
14. `test_check_array_shape_nan_b0`: forma mala, un NaN y b0 alterados en 1e-2 dan tres FAIL distintos; el array correcto da PASS.
15. `test_tgz_with_npy_fails`: un tar con un `.npy` da FAIL; sin `.npy` da PASS.
16. `test_cli_writes_json_and_exit_code` y `test_no_duplicated_constants`: la CLI sobre `tmp_path` sale con 1 si hay FAIL y escribe `gates/<stage>.json`. La guarda AST/grep comprueba que `tier0b_gates.py` no tiene los literales `192` ni `91021` (los importa de `tier0b_batch`).

Opt-in con datos reales: `test_real_noisy_export_passes_array_check`, con `DWMRI_REAL_DATA=1` y skip si falta `dbrain/`. Pasa `tmp/paper_final_k16_dbrain_exports/arrays/noisy/denoised_noisy.npy` por `check_array` con la referencia real y espera 0 FAIL. Valida que el b0 y la forma se leen igual que en `post`.

Código de las fixtures delicadas:

```python
def _entry(**over):
    e = {
        "job_id": "drcnet_rgs_k16_s010", "status": "success",
        "sampling_mode": "rgs", "objective_mode": "hybrid",
        "sampling_config": {"window_policy": "sliding_last_target"},
        "inference_config": {"n_context_samples": 16, "n_preds": 12, "seed": 91021, "mask_p": 0.3},
        "train_config": {"noise_seed": 91021, "mask_p": 0.3},
        "checkpoint": {"path": "/x/best_loss_checkpoint.pth"},
        "quality_metrics_roi": {"psnr": 26.5},
        "image_metrics": {"image_protocol_version": 2, "primary_postprocess": "clip", "roi_voxels": 506452},
        "dti_metrics": {"dti_protocol_version": 2, "dti_roi_voxels": 506452},
        "duration_s": 3600.0,
    }
    for k, v in over.items():
        e[k] = v
    return e


def test_mds2s_exit0_without_array_fails(tmp_path):
    state = {"jobs": {"mds2s_s010": {"status": "succeeded"}}}
    checks = check_mds2s(tmp_path, state, sigma=0.1)
    assert any(c.level == "FAIL" and "array" in c.name for c in checks)
```

`window_policy` sale de `utils.sequential_windows.sampling_window_policy`: RGS híbrido da `sliding_last_target`, angular y spatial dan `<objective>_target_policy`, y secuencial da `SEQUENTIAL_WINDOW_POLICY`. La compuerta usa `is_stale_sequential` del mismo módulo para el FAIL secuencial, en lugar de comparar el texto a mano.

## 8. Riesgos y tech debt

- **Montaje S3 con errno 5.** Bloquea todo. Se resuelve en CPU, y no se paga GPU para diagnosticarlo.
- **Auto-sleep del studio** a mitad de una ola. Se revisa en la UI antes del paso 4. Si pasa, se relanza el mismo `STAGE` y solo se repite la fila en curso.
- **Push sin credenciales.** Los commits quedan en el disco del studio, que persiste. El push se hace al final o desde la laptop.
- **Las bandas contra el protocolo viejo son aproximadas** (rescale contra clip, `N_p` distinto). Por eso son WARN; va el `# TODO: tech debt` sobre `LEGACY_PSNR_ROI`.
- **Ruta de los checkpoints re-entrenados.** El chequeo del fingerprint busca `train_fingerprint.json` con `rglob` bajo `retrain_root`, sin suponer la ruta exacta. `# TODO: tech debt — retrain checkpoint layout under retrain_root not asserted, only fingerprint presence.`
- **RAM de 15 GB en `post`.** `load_reference` más un array en float64 ocupan unos 2 GB, así que debería alcanzar. Si no, se sube a un CPU más grande.
- **Tiempo real en L4 sin medir.** Se re-estima tras los primeros dos jobs y se anota.
- **J-invariance:** no aplica a cambios de entrenamiento, porque no se toca ningún objetivo. Supervised usa `mask_p = 0` y el canal visible a propósito (target limpio); la compuerta retrain solo verifica que sea así.

## 9. Validación (comandos desde `DWMRI/` y criterios)

```bash
ruff check src tests
ruff format --check src tests
python -m pytest -q tests/test_tier0b_gates.py tests/test_tier0b_batch.py tests/test_tier0b_script.py
python -m pytest -q
DWMRI_REAL_DATA=1 python -m pytest -q tests/test_tier0b_gates.py -k real
python -m paper_eval.tier0b_gates --stage status --root . --out tmp/tier0b
```

Criterios de aceptación:

- La sesión A termina con pytest en 342 passed o más (326 más los 16 nuevos) y 0 failed, ruff limpio, y el commit con gates, plan, handoff y bitácora.
- `smoke.json`, `infer.json`, `retrain.json` y `post.json` tienen 0 FAIL. Cualquier excepción se registra en la bitácora con el id y el log.
- 24 híbridas, 4 retrain y 5 MD-S2S terminan con array. La lista de WARN queda en la bitácora como entrada del plan de validación.
- Las horas de GPU por ola y el momento en que se apagó la L4 quedan anotados.

## 10. Cierre

- Checkpoint de la bitácora en cada compuerta, no solo al final.
- Flujo de GPU de la regla `tesis-cierre-continuity`: commit, pull (aquí no hace falta, porque es el mismo disco), correr y registrar.
- Siguiente plan: validación de resultados Tier 0b, que recibe los WARN, `edge_report.json`, la elección de la variante de MD-S2S y voltear el inventario.
