---
name: Tier 0b Lightning run
overview: Run Tier 0b part B in the Lightning studio that holds the paper checkpoints, with no code changes. Setup and checks run on CPU. One L4 runs smoke, inference of 24 hybrid rows plus MD-S2S, and retraining of supervised, FiLM and any missing MD-S2S sigma. Post-processing runs on CPU. Each phase has acceptance gates and a closing checkpoint in the bitácora. Validating the numbers is left to a separate plan.
todos:
  - id: local-push-plans
    content: "Local: guardar este plan en DWMRI/.cursor/plans y hacer commit + push junto con tier_0b_lightning_readiness_153718e7.plan.md"
    status: pending
  - id: phase0-cpu
    content: "Lightning en CPU: pull, uv sync, enlace dbrain, df -h, pytest completo, dry-run de infer con --require-checkpoints, find de MD-S2S (enlazar sigma 0.15/0.2 si aparecen)"
    status: pending
  - id: phase1-preflight-smoke
    content: "Lightning en L4 dentro de tmux: STAGE=preflight y STAGE=smoke; pasar la compuerta S (3 success, protocolo v2, b0 limpios)"
    status: pending
  - id: phase1-infer
    content: "Lightning en L4: STAGE=infer; vigilar driver_state.json; compuerta I (24 success, PSNR-ROI DRCNet > 20.01, secuencial > 23.60, 2D con 16x12)"
    status: pending
  - id: phase1-retrain
    content: "Lightning en L4: STAGE=retrain; compuerta R (supervised y FiLM en success, fingerprint en retrain_root, supervised con mask_p 0 y 192x1)"
    status: pending
  - id: phase2-post
    content: "Lightning en CPU, mismo studio: STAGE=post; compuerta P (CSV v2 con ROI 506452, sin noise_realization_mismatch, edge_report.json, tgz)"
    status: pending
  - id: phase3-close
    content: Traer tier0b_results.tgz, checkpoint de la bitacora (horas reales, fallos, MD-S2S), push; abrir el plan de validacion
    status: pending
isProject: false
---

# Tier 0b parte B: correr la tanda en Lightning (GPU y CPU)

## Contexto para la sesión nueva (leer primero)

- **Bitácora viva:** [experiments/tesis_cierre_progreso.md](experiments/tesis_cierre_progreso.md). Para retomar, usar el skill `dwmri-tesis-progreso` en modo `resume`.
- **Plan anterior, con el código ya implementado:** [.cursor/plans/tier_0b_lightning_readiness_153718e7.plan.md](.cursor/plans/tier_0b_lightning_readiness_153718e7.plan.md).
- **Commit con la tanda lista:** `e37b594` en `main`. En local: 326 passed, 7 skipped; el dry-run de `infer` da 24 filas híbridas.
- **Qué hace la tanda:**
  - re-infiere las 24 filas híbridas `pending_lightning` de [experiments/dbrain_dti_rows.yaml](experiments/dbrain_dti_rows.yaml) con `--skip-train`, el checkpoint del inventario, semilla 91021 y 192 pases por volumen;
  - re-infiere MD-S2S en las σ que tengan checkpoint;
  - re-entrena supervised ×2 (target limpio, canal visible) y FiLM ×2 (gtab corregida);
  - entrena MD-S2S en las σ que no tengan checkpoint.
- **Herramientas:**
  - [experiments/tier0b_lightning.sh](experiments/tier0b_lightning.sh), con `STAGE=preflight|smoke|infer|retrain|post`;
  - [src/paper_eval/tier0b_batch.py](src/paper_eval/tier0b_batch.py), que emite el manifest de cada ola;
  - [experiments/driver.py](experiments/driver.py), que ejecuta, reanuda con `--resume` y deja logs en `tmp/tier0b/<ola>/runs/`.
- **Regla para el agente de Lightning:** no cambiar código para "hacer pasar" la tanda. Si algo falla, registrar el log, arreglarlo con test, hacer commit y relanzar con `--resume`.

## 1. Objetivo y alcance

- **Ítem:** Tier 0b parte B de la bitácora.
- **Entra:** correr las olas, revisar compuertas operativas (que los artefactos existan con el protocolo correcto), traer los resultados y hacer el checkpoint de la bitácora.
- **Queda fuera:**
  - validar científicamente los números (plan siguiente);
  - el `.tex`;
  - voltear `status` en el inventario canónico (lo decide el plan de validación);
  - re-entrenar el borde secuencial (lo decide `edge_report.json` en el plan de validación).

## 2. Diagnóstico (estado de partida)

- **Hecho en local:** el código, los tests, el manifest con 192 pases y el generador. Todo está en `main`.
- **Sin verificar en Lightning:**
  - que los 24 checkpoints existan en el studio (están bajo `tmp/` del studio, no en git);
  - dónde están los checkpoints de MD-S2S σ=0.15 y 0.20;
  - el espacio en disco: cada array pesa unos 700 MB, unos 23 GB en total.
- **Memoria GPU pico medida** (registries de corridas previas):
  - Restormer 3D: hasta 11.2 GB. DRCNet 3D: hasta 8.3 GB. Los 2D: menos de 3 GB.
  - Restormer-large: 20.5 GB en L4.
  - Solo Restormer-large no cabe en una T4 (16 GB).
- **Costo de referencia en T4:**
  - DRCNet 3D: unos 35 min por fila. Restormer 3D: unas 2.1 h por fila. Angular y spatial: unas 1–1.2 h cada uno.
  - Restormer-large: unas 6 h en L4.
  - Inferencia total: unas 34 h. Retrain: unas 15 h (DRCNet unas 2 h, Restormer unas 5.5 h cada uno).
  - Total: unas 50 h de T4 equivalente. En L4 debería ser menos; se re-estima con los primeros jobs.
- **Pendiente local:** el plan anterior no está en git (`?? DWMRI/.cursor/plans/tier_0b_lightning_readiness_153718e7.plan.md`).

## 3. Decisiones

**Resueltas:**

- **Usar el mismo studio que tiene los checkpoints** (`/teamspace/studios/this_studio/TechJourney/DWMRI`). Los arrays y los checkpoints viven en su disco, así que no se cambia de studio, solo de máquina (`lightning studio switch` o desde la UI).
- **Runtime por fase:**
  - CPU para preparar y verificar (fase 0) y para el post-proceso (fase 2). Recomendado: al menos 8 vCPU y 32 GB de RAM (mínimo 16 GB).
  - Una sola L4 (24 GB) para preflight, smoke, infer y retrain (fase 1).
- **Por qué L4 y no T4:**
  - Restormer-large necesita más de 16 GB.
  - Con L4 no hay que partir la ola ni cambiar de máquina a mitad de la tanda.
  - Es más rápida por hora.
- **Alternativa más barata por hora:** correr toda la fase 1 en T4. Si Restormer-large falla por memoria, el driver la marca como fallida y sigue con las demás. Al terminar, se cambia a L4 y se repite `STAGE=infer`: `--resume --retry-failed` solo vuelve a correr esa fila.
- **Orden:** infer, luego retrain, luego post. No se corre post entre infer y retrain, para no cambiar de máquina dos veces.
- **Todo corre dentro de `tmux`.** Si se corta, se repite el mismo `STAGE`: los jobs terminados se saltan, los inferidos a medias se repiten y los re-entrenamientos retoman desde su `latest_checkpoint`, porque el fingerprint coincide.

**Diferidas:**

- Voltear el inventario canónico, la tabla final del `.tex` y re-entrenar el borde. Van al plan de validación.

```mermaid
flowchart TD
  localPush["Local: commit + push de los planes"] --> cpu0["Fase 0, CPU: pull, uv sync, pytest, dry-run, find MD-S2S"]
  cpu0 --> gpuSwitch["Cambiar a L4"]
  gpuSwitch --> preflight["Fase 1, GPU: STAGE=preflight"]
  preflight --> smoke["STAGE=smoke + compuerta S"]
  smoke --> infer["STAGE=infer + compuerta I"]
  infer --> retrain["STAGE=retrain + compuerta R"]
  retrain --> cpuSwitch["Cambiar a CPU"]
  cpuSwitch --> post["Fase 2, CPU: STAGE=post + compuerta P"]
  post --> closeOut["Fase 3: bitacora, push, tier0b_results.tgz"]
  closeOut --> nextPlan["Plan de validacion"]
```

## 4. Pasos

### Paso 0. Local, antes de ir a Lightning (2 min)

Guardar este plan en `DWMRI/.cursor/plans/`, y luego:

```bash
cd /Users/francisco/Documents/TechJourney/TechJourney
git add DWMRI/.cursor/plans/tier_0b_lightning_readiness_153718e7.plan.md DWMRI/.cursor/plans/<este_plan>.plan.md
git commit -m "Add the Tier 0b readiness and Lightning run plans for the cloud session."
git push origin main
```

**Hecho cuando:** `git status -sb` muestra `main...origin/main` sin cambios pendientes.

### Paso 1. Fase 0, Lightning en CPU: preparar y verificar (unos 15 min, sin pagar GPU)

```bash
cd /teamspace/studios/this_studio/TechJourney && git pull origin main && git log -3 --oneline
cd DWMRI
command -v uv || pip install uv
uv sync --extra dev
source .venv/bin/activate
[[ -e dbrain ]] || ln -s /teamspace/s3_folders/dwmri-dataset dbrain
ls -l dbrain/D_BRAIN_b2500_6_60_14_HCP_nless.nii dbrain/D_BRAIN_b2500_6_60_HCP_b_matrix.txt
df -h .
python -m pytest -q
python -m paper_eval.tier0b_batch --wave infer --data-root . --out-root tmp/tier0b/infer \
  --dry-run --require-checkpoints | tail -n 3
find /teamspace/studios -path '*mds2s*' -name best_loss_checkpoint.pth 2>/dev/null
python -m paper_eval.tier0b_batch --wave retrain --data-root . --out-root tmp/tier0b/retrain \
  --dry-run | tail -n 3
```

Si el dry-run falla con `batch_missing_checkpoints [...]`:

1. Buscar cada id faltante con `find /teamspace/studios -path '*<segmento de la ruta del inventario>*' -name best_loss_checkpoint.pth`.
2. Si aparece en otra ruta, enlazarlo a la ruta exacta del campo `checkpoint` del inventario (`mkdir -p` + `ln -s`).
3. Si no aparece, registrarlo en la bitácora y excluir esa fila con `ROWS=` (lista explícita de ids).

Si `find` muestra checkpoints de MD-S2S σ=0.15 o 0.20 fuera de las dos raíces que busca el generador, enlazarlos a esta ruta antes de la fase 1, para que esas σ vayan a `infer` y no a `retrain`:

```bash
dst=src/mds2s/checkpoints/dbrain/bvalue_2500/num_volumes_60/noise_sigma_0.15/learning_rate_0.0001
mkdir -p "$dst" && ln -sf /ruta/encontrada/best_loss_checkpoint.pth "$dst/best_loss_checkpoint.pth"
```

El segmento es `noise_sigma_{float(s)}`: se escribe `0.15` o `0.2`, nunca `0.20`.

**Hecho cuando:**

- `pytest` da 326 passed y 7 skipped o más, sin fallos;
- el dry-run de `infer` lista los 24 ids híbridos más los de MD-S2S encontrados, sin `batch_missing_checkpoints`;
- hay 40 GB libres o más.

### Paso 2. Fase 1, Lightning con GPU L4: preflight y smoke (unos 30 min)

Cambiar el studio a L4 y abrir una sesión de `tmux`:

```bash
tmux new -s tier0b
cd /teamspace/studios/this_studio/TechJourney/DWMRI
STAGE=preflight bash experiments/tier0b_lightning.sh
STAGE=smoke bash experiments/tier0b_lightning.sh
```

**Compuerta S** (si falla, no seguir a `infer`). La corre el agente:

```bash
source .venv/bin/activate && python - <<'PY'
import json
from pathlib import Path
from paper_eval.dbrain_dti_rows import load_inventory, load_reference, array_dwi_native01
root = Path(".").resolve()
for line in open("tmp/tier0b/smoke/registry.jsonl"):
    d = json.loads(line)
    print(d["job_id"], d["status"], (d.get("image_metrics") or {}).get("image_protocol_version"),
          (d.get("dti_metrics") or {}).get("dti_protocol_version"), d.get("inference_config"))
ref = load_reference(load_inventory(root / "experiments/dbrain_dti_rows.yaml")["reference"], root)
for rid in ("drcnet_rgs_k16_s010", "restormer_rgs_k16_s010", "plain_cnn_2d_k16"):
    job = f"{rid}__smoke"
    dwi = array_dwi_native01(root / f"tmp/tier0b/smoke/arrays/{job}/denoised_{job}.npy", ref)
    print(job, dwi.shape)
PY
```

Valores esperados:

- tres líneas con `status success`, `image_protocol_version 2`, `dti_protocol_version 2`, `n_preds 1` y `n_context_samples 1`;
- tres arrays con forma `(128, 128, 96, 60)` después de quitar los b0;
- `array_dwi_native01` no lanza `export_b0_not_clean_gt`.

### Paso 3. Fase 1, GPU L4: inferencia

```bash
STAGE=infer bash experiments/tier0b_lightning.sh
```

Para seguir el avance desde otro panel de `tmux`:

```bash
python -c "import json,collections;s=json.load(open('tmp/tier0b/infer/driver_state.json'));print(collections.Counter(v['status'] for v in s['jobs'].values()))"
ls -t tmp/tier0b/infer/runs/ | head -1 | xargs -I{} tail -n 5 tmp/tier0b/infer/runs/{}
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv
```

**Compuerta I** (operativa; los números se validan en el plan siguiente):

```bash
python - <<'PY'
import json
for line in open("tmp/tier0b/infer/registry.jsonl"):
    d = json.loads(line); inf = d.get("inference_config") or {}
    roi = (d.get("quality_metrics_roi") or {}).get("psnr")
    print(f'{d["job_id"]:26s} {d["status"]:8s} roi={roi} nctx={inf.get("n_context_samples")} np={inf.get("n_preds")}')
PY
```

Valores esperados:

- 24 filas híbridas en `success`;
- PSNR-ROI clip de `drcnet_rgs_k16_s010` mayor que 20.01 (el input ruidoso);
- `drcnet_seq_k16` mayor que 23.60;
- `res_cnn_2d_k16` y `restormer_2d_k16` con `nctx=16` y `np=12`;
- arrays de MD-S2S en `tmp/tier0b/infer/arrays/mds2s_s0XX/` para cada σ con checkpoint.

Si una fila falla, revisar `tmp/tier0b/infer/runs/<id>.log` y relanzar `STAGE=infer`. El driver ya pasa `--resume --retry-failed`.

### Paso 4. Fase 1, GPU L4: re-entrenamientos

```bash
STAGE=retrain bash experiments/tier0b_lightning.sh
```

**Compuerta R:**

- `drcnet_supervised_s010`, `restormer_supervised_s010`, `drcnet_film_k16` y `restormer_film_k16` en `success` en `tmp/tier0b/retrain/registry.jsonl`, más el `mds2s_s0XX` de cada σ sin checkpoint;
- hay un `train_fingerprint.json` bajo `tmp/tier0b/retrain/retrain_root/`;
- `inference_config` de supervised trae `mask_p 0.0`, `n_context_samples 192` y `n_preds 1`.

### Paso 5. Fase 2, Lightning en CPU: post-proceso (unas 1–2 h)

Cambiar el studio a CPU (mismo studio y mismo disco):

```bash
cd /teamspace/studios/this_studio/TechJourney/DWMRI
STAGE=post bash experiments/tier0b_lightning.sh
```

**Compuerta P:**

- `tmp/tier0b/promoted_rows.txt` lista las 28 filas (24 de infer y 4 de retrain) más `mds2s_s010` si su array existe;
- `tmp/tier0b/dti_v2/dbrain_dti_rows.csv` tiene esas filas, con `dti_roi_voxels = 506452` y `dti_protocol_version = 2`;
- ninguna fila falla con `noise_realization_mismatch`;
- existen `tmp/tier0b/image_v2/` (filas de MD-S2S) y `tmp/tier0b/edge_report.json` (con `retrain_edge`);
- existe `tmp/tier0b/tier0b_results.tgz`, sin arrays.

### Paso 6. Fase 3: cierre

1. Traer `tmp/tier0b/tier0b_results.tgz` a la laptop. Se puede bajar desde la UI del studio, o desde local con `lightning studio cp`. El destino local es `DWMRI/tmp/tier0b/`.
2. Hacer el checkpoint de la bitácora con el skill `dwmri-tesis-progreso`:
   - snapshot y "Meta inmediata" pasan a "validar resultados Tier 0b";
   - marcar `[~]` en los ítems de la parte B que corrieron;
   - agregar una línea al Changelog con las horas de GPU reales, las filas que fallaron y el estado de MD-S2S σ=0.15/0.20;
   - anotar que la tabla final es la unión de `tmp/dti_v2/` y `tmp/tier0b/dti_v2/`.
3. Hacer commit y push de la bitácora desde Lightning (si hay credenciales de git) o desde local después de bajar el tgz.

## 5. Código crítico (comandos y rutas que no deben cambiar)

- `ROOT` del script: `/teamspace/studios/this_studio/TechJourney/DWMRI`. Si el repo está en otra ruta, exportar `ROOT=...` antes de cada `STAGE`.
- `OUT` vale por defecto `tmp/tier0b`. Las tres fases deben usar el mismo `OUT`.
- `post` usa `--root .` y `--rows` con las filas promovidas. No hay que correr `paper_eval.dbrain_dti_rows` sobre el inventario canónico en Lightning: las filas MP-PCA, P2S y noisy apuntan a archivos que solo existen en local.
- La ruta de los checkpoints de MD-S2S termina en `bvalue_2500/num_volumes_60/noise_sigma_{0.05|0.1|0.15|0.2}/learning_rate_0.0001/best_loss_checkpoint.pth`.
- No usar `--resume` del runner a mano, ni reusar una `output_root` vieja para re-entrenar.

## 6. Unit tests y compuertas

Esta fase no agrega código, así que no lleva tests nuevos. Las verificaciones son:

- **Fase 0:** `python -m pytest -q`, la suite completa (326 o más passed, 0 failed). Incluye las guardas de 192 pases (`tests/test_inference_passes.py`), el target limpio (`tests/test_supervised_targets.py`), el generador (`tests/test_tier0b_batch.py`) y las rutas de checkpoint (`tests/test_run_paths.py`, `checked == 24`).
- **Fase 1:** `STAGE=preflight` repite el subconjunto de Tier 0b con el entorno de la GPU.
- **Compuertas S, I, R y P** de los pasos 2 a 5. Son de forma, protocolo y existencia de artefactos, no de calidad.
- **Opcional con datos reales** (con `dbrain/` enlazado): `DWMRI_REAL_DATA=1 python -m pytest -q tests/test_supervised_targets.py tests/test_noise_seed.py`.

## 7. Riesgos y tech debt

- **El studio podría dormirse a mitad de la tanda.** Revisar el ajuste de auto-sleep o idle del studio antes de `infer` y trabajar en `tmux`. El driver reanuda con `--resume`.
- **Restormer-large en T4** (si se elige la alternativa barata): probable falta de memoria. Se resuelve cambiando a L4 y repitiendo `STAGE=infer`.
- **MD-S2S sin checkpoint para alguna σ:** su entrenamiento en `retrain` no tiene tiempo medido. Si tarda demasiado, registrar el tiempo y decidirlo en el plan de validación.
- **Disco:** `save_arm` escribe el NIfTI siempre (está el TODO en `export_denoised.py`). Unos 23 GB.
- **Comprobación de la realización de ruido:** si alguna fila con un denoiser fuerte da correlaciones casi iguales entre semillas (como pasó con P2S), se acepta si gana la semilla esperada. Si falla, se anota y se resuelve en el plan de validación.

## 8. Validación (criterios de aceptación de esta fase)

- La fase 0 pasa pytest y el dry-run, sin checkpoints faltantes.
- La compuerta S se cumple completa.
- Las 24 filas de infer y las 4 de retrain terminan en `success` (o su ausencia queda explicada en la bitácora).
- `post` genera el CSV v2 de la tanda, `edge_report.json` y el tgz.
- Las horas de GPU reales y la máquina usada quedan anotadas en la bitácora.

## 9. Cierre y siguiente plan

- Checkpoint en la bitácora (paso 6) y push.
- **Siguiente plan, de validación** (se escribe después, con `dwmri-plan-con-tests`):
  - comparar la tanda contra el input ruidoso y contra MP-PCA y P2S;
  - revisar la fila supervised frente a la auto-supervisada;
  - decidir el borde secuencial con `edge_report.json`;
  - elegir la variante de MD-S2S (por defecto o MC-dropout);
  - voltear el inventario canónico y preparar las tablas del `.tex`.
