# Revisión de código: DRCNet3D Hybrid RGS vs manuscrito

- **Fecha:** 2026-11-29 · **Commit revisado:** `1c7f0be` (`main`) · **Revisor:** agente (solo lectura; ningún archivo del repo modificado salvo este reporte).
- **Manuscrito:** `paper/Sepulveda_dwmri_restormer.tex` (Methods L82–321, Objective-Controlled Ablation L380–410, Sampling L412–440, FiLM L581–625, Implementation L627–664, Main comparison L666–699).
- **Alcance:** `src/drcnet_hybrid_rgs/{data,fit,model,reconstruction,run}.py`, `config.yaml` (solo ruta 3D); `src/utils/{film_layer,training_patch_subset,eval_protocol,repro_seed}.py`; lo que `run.py` usa de `utils/data.py`, `utils/checkpoint.py` y `paper_eval/dti_metrics.py`; tests `tests/test_drcnet_objective_modes.py`, `tests/test_training_patch_subset.py`. Comandos reales de los números del paper: `experiments/paper_manifest_final.yaml` y `experiments/rerun_k16_base.sh`.

## Veredicto

**Parcialmente.** El núcleo de Hybrid RGS está implementado como dice el paper y es estructuralmente J-invariante en los sitios supervisados: muestreo sin reemplazo con el target en el canal K-1, contexto que excluye al target, máscara Bernoulli p=0.3 solo sobre el target con reemplazo por 0, pérdida MSE solo en vóxeles enmascarados, esquema progresivo, optimizador reiniciado por etapa, sin scheduler, AMP, selección por menor pérdida de entrenamiento y ensamble N_c×N_p. Los conteos de parámetros coinciden y el FiLM está bien ubicado.

Sin embargo, hay **cuatro defectos críticos** que invalidan o cambian números y conclusiones publicadas:

1. Las filas "supervised" **no usan targets limpios**.
2. La inferencia secuencial **devuelve 15 de 60 volúmenes sin denoising**, y esos volúmenes entran en las métricas.
3. La **tabla de gradientes de D-Brain está mal construida** (error angular medio de 44°).
4. El **ROI de las métricas tensoriales** cubre el 92% del volumen, no el Ω_ROI del paper.

Los puntos 3 y 4 afectan a **todos** los FA/MD/AD/RD-MAE de D-Brain del manuscrito.

Lo que **sí se sostiene**: PSNR/SSIM de las filas RGS (reproduje 26.89 dB vs 26.93 dB con el array exportado) y la comparación RGS vs ángulo-solo/espacial-solo en dominio imagen, aunque con un confusor de tamaño de ensamble (ver M1). La conclusión "secuencial < espacial-solo" y la mayor parte de la brecha secuencial vs RGS **no** se sostienen. Tampoco la narrativa de la "cota supervisada" ni la de la "degradación de FA".

---

## Hallazgos críticos

### C1 — Las corridas "supervised" se entrenan contra el target **ruidoso**, no contra el limpio

- **Archivo:línea:** `src/drcnet_hybrid_rgs/fit.py:163-164`; `src/drcnet_hybrid_rgs/run.py:222-239` (dataset con `data=noisy_data`; `clean_data` solo filtra parches) y `run.py:305`; `src/drcnet_hybrid_rgs/data.py:342-346`.
- **Evidencia:**

```python
# fit.py
if supervised_mode or objective_mode == "angular":
    loss = torch.mean((x_recon - noisy_target_volume) ** 2)
```

`noisy_target_volume = window[tc : tc + 1]` proviene de `data=noisy_data`. En todo el paquete no existe ningún camino que devuelva el target limpio. Chequeo `checks_supervised.py`: `returned target == NOISY target: True; == CLEAN target: False`. El job `drcnet_dbrain_supervised_upperbound_final` solo añade `dbrain.train.supervised=true`.

- **Qué hace realmente:** es una regresión de volumen completo contra el target ruidoso, con el 30% del target enmascarado en la entrada. En el 70% de vóxeles visibles el óptimo es copiar la entrada ruidosa (no es J-invariante). Es esperable que quede **por debajo** del objetivo enmascarado, y eso es justo lo que reporta la tabla.
- **Impacto en el paper:** `tab:main_comparison`, filas *DRCNet supervised* (22.92 dB, FA 0.2387) y *Restormer supervised* (22.60). También el texto de L677: *"optimized against clean D-Brain phantom targets"* es falso para el código. La discusión de por qué "la supervisión no supera a la auto-supervisión" carece de base. `restormer_hybrid_rgs/fit.py:131` tiene la misma rama `supervised_mode`; no lo verifiqué a fondo porque queda fuera de alcance, pero es probable que comparta el defecto.
- **Arreglo sugerido:** si `supervised=true`, devolver desde el dataset el parche limpio del target (`clean_data_transposed[t]`), sin enmascarar, y usarlo como target del MSE de volumen completo. Hay que re-entrenar ambas filas (GPU). Alternativa honesta sin GPU: re-etiquetar las filas como *"non-blind full-volume MSE (noisy target)"*. Así son, de hecho, una buena ablación que muestra el valor del blind-spot. Hay que reescribir L677 en consecuencia.

### C2 — La inferencia secuencial deja los primeros K-1 = 15 volúmenes como **input ruidoso** y se evalúan así

- **Archivo:línea:** `src/drcnet_hybrid_rgs/reconstruction.py:275-278`.
- **Evidencia:**

```python
# Preserve edge channels not covered by target_channel windows.
out_full = data_t.detach().cpu().numpy().copy()
valid = pred_counts > 0
out_full[valid] = sum_preds[valid] / pred_counts[valid, None, None, None]
```

Chequeo [8]: con G=60 y K=16, **15/60 volúmenes (índices 0..14) salen idénticos al input ruidoso**, es decir, el 25% del arreglo evaluado. `run.py:900-929` calcula PSNR/SSIM/ROI y DTI sobre los 60 volúmenes.

- **Cuantificación** (`checks_arrays.py`, con los arrays exportados y la MSE-ROI agregada del CSV para `sequential_G60_K16`, 0.00437, que corresponde a 23.60 dB):
  - Input ruidoso, volúmenes 0..14: PSNR-ROI 20.01 dB.
  - MSE-ROI implícita del modelo secuencial en los 45 volúmenes que sí reconstruye: 0.00250, es decir, **≈26.02 dB**.
  - RGS en esos mismos 45 volúmenes: 26.96 dB. La brecha real es **≈0.9 dB, no 3.33 dB**.
  - La salida RGS con los volúmenes 0..14 sustituidos por el input ruidoso (lo mismo que hace la evaluación secuencial) da **23.97 dB**, frente a 23.60 dB del secuencial.
- **Impacto en el paper:**
  - `tab:sampling_ablations` y `tab:objective_controlled_ablation`, fila *Sequential*: 23.60 dB y FA 0.2390.
  - L389: "Spatial-Only outperforms Sequential Hybrid (24.47 vs 23.60)" queda invertido. Con la estimación, el secuencial está en ≈26.0 dB en lo que reconstruye.
  - L417 atribuye la brecha a la *cobertura de targets en entrenamiento*, cuando la causa dominante es la evaluación.
  - La fila *Restormer Sequential* (21.64) probablemente sufre lo mismo (otra reconstrucción, fuera de alcance; verificar).
  - El FA-MAE "mejor" del secuencial también está contaminado por estos volúmenes.
- **Arreglo sugerido:**
  - (a) Reportar ambas variantes en los volúmenes comunes K-1..G-1, o
  - (b) reconstruir los volúmenes 0..K-2 con una convención de borde (por ejemplo, ventana circular o target en la primera posición) y declararlo.
  - En cualquier caso, igualar el número de pases de inferencia (ver M1).
  - Solo requiere re-inferencia; no hace falta re-entrenar.

### C3 — Los b-vectors de D-Brain están mal derivados del b-matrix (todas las métricas tensoriales y el FiLM)

- **Archivo:línea:** `src/utils/data.py:43-46`, usado por `run.py:946-948` y también por `paper_eval/dti_metrics.py:107-125` (MP-PCA).
- **Evidencia:**

```python
bvecs[:, 0] = b_matrix[:, 3]  # xy component
bvecs[:, 1] = b_matrix[:, 4]  # xz component
bvecs[:, 2] = b_matrix[:, 5]  # yz component
```

El archivo `dbrain/D_BRAIN_b2500_6_60_HCP_b_matrix.txt` tiene layout `[bxx, 2bxy, 2bxz, byy, 2byz, bzz]`. La traza de las columnas 0, 3 y 5 vale exactamente 2500 en las 60 filas, y la reconstrucción de rango 1 `b·ggᵀ` reproduce el archivo con un error máximo de 1e-4. El código toma `[byy, 2byz, bzz]` normalizado, que no es la dirección g. `checks_bmatrix.py`: el ángulo entre el bvec del código y el g verdadero tiene **media 44.2°, mediana 41.9° y máximo 88.6°; 57/60 direcciones con error > 10°**.

- **Consecuencia observable** (`checks_dti_truetable.py`, FA del GT limpio en el ROI de imagen):
  - Con la tabla del código: **FA medio 0.888, 99.6% de vóxeles con FA > 0.3**. Es físicamente absurdo.
  - Con la tabla correcta: FA medio 0.199, 33% con FA > 0.3, que es plausible.
- **Impacto en el paper:** **todos** los FA/MD/AD/RD-MAE de D-Brain: `tab:main_comparison`, `tab:objective_controlled_ablation`, `tab:sampling_ablations`, `tab:sigma_sweep`, `tab:3d_vs_2d`, `tab:film_ablation`, más las figuras FA/MD y la narrativa de "degradación de FA". Con tabla correcta y ROI de imagen (mi entorno), el FA-MAE queda así:

| Método | FA-MAE |
| --- | --- |
| DRCNet RGS | 0.0348 |
| MP-PCA | 0.0252 |
| Input ruidoso | 0.0464 |

  En estas condiciones DRCNet **mejora** el FA respecto al ruido (≈25%) y MP-PCA sigue siendo mejor, pero con una razón de ≈1.4×, no de ≈2.9×. Además el FiLM recibe `q_t` que **no** es `[cos_x, cos_y, cos_z]` como afirma L114/L593. En D-Brain single-shell, `b_norm` es constante (=1). Ya existía un `# TODO: tech debt` en esa línea.
- **Arreglo sugerido:** derivar g como el autovector principal del b-matrix simétrico, o como `sqrt(diag/b)` con los signos tomados de los términos cruzados. Validar que el FA del GT sea anatómico. Recalcular el DTI de todas las filas: es CPU-only si se guardan los arrays denoised, y si no, basta re-inferencia. Para el FiLM hay que re-entrenar con `q_t` correcto.

### C4 — El ROI de FA/MD-MAE no es Ω_ROI^eval: cubre el 92% del volumen, fondo incluido

- **Archivo:línea:** `src/drcnet_hybrid_rgs/run.py:956-977` (`gt_xyzv` des-normalizado a escala física, b0 incluidos, y `roi_threshold=0.02`); `src/paper_eval/dti_metrics.py:98-104, 146`.
- **Evidencia:** `roi = (gt_xyzv > 0.02).any(-1)` se aplica sobre intensidades físicas (b0 máx. 7462, DWI máx. ≈724–808). `checks_dti_exact.py`: **ROI DTI = 1,454,063 vóxeles (92.4%) frente al ROI de imagen = 506,452 (32.2%)**. Con el pipeline exacto de `run.py` (ajuste sin máscara y la tabla del código):

| Método | FA-MAE, ROI DTI de `run.py` | FA-MAE, ROI de imagen |
| --- | --- | --- |
| DRCNet RGS | 0.2277 | 0.0758 |
| Input ruidoso | **0.2124** | 0.0900 |
| MP-PCA (alineado) | 0.1823 | 0.0676 |

  En el ROI de `run.py` el input ruidoso "gana" a DRCNet: la métrica está dominada por fondo/aire. Los MD-MAE de miles de "a.u." son coherentes con ajustes tensoriales en vóxeles de fondo casi nulo.
- **Impacto en el paper:** L339–346 define el FA-MAE sobre Ω_ROI^eval = {max_g X_i(g) > 0.02} en la escala normalizada. El código no hace eso. Afecta a todos los FA/MD-MAE de D-Brain, igual que C3.
- **Nota de reproducibilidad:** con DIPY 1.12.1 local (el lock fija 1.11.0) **no** reproduzco los valores absolutos del paper (DRCNet 0.2277 vs 0.2575; MD 42.8 vs 3451). El MD-MAE en fondo es extremadamente sensible a la versión y a `min_signal`, y el array exportado es otra realización MC (ver M4). Las conclusiones relativas (ROI del 92%, ruidoso < DRCNet en ese ROI, tabla de gradientes rota) no dependen de eso.
- **Arreglo sugerido:** calcular el ROI con `compute_roi_mask(original_data_DWI_normalizado, 0.02)`, el mismo que `run.py:921`, y pasarlo explícitamente a `compute_dti_errors(..., roi_mask=...)`. Aplicar lo mismo en todos los runners y baselines.

### Colateral (fuera de alcance; crítico para comparabilidad) — X1: el DTI de MP-PCA usa tabla y `norm_params` desalineados

- **Archivo:línea:** `src/paper_eval/baselines/mppca_run.py:60-76`, con `--gt gt_dwi_xyzv.npy` (60 DWI, **sin b0**) y `--norm-params norm_params.npy` (66 entradas, b0 primero).
- **Evidencia:** `bvals_bvecs_truncated_from_dbrain_matrix(n_volumes=60)` toma las primeras 60 entradas de la tabla: 6 b0 + 54 DWI. Así, los DWI 0..5 se tratan como b0 (des-normalizados con el máximo de b0, 7462), y los DWI 6..59 quedan emparejados con direcciones y parámetros corridos 6 posiciones. Además falla el b0 real. En mi entorno, el mismo MP-PCA da FA-MAE 0.1107 por esa ruta frente a 0.1823 por la ruta alineada de `run.py`.
- **Impacto:** el 0.0898 de MP-PCA en `tab:main_comparison` y en `tab:sigma_sweep` **no es comparable** con las filas neuronales. La bitácora marca MP-PCA como "verificado"; habría que reabrirlo. Corregirlo junto con C3 y C4 (CPU-only).

---

## Hallazgos mayores

### M1 — La ablación "controlada por objetivo" no usa el mismo protocolo de inferencia

- **Archivo:línea:** `reconstruction.py:119-130` (angular: N_c=16 pases, sin máscara), `132-154` (espacial: N_p=12 pases; N_c se ignora), `156-181` (RGS: N_c×N_p = 192 pases) y `248-273` (secuencial: 1 contexto × N_p=12 = 12 pases por volumen).
- **Evidencia:** el test existente `test_spatial_rgs_reconstruction_averages_npred_masked_passes` confirma que el modo espacial ignora `n_context`. Los tiempos por volumen de la tabla (RGS 34.1 s frente a 3.7–5.2 s) reflejan esos 192 vs 12–16 pases. Sin embargo, el registro y `paper_metrics_summary.csv` declaran `n_context_samples=16, n_preds=12` para todos los modos.
- **Impacto:** L381 afirma *"same ... evaluation protocol"*. Una parte no cuantificada de la ventaja de RGS sobre el espacial-solo (+2.46 dB) y sobre el secuencial podría venir de promediar 16× más predicciones MC.
- **Arreglo sugerido:** igualar el total de pases (espacial y secuencial con N_p=192) o declarar la diferencia en el texto y en la tabla. Es solo re-inferencia (GPU, barata).

### M2 — Re-escalado min-max por volumen de la salida antes de las métricas, no declarado

- **Archivo:línea:** `run.py:877-889` → `utils/eval_protocol.py:12-27` → `utils/data.py:253-258`; activado con `rescale_to_01=true, rescale_mode=per_volume` en el manifiesto.
- **Evidencia:** `out[..., i] = clip((vol - vol.min()) / (vol.max() - vol.min()))` usa el mínimo y el máximo propios de cada volumen reconstruido. Sobre el array exportado de DRCNet: el fondo nativo vale ≈0.05 (mín. por volumen 0.048–0.067). **PSNR-ROI con rescale+clip = 26.89 dB frente a 26.15 dB con solo clip** (+0.75 dB). Ese mismo array re-escalado es el que se des-normaliza para el DTI.
- **Impacto:** L653–654 dice solo *"Denoised outputs are clipped"*. El protocolo se aplica también a MP-PCA, así que es consistente entre métodos, pero favorece a modelos con offset de fondo y altera S(g)/S0 antes del DTI.
- **Arreglo sugerido:** declarar el re-escalado en Normalization/Evaluation. Reportar también clip-only, o usar des-normalización directa sin re-escalado para el DTI.

### M3 — Colisiones de rutas: reanudación silenciosa y entrenamiento saltado

- **Archivo:línea:** `fit.py:82-90` (siempre carga `latest_checkpoint.pth` si existe) y `run.py:520-525` (la ruta no incluye `mask_p`, `seed`, `progressive`, `n_context` ni `job_id`).
- **Evidencia:** chequeo [9]: una segunda corrida con `mask_p=0.1` en el mismo directorio **entrena 0 épocas** y termina con pesos idénticos a la de `p=0.3`. Los jobs `drcnet_dbrain_maskp_0{1,2,5,7}_ablation`, `progressive_off`, `k16_ablation` y `rgs_final` comparten `checkpoints/.../rgs_G60_K16/_subset_f0p6/...` y `metrics/.../rgs_G60_K16/...`. El problema ya ocurrió en la práctica: `tmp/paper_final_k16_out/writing/017_registry_conflict_documentation.md` documenta un `metrics.json` canónico sobrescrito (9.54 dB).
- **Impacto:** no hay números actuales del paper afectados que yo pueda demostrar; los canónicos se re-corrieron. Pero el **Tier 1 (`mask_p`) entregaría resultados falsos sin error alguno**.
- **Arreglo sugerido:** `output_root` por job, o incluir `job_id` / `mask_p` / `seed` en la ruta. Fallar si existe `latest_checkpoint.pth` salvo con `--resume` explícito.

### M4 — Inferencia RGS sin semilla, ruido acoplado a `train.seed` y fallback silencioso a modelo aleatorio

- **Archivo:línea:** `run.py:799-820` (la llamada a `reconstruct_dwis_rgs` no pasa `seed`, así que `reconstruction.py:70` usa `default_rng(None)`); `run.py:412` y `run.py:447` (`set_seed(train_seed)` antes de `load_data`; `utils/noise.py:79-80` usa `np.random` global); `utils/checkpoint.py:112-120` (si el archivo no existe o falla la carga, devuelve el modelo sin error); `run.py:783-789` (`strict=False`).
- **Evidencia:**
  - Chequeo [7]: dos inferencias RGS con la misma semilla de torch **no** son reproducibles (`False`); con `seed` explícito sí lo son (`True`).
  - Chequeo [10]: con un checkpoint inexistente se obtiene `epoch=0, best_loss=inf`, sin excepción.
  - El paper reporta 26.93 dB y el array exportado del mismo modelo da 26.89, una diferencia compatible con MC sin semilla.
  - Los jobs de Tier 1 `drcnet_dbrain_ncontext24_seed_91031_infer` y `drcnet_dbrain_ncontext24_seed_91041_infer` apuntan a `checkpoints/dbrain/b2500/rgs_G60_K16/noise_.../best_loss_checkpoint.pth`, **sin** el segmento `_subset_f0p6` ni `output_root`. Evaluarían un modelo **aleatorio** sin avisar.
  - Además, `train.seed=91031` cambia la realización de ruido de D-Brain: el modelo entrenado con el ruido de 91021 se evaluaría sobre otro ruido, y los baselines seguirían en el original.
  - Esos jobs escriben en el mismo `metrics_dir` canónico.
- **Impacto:** L628 afirma *"Deterministic settings are enabled for ... the Hybrid RGS gradient sampler"*, cierto solo en entrenamiento. La "variabilidad por semilla" planeada solo mediría la variabilidad MC de la máscara, y además con datos distintos.
- **Arreglo sugerido:** pasar `seed` a `reconstruct_dwis_rgs`, separar `noise_seed` de `train.seed`, hacer que `load_checkpoint` falle si falta el archivo en reconstrucción (y `strict=True`), y corregir la ruta en el manifiesto y en el checklist.

### M5 — El overhead de FiLM declarado (3.4%) no es el real (3.9%)

- **Evidencia:** chequeo [1]: base K=16 = 116,002 parámetros; FiLM = 120,546; overhead = 4,544 (**3.92%**). El 3.4% de L597 sale de dividir valores redondeados (120K/116K).
- **Arreglo:** escribir 3.9% (Restormer también da ≈3.9%). Es menor en impacto, pero es un número incorrecto en el texto.

---

## Hallazgos menores

- **m1 — Tiempo/vol. incluye overhead.** `run.py:755` → `1061-1062` mide desde la carga del modelo hasta después de las métricas, el DTI y los manifiestos. L661 y las tablas lo presentan como tiempo de inferencia. Pesa sobre todo en las filas de 3.7–5.2 s. Arreglo: cronometrar solo `reconstruct_dwis_*`.
- **m2 — Defaults de `config.yaml` ≠ paper.** `seed: 42` (L5), `reproducible: false` (L6), `subset_fraction: 1.0` (L24). Los manifiestos los sobreescriben correctamente (91021, true, 0.6), pero correr con los defaults no reproduce el paper. Arreglo: alinear los defaults o documentarlos.
- **m3 — Strides de Stanford.** `config.yaml:150-162` usa 8/4/2 y no hay override en `rerun_k16_base.sh`. `tab:implementation_schedule` declara strides 8/6/4 sin distinguir dataset. Arreglo: corregir la tabla o la config.
- **m4 — "Shuffle" del contexto.** No hay un shuffle explícito (`data.py:294`), pero `rng.choice(..., replace=False)` ya produce una tupla ordenada uniforme. El chequeo [2] da χ² del slot 0 = 16.1 con 19 g.l. Es equivalente en distribución, así que no es un bug. El pseudocódigo (L429) describe un paso redundante.
- **m5 — `residual=True` sin efecto.** El modelo guarda el atributo (`model.py:347`) pero nunca suma la entrada, lo cual es coherente con "no global input residual". El flag en la config es engañoso.
- **m6 — Pico del PSNR-ROI.** `utils/metrics.py:98-99` usa `max(original[mask])`, mientras que L339 dice "max(X) over the full array". Es idéntico en la práctica (=1 tras la normalización) y no cambia números.
- **m7 — Normalización con mín./máx. globales del volumen ruidoso (Stanford).** El escalar depende de todos los vóxeles, incluido el enmascarado: es una fuga teórica despreciable. En D-Brain no aplica, porque se normaliza el limpio antes del ruido.
- **m8 — Dimensiones impares.** El modelo falla con dimensiones espaciales impares (chequeo [1]: 15 da `RuntimeError`) por el down/up stride-2. No afecta a D-Brain (128×128×96) ni a Stanford (80×106×76), pero no hay validación explícita.
- **m9 — Entorno.** El `.venv` local trae DIPY 1.12.1, mientras que `uv.lock` fija 1.11.0.

---

## Conformidad punto por punto (checklist 1)

| Afirmación del paper | Código | Estado |
| --- | --- | --- |
| K índices sin reemplazo; target = último, en canal K-1 | `data.py:294`, `342-346`; reconstrucción `157-158` | OK (chequeos [2] y [7]) |
| t ∉ C_t | Por construcción; 0 fugas en 20k muestras | OK |
| Contexto barajado, target fijo en K-1 | Orden aleatorio por `rng.choice` | OK (equivalente; m4) |
| Bernoulli p=0.3 solo en el target; reemplazo 0 | `data.py:324-346` (`mask=1` visible, `0` enmascarado) | OK (fracción 0.3001) |
| La red recibe solo el tensor de K canales | `model.forward(inputs, orientation_info)`; orientation solo con FiLM | OK |
| Pérdida solo en vóxeles enmascarados | `fit.py:24-28` con `1-mask`; gradiente ≠ 0 solo donde `mask==0` | OK (chequeo [6]) |
| Secuencial s~U{0..G-K}, target s+K-1 | `data.py:302-311` | OK en entrenamiento; **inferencia: C2** |
| Progresivo 32/24/16, strides 8/6/4, 120 épocas, batch 128/256/256 | `config.yaml:38-52` | OK (D-Brain); Stanford: m3 |
| Optimizador reiniciado por etapa; pesos heredados | `run.py:256-258` | OK |
| Adam 4.5e-4, sin scheduler, AMP | `config.yaml:10-13`, `fit.py:58-59` | OK |
| Seed 91021, reproducible, 60% de parches | Manifiesto; `training_patch_subset.py` | OK en entrenamiento; inferencia: M4 |
| Descartar parches con max(limpio) ≤ 0.02 | `data.py:65-73` (todos los G volúmenes) | OK |
| Checkpoint = menor pérdida media de la última etapa | `fit.py:216-233`, `run.py:327-340` | OK |
| Inferencia N_c=16 × N_p=12, chunks de 4, predicciones completas | `reconstruction.py:156-181` | OK para RGS; otros modos: M1 |
| Reescalar/clip, ROI 0.02 | `run.py:877-929` | El ROI de imagen está OK; **el rescale no está declarado (M2)** |
| De-normalizar antes del DTI | `run.py:955-967` | Se hace, pero con tabla rota (C3), ROI erróneo (C4) y b0 limpios del GT (no declarado) |
| DRCNet: 1 nivel, RCDB ×4, compuertas GRU, convoluciones factorizadas, ancho 32, sin residual global | `model.py` | OK |
| Parámetros 0.106/0.111/0.116/0.123/0.128 M | Chequeo [1]: 106,498 / 110,818 / 116,002 / 122,914 / 128,098 | OK |
| FiLM en bottleneck y decoder; init identidad; q_t = [cos, b_norm] | `model.py:353-361, 457-483`; `film_layer.py:24-31` (identidad exacta) | Ubicación e init OK; **q_t incorrecto (C3)**; overhead 3.9% (M5) |
| "Supervised" con targets limpios | `fit.py:163` usa el target ruidoso | **Falso (C1)** |

## Fugas de J-invariancia (checklist 2)

- **Target en el contexto:** imposible por construcción, tanto en entrenamiento como en inferencia (0 violaciones en chequeos [2] y [7]).
- **Normalización:** en D-Brain se normaliza el limpio antes del ruido, sin mezcla. En Stanford hay un escalar global (m7), despreciable.
- **Padding / tiling:** DRCNet infiere sobre el volumen completo sin tiling. El padding con ceros de las convoluciones no reintroduce valores enmascarados. El vóxel enmascarado vale 0 en la entrada.
- **BatchNorm:** el modelo no tiene capas de normalización. No hay mezcla entre muestras.
- **Augmentación:** no hay augmentación geométrica, así que no puede haber tratamiento distinto entre target y contexto.
- **Numérico (camino real `TrainingDataSet` + `DenoiserNet`):**
  - Perturbar un vóxel **enmascarado** del target crudo deja la máscara igual, la entrada idéntica y Δpred = 0.000 en ese vóxel y en todo el parche.
  - Aleatorizar los 140 vóxeles enmascarados da entrada idéntica y Δpred = 0 en todos.
  - Perturbar un vóxel **visible** cambia la entrada y la predicción en ese vóxel (Δ = 3.1e-4, con el modelo sin entrenar).
  - Con FiLM activo (MLP perturbado) también Δpred = 0.
- **Conclusión:** en el entrenamiento hybrid/espacial la J-invariancia en los sitios supervisados es estricta. La inferencia por ensamble de predicciones completas no es J-invariante por vóxel, como ya reconoce el paper. La única fuga real es la rama "supervised" (C1), que en realidad es *no-ciega*.

## Modos de objetivo (checklist 3)

- **Angular-only:** K-1 = 15 contextos aleatorios (`num_input_volumes=15`, `in_channel=15` en el manifiesto), sin canal target y con MSE de volumen completo contra el target ruidoso excluido (`data.py:266-280, 330-338`; `fit.py:163`). Chequeo [4]: 0 violaciones de "target en la entrada". **OK.** La inferencia promedia 16 contextos (M1).
- **Spatial-only:** K=1, target uniforme, máscara y pérdida enmascarada (`data.py:281-289, 339-341`). Chequeo [4]: `x == tgt*mask`. **OK.** La inferencia usa 12 máscaras (M1).
- **Sequential hybrid:** el entrenamiento hace lo que dice el paper. **La inferencia y evaluación no** (C2), y además usa 12 pases (M1).
- **RGS hybrid:** **OK.**

---

## Chequeos ejecutados

Todo en CPU, desde `DWMRI/` con `PYTHONPATH=src`. Scripts en `/tmp/drcnet_review/` y salidas en `*.out`. Sin entrenamiento real, sin GPU y sin descargas. Los arrays de D-Brain ya existían localmente en `tmp/paper_final_k16_dbrain_exports/arrays` y el b-matrix en `dbrain/`.

1. **Tests existentes:** `PYTHONPATH=src .venv/bin/pytest tests/test_drcnet_objective_modes.py tests/test_training_patch_subset.py -q` → **15 passed** en 4.1 s.
2. **`checks_main.py`**, con datos sintéticos (G=20, K=8) y el modelo real:
   - [1] Parámetros: K=1 → 103,042; K=5 → 106,498; K=10 → 110,818; K=15 → 115,138; **K=16 → 116,002**; K=24 → 122,914; K=30 → 128,098; FiLM K=16 → 120,546 (+3.92%). Formas: `(2,16,16³) → (2,1,16³)` y `(1,16,32,32,24) → (1,1,32,32,24)`. Sin BatchNorm.
   - [2] RGS: 0 fugas; χ² del índice target = 34.2 (19 g.l.; uniforme); fracción enmascarada 0.3001; canales de contexto = datos crudos y target = crudo·máscara (assert).
   - [3] Secuencial: inicios 0..12 = 0..G-K; targets 7..19; 7 = K-1 índices nunca son target.
   - [4] Angular: 7 canales (K-1), 0 violaciones. Espacial: `x == tgt*mask`.
   - [5] J-invariancia: (a) Δpred = 0 en el vóxel enmascarado; (a') Δpred = 0 en los 140 enmascarados; (b) Δpred = 3.1e-4 en el vóxel visible; (c) FiLM, Δpred = 0.
   - [6] Pérdida = media manual sobre `mask==0` (1.244214 = 1.244214); gradiente ≠ 0 exactamente donde `mask==0`; entrada = 0 en esos vóxeles.
   - [7] Inferencia RGS: el contexto nunca contiene el target; identidad en el último canal con p=0 reproduce los datos; 160 llamadas = G·N_c·⌈N_p/chunk⌉. Reproducible con `seed=None`: **False**; con seed explícito: True.
   - [8] Inferencia secuencial: G=60, K=16 → **15 volúmenes (0..14) devueltos como input ruidoso (25%)**.
   - [9] `fit_model` en un directorio reutilizado con otro `mask_p` → **0 épocas entrenadas** (pesos idénticos).
   - [10] `load_checkpoint` con un archivo inexistente → devuelve el modelo sin error.
3. **`checks_supervised.py`:** target devuelto = ruidoso (True), limpio (False).
4. **`checks_arrays.py`** (arrays exportados del paper, normalizados con `norm_params.npy`):
   - Input ruidoso: PSNR-ROI 20.01 dB.
   - DRCNet RGS: **26.89 dB** con rescale+clip (paper: 26.93, MSE-ROI 0.002044 vs 0.00203) y 26.15 dB con solo clip.
   - Secuencial implícito en 45 volúmenes: 26.02 dB; RGS en los mismos volúmenes: 26.96 dB; RGS + 15 volúmenes ruidosos: 23.97 dB.
   - ROI DTI de `run.py`: 1,454,063 vóxeles (92.4%) frente al ROI de imagen: 506,452.
5. **`checks_dti_exact.py`** (`paper_eval.dti_metrics.compute_dti_maps` sin máscara, como `run.py`; DIPY 1.12.1):

| Brazo | FA-MAE, ROI DTI de `run.py` | FA-MAE, ROI de imagen |
| --- | --- | --- |
| DRCNet RGS | 0.2277 | 0.0758 |
| RGS + 15 volúmenes ruidosos | 0.2230 | 0.0842 |
| MP-PCA (alineado) | 0.1823 | 0.0676 |
| Input ruidoso | 0.2124 | 0.0900 |

   La ruta `mppca_run`, desalineada, da para MP-PCA un FA-MAE de 0.1107.
6. **`checks_bmatrix.py`:** traza(columnas 0, 3, 5) = 2500 exacto; reconstrucción de rango 1 con error ≤ 1e-4; ángulo bvec del código vs g verdadero: media 44.2°, máximo 88.6°, 57/60 > 10°.
7. **`checks_dti_truetable.py`** (ROI de imagen):

| Tabla de gradientes | FA medio del GT | GT con FA > 0.3 | FA-MAE DRCNet | FA-MAE MP-PCA | FA-MAE ruidoso |
| --- | --- | --- | --- | --- | --- |
| Del código | 0.888 | 99.6% | 0.0758 | 0.0676 | 0.0900 |
| Correcta | 0.199 | 33% | **0.0348** | **0.0252** | **0.0464** |

**Limitaciones.** Los valores absolutos de FA/MD-MAE del paper no se reproducen con el DIPY local (ver C4). Las estimaciones de C2 usan la MSE agregada del CSV y suponen el ROI espacial común. No ejecuté las rutas de Restormer, 2D ni MD-S2S.

## Prioridad de arreglos (sin aplicar)

1. **CPU, sin GPU:** corregir los b-vectors (C3) y el ROI del DTI (C4) en todos los runners, incluido `mppca_run` (X1). Recalcular todos los FA/MD-MAE desde los arrays guardados y reescribir la narrativa de FA. Declarar el re-escalado por volumen (M2) y corregir el 3.4% → 3.9% (M5).
2. **Redacción inmediata:** re-etiquetar o eliminar las filas "supervised" (C1) y reescribir L677 y L389 + L417 (C2).
3. **GPU barata, solo re-inferencia en Lightning:** secuencial evaluado en volúmenes comunes o con convención de borde (C2); ensambles igualados (M1); inferencia con semilla (M4).
4. **Antes de Tier 1:** rutas por job y fallo duro ante un checkpoint ausente o existente (M3, M4). Corregir los paths de los jobs `*_seed_*_infer` y desacoplar `noise_seed`.
5. **GPU, re-entrenar:** supervised con targets limpios reales (C1) y FiLM con `q_t` correcto (C3), si se quieren conservar.
