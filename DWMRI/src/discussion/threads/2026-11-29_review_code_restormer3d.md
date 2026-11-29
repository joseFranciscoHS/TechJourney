# Revisión de código: Restormer3D + Hybrid RGS vs manuscrito

- **Fecha:** 2026-11-29
- **Commit revisado:** `1c7f0be` (`main`)
- **Manuscrito:** `paper/Sepulveda_dwmri_restormer.tex` (secciones Hybrid RGS Formulation, `alg:sampling`, Restormer Instantiation, Inference, Backbone Capacity and Spatial Dimensionality, FiLM, Implementation Details, Evaluation Metrics).
- **Alcance:** `src/restormer_hybrid_rgs/{data,fit,model,reconstruction,run}.py`, `config.yaml` (ruta 3D); `src/utils/{film_layer,eval_protocol,checkpoint,data,training_patch_subset,repro_seed,experiment_runtime}.py` y `src/paper_eval/dti_metrics.py` en lo que usa esta ruta; `experiments/rerun_k16_restormer3d_large.sh`, `experiments/rerun_k16_base.sh`, `experiments/paper_manifest_final.yaml`; registros en `tmp/*/registry.jsonl`.
- **Fuera de alcance:** rutas 2D (`restormer_arch_2d.py`, `model2d.py`, `run2d_hybrid.py`) y DRCNet, aunque varios hallazgos viven en utilidades compartidas y les afectan.
- **Modo:** solo lectura del repo. Scripts temporales en `/tmp/rv_r3d/`. Sin GPU, sin entrenamiento, sin descargas.

---

## Veredicto

El **núcleo de Hybrid RGS en la ruta Restormer3D está bien implementado y coincide con el paper**: muestreo de K índices distintos con el objetivo en el canal K-1, máscara Bernoulli p=0.3 solo en el canal objetivo con valor 0, pérdida MSE solo en vóxeles enmascarados, sin BatchNorm ni acoplamiento entre muestras del batch, y J-invariancia estructural verificada numéricamente en los sitios supervisados. La arquitectura y los conteos de parámetros (0.174M a 0.182M, 2.103M el large, FiLM +3.83%) coinciden **exactamente**. Toda la ruta Restormer se entrenó con lr = 4.5e-4.

Aun así, **el manuscrito no está listo para enviarse con sus números actuales**. Hay tres problemas críticos:

1. Las **métricas tensoriales de D-Brain (FA/MD/AD/RD-MAE) son inválidas en todas las tablas**, porque la tabla de gradientes se construye mal desde la B-matrix de ExploreDTI. Esto afecta a todos los métodos, no solo a Restormer.
2. La fila **"Restormer supervised" no usa objetivos limpios**: se entrena contra el objetivo **ruidoso**.
3. Los **jobs de inferencia sola evalúan una red aleatoria sin avisar**: la ruta del checkpoint es incorrecta y `load_checkpoint` se traga el error. Estos números no están en el paper, pero bloquea el Tier 1 (variabilidad por semilla).

A eso se suman problemas mayores de ROI, post-procesado no declarado, configuración del modelo large, reproducibilidad de la inferencia y la inferencia por teselas.

---

## Conformidad con el manuscrito (checklist)

| Afirmación del paper | Código / evidencia | Estado |
| --- | --- | --- |
| K índices distintos sin reemplazo; objetivo = último, canal K-1; t ∉ C_t | `data.py:243-247` (`rng.choice(G,K,replace=False)`); `target_channel=15` vía `--set`; registry: `tc=K-1` en todo el barrido de K | ✓ |
| Contexto barajado en cada paso | No hay barajado explícito; la tupla ordenada aleatoria ya tiene orden uniforme, así que la distribución es equivalente | ✓ (redacción, m5) |
| Máscara Bernoulli p=0.3 solo en el objetivo, vóxeles a 0, sin pasar la máscara a la red | `data.py:274-284`; P(masked) empírica = 0.300 | ✓ |
| Pérdida = MSE solo en vóxeles enmascarados | `fit.py:134-138` (`(1-mask)`, donde `mask=1` significa visible); verificado contra el cálculo manual y el gradiente | ✓ |
| Progresivo 32³/24³/16³, strides 8/6/4, 120 épocas por etapa | `config.yaml:14-28` | ✓ |
| Optimizador re-inicializado por etapa, pesos heredados | `run.py:226-231`; directorio de checkpoint distinto por etapa (`run.py:256`) | ✓ |
| Adam lr 4.5e-4, sin scheduler, AMP | `config.yaml:8,10-11`; registry `lr=0.00045` en **todos** los jobs Restormer | ✓ (ver C3 sobre `0.00044`) |
| Semilla 91021 (D-Brain) / 91022 (Stanford) | Solo vía `--set` en los scripts; el default de `config.yaml` es 42 | ✓ en scripts (m6) |
| 60% de submuestreo de patches por etapa (sembrado) | `training_patch_subset.py`; `--set dbrain.train.subset_fraction=0.6` | ✓ |
| Checkpoint = menor pérdida de entrenamiento de la etapa final | `fit.py:183-199` + `run.py:295-308` | ✓ |
| Batch Restormer3D 64/128/256 | Baseline ✓ (`config.yaml`). **Large: 24/24/64** (`rerun_k16_restormer3d_large.sh:120`) | ✗ large (M3) |
| Inferencia N_c=16 × N_p=12, promedio de predicciones completas | `reconstruction.py:216-443`; denominador `n_context*n_preds` correcto | ✓ |
| Inferencia por teselas, Gaussiana, patch 32, overlap 1 | `config.yaml:52-53`; `_create_blend_weights` | ✓ literal; Gaussiana prácticamente inerte (M5) |
| "Predicciones en chunks de cuatro" | `pred_chunk_size: null`, así que el chunk = n_preds (12/23) | ✗ (m2) |
| MDTA/GDFN en 3D, 3 niveles, anchos 12/24/48, bloques (1,2,2), heads (1,2,2), FFN 1.5, 2 bloques de refinamiento | `model.py`; `config.yaml:74-79` | ✓ |
| Conv 3D strided / transpuesta en lugar de PixelUnshuffle/Shuffle | `model.py:246-277` | ✓ |
| Sin residual global de entrada | `model.py:480-547` | ✓ |
| "Afín aprendida **seguida de** sigmoid/PReLU" | Código: Conv → PReLU → `γ·out+β` (afín **después** de la activación); β se inicializa en **1** | ✗ (m1) |
| ~0.178M (K=16); 0.174M (K=5) … 0.182M (K=30) | 177,883 / 174,319 / 175,939 / 180,475 / 182,419 | ✓ exacto |
| Large: embed 24, bloques (2,4,10), heads (1,2,4), FFN 2.66, refinamiento 4, ~2.10M | `--set` en `rerun_k16_restormer3d_large.sh:62-68`; 2,103,031 | ✓ arquitectura; ✗ "mismos ajustes de entrenamiento" (M3) |
| FiLM en 3 etapas, ~3.9% de overhead, init identidad | `model.py:338-349,512-532` (enc2, latent, dec2); 184,699 (+3.83%); `film_layer.py:24-31` | ✓ (pero vectores D-Brain erróneos, C1) |
| Todo en Tesla T4 15 GB | Large entrenado e inferido en **NVIDIA L4** (pico de 20.5 GB) | ✗ (M3) |
| DTI con DIPY **OLS** | `dti.TensorModel(gtab)` usa el default `fit_method='WLS'` (DIPY 1.12.1) | ✗ (m3) |
| FA-MAE sobre Ω_ROI^eval = {max_g X > 0.02} | ROI de DTI calculado sobre la GT en escala **física** con b0 incluidos: 92.4% del FOV vs 32.2% | ✗ (M1) |
| "Salidas recortadas a [0,1] para la evaluación" | Además hay un **re-escalado min–max por volumen** antes del clip (`rescale_mode=per_volume`) | ✗ no declarado (M2) |
| Referencias supervisadas "optimizadas contra objetivos limpios" | `fit.py:131-132` usa `noisy_target_volume` | ✗ (C2) |
| Determinismo del muestreador RGS | Entrenamiento ✓; **contextos de inferencia sin semilla** | ✗ inferencia (M4) |

---

## Hallazgos

### C1 — Crítico: tabla de gradientes D-Brain mal construida (B-matrix de ExploreDTI). Todas las métricas tensoriales de D-Brain son inválidas

- **Archivo:línea:** `src/utils/data.py:37-66` (`DBrainDataLoader.load_gradient_table`, en especial `:43-46`). Lo consumen `restormer_hybrid_rgs/run.py:471-477` (FiLM) y `:894-927` (DTI), además de `paper_eval/dti_metrics.py:107-125`, `paper_eval/baselines/mppca_*`, `drcnet_hybrid_rgs/run*.py`, `p2s/run.py` y `mds2s/run.py`.
- **Evidencia:**
  - El archivo `D_BRAIN_b2500_6_60_HCP_b_matrix.txt` usa el formato de ExploreDTI `[bxx, 2bxy, 2bxz, byy, 2byz, bzz]`. Lo verifiqué numéricamente: la traza `bxx+byy+bzz` vale 2500.000 ± 1e-4 en las 60 DWIs. Con `g = (√(bxx/b), ±√(byy/b), ±√(bzz/b))`, los términos cruzados se reproducen con un error máximo menor a 1e-4.
  - El código toma las **columnas 3,4,5 = (byy, 2byz, bzz)**, las normaliza y las usa como dirección del gradiente. El comentario dice "xy, xz, yz", lo cual también es incorrecto. El error angular frente a la dirección real es de **44.2° en promedio (mediana 41.9°, máximo 88.6°)**.
  - Ajuste DTI de la **GT limpia** de D-Brain (150k vóxeles del ROI, `/tmp/rv_r3d/check_bmatrix_fa.py`):

    | gtab | FA medio GT | FA p95 | frac(FA>0.4) | residuo rel. mediano | FA-MAE (ruidoso vs GT, σ=0.1) | MD-MAE |
    | --- | --- | --- | --- | --- | --- | --- |
    | Código | 0.723 | 1.000 | 0.81 | 1.00 | 0.2430 | 3735 |
    | Parseo ExploreDTI correcto | 0.216 | 0.718 | 0.215 | 0.16 | 0.2013 | 0.00135 mm²/s |

    Con el gtab del código, el tensor no explica la señal: el residuo es del 100%, el FA es inverosímil y el MD sale en miles. Los MD-MAE ≈ 3400–4650 "a.u." del paper son exactamente este síntoma.
- **Impacto en el paper:** se invalidan todas las columnas FA-MAE/MD-MAE de D-Brain en `tab:main_comparison`, `tab:sampling_ablations`, `tab:3d_vs_2d`, `tab:sigma_sweep` y `tab:film_ablation`, para **todos** los métodos (MP-PCA, P2S, MD-S2S, DRCNet, Restormer, 2D). También caen las conclusiones que dependen de ellas:
  - "MP-PCA gana en FA" y "la degradación de FA es la debilidad central";
  - "large empeora FA";
  - "Restormer-2D tiene el menor FA-MAE";
  - "FiLM empeora FA 16.3%";
  - la nota "diffusivity errors in arbitrary phantom units" (ver m4).

  Además, el FiLM de D-Brain está condicionado con vectores que **no** son la dirección física, de modo que la sección FiLM en D-Brain no prueba un "condicionamiento por dirección de gradiente". Las métricas de imagen (PSNR/SSIM) **no** se ven afectadas. Stanford usa los bvecs de DIPY y no se ve afectado.
- **Arreglo sugerido (no aplicado):** parsear la B-matrix como ExploreDTI (`b = bxx+byy+bzz`; `g` = autovector principal de la matriz simétrica `[[bxx,bxy,bxz],[bxy,byy,byz],[bxz,byz,bzz]]` con `bxy=col1/2`, etc.) y añadir un test unitario que reconstruya la B-matrix a partir de `(b, g)`. Después:
  1. re-evaluar DTI de todos los métodos (basta con las salidas guardadas o re-correr la inferencia, cuidando C3);
  2. re-entrenar los modelos FiLM de D-Brain;
  3. reescribir la narrativa de FA/MD.

  Como sanity check, la GT debe dar FA medio ≈ 0.2 y MD ≈ 1e-3 mm²/s.

### C2 — Crítico: "Restormer supervised" no se optimiza contra objetivos limpios

- **Archivo:línea:** `src/restormer_hybrid_rgs/fit.py:131-132` (`loss = mean((x_recon - noisy_target_volume)**2)`); `data.py:283` (`noisy_target_volume = window[tc]`, tomado de `data`); `run.py:192-209` (`data=noisy_data`; `clean_data=original_data` solo se usa para filtrar patches en `data.py:65-73`). El job es `paper_manifest_final.yaml:494-532` (`dbrain.train.supervised=true`).
- **Evidencia:** ninguna ruta pasa la GT como objetivo. En modo "supervised" la pérdida es MSE sobre **todos** los vóxeles contra el objetivo **ruidoso**, con la entrada enmascarada. En el 70% de vóxeles visibles la red puede copiar el valor ruidoso, así que se trata de un control "no ciego" propenso a la identidad, no de una cota supervisada.
- **Impacto en el paper:** la fila *Restormer supervised* (22.60 dB PSNR-ROI) de `tab:main_comparison` y el párrafo de la línea 676 ("optimized against clean D-Brain phantom targets"; "supervised models do not exceed…") son falsos tal como están escritos. Esto explica la anomalía señalada en la bitácora ("la cota supervisada queda por debajo del self-supervised"). Probablemente DRCNet tiene el mismo patrón; conviene que lo verifique el revisor de DRCNet.
- **Arreglo sugerido:** en modo supervisado, devolver desde el dataset el patch **limpio** del mismo índice objetivo (`clean_data_transposed[indices[-1], ...]`) y usarlo en la pérdida, y re-entrenar en GPU. Alternativa: re-etiquetar la fila como "control de pérdida no enmascarada contra objetivo ruidoso" y retirar la afirmación de supervisión limpia.

### C3 — Crítico (pipeline / Tier 1): los jobs de inferencia sola evalúan una red aleatoria sin aviso

- **Archivo:línea:** `src/utils/checkpoint.py:43-120`: si el archivo no existe, devuelve el modelo sin cargar con un log `info`; cualquier excepción (incluido un tamaño incompatible) se captura y devuelve el modelo sin cargar. `restormer_hybrid_rgs/run.py:709-742` (`strict=False`, sin comprobar el resultado). Rutas en `experiments/paper_manifest_final.yaml:4435,4458,4531,4556,4649,4666,4683,4700` y `experiments/checklist_pruebas_paper.md:163-189`.
- **Evidencia:**
  - `--checkpoint restormer_hybrid_rgs/checkpoints/dbrain/b2500/rgs_G60_K16/noise_rician_sigma_0.1/learning_rate_0.00044/best_loss_checkpoint.pth` no corresponde a ningún checkpoint producido, por tres razones:
    1. el lr de entrenamiento real es `0.00045` (registry);
    2. falta el segmento `_subset_f0p6` (`training_subset_checkpoint_segment`);
    3. falta el prefijo `--output-root` (`apply_output_root`).
  - Registry `tmp/paper_final_k16_out/registry.jsonl`: los jobs Restormer `*_seed_9103x_infer`, `gap_*_infer` e `inference_time_ctx*` dan **PSNR-ROI 10.9–15.2 dB** con estado `success`, frente a 23.1–23.4 dB del modelo entrenado. DRCNet `*_infer` da 9.5–15.5 dB, el mismo patrón vía la utilidad compartida.
  - Test en CPU: con archivo inexistente y con un checkpoint baseline cargado en el modelo large, ambos casos devuelven `epoch=0` y pesos sin tocar, **sin excepción**.
- **Impacto en el paper:** no encontré estos números en el `.tex` (grep), así que los resultados publicados no se ven afectados. Pero la tarea Tier 1 "variabilidad por semilla" de la bitácora usa exactamente estos comandos y produciría basura marcada como `success`. Lo mismo pasaría con cualquier re-evaluación de solo inferencia para arreglar C1/M1.
- **Respuesta a la pregunta del lr:** todos los entrenamientos Restormer3D registrados (headline, barrido de K, ablaciones, large, FiLM) usan **lr = 4.5e-4**, así que la afirmación del paper es correcta. `0.00044` es una errata en rutas de checkpoint de jobs de inferencia sola.
- **Arreglo sugerido:** en reconstrucción, `strict=True` y **lanzar** un error si el archivo no existe o hay `missing_keys`/`unexpected_keys`/tamaños incompatibles; registrar en el registry la época y la pérdida del checkpoint cargado. Corregir las rutas a `$OUT/restormer_hybrid_rgs/checkpoints/dbrain/b2500/rgs_G60_K16/_subset_f0p6/noise_rician_sigma_0.1/learning_rate_0.00045/best_loss_checkpoint.pth`.

### M1 — Mayor: el ROI de las métricas tensoriales no es el Ω_ROI^eval declarado

- **Archivo:línea:** `run.py:897-926` pasa `gt_xyzv` ya des-normalizado (escala física, con b0) a `try_compute_dti_errors`; `paper_eval/dti_metrics.py:146` hace `(gt_xyzv > 0.02).any(-1)`.
- **Evidencia:** el ROI de DTI tiene **1,454,063 vóxeles (92.4% del FOV)**, mientras que el ROI de imagen (DWI normalizada > 0.02) tiene **506,452 (32.2%)**. Un umbral de 0.02 en unidades físicas (con b0 de hasta ~7462) incluye casi todo el fondo.
- **Impacto:** FA/MD-MAE se promedian mayoritariamente sobre fondo o vóxeles casi vacíos, donde el FA es ruido puro, lo que contradice `eq:fa-mae` (línea 346). Se combina con C1.
- **Arreglo sugerido:** pasar explícitamente el mismo `roi_mask` de imagen (o una máscara cerebral o de sustancia blanca) a `compute_dti_errors`, re-evaluar y documentarlo.

### M2 — Mayor: post-procesado de evaluación no declarado (re-escalado min–max por volumen)

- **Archivo:línea:** `run.py:832-843` → `utils/eval_protocol.py:12-27` → `utils/data.py:227-262` (`rescale_mode="per_volume"`). Activado por `--set dbrain.reconstruct.rescale_to_01=true --set ...rescale_mode=per_volume` en `rerun_k16_base.sh:29` y en el large.
- **Evidencia:** cada volumen reconstruido se estira a [0,1] con **su propio** mínimo y máximo antes del PSNR/SSIM y antes de des-normalizar para DTI. El paper (línea 654) solo menciona el clip a [0,1].
- **Impacto:** cambia PSNR/SSIM. Es sensible a valores atípicos: un único vóxel caliente comprime todo el volumen. Además altera los cocientes S(g)/S0 que entran al DTI. Es consistente entre métodos si todos lo usan (MP-PCA usa `--rescale-mode per_volume` según el checklist), pero no está declarado.
- **Arreglo sugerido:** declararlo en Methods, o reportar también "solo clip" o un ajuste afín por mínimos cuadrados contra la GT como sensibilidad.

### M3 — Mayor: el large no comparte "los mismos ajustes de entrenamiento" ni el hardware declarado

- **Archivo:línea:** `experiments/rerun_k16_restormer3d_large.sh:113-128` (stages `batch_size` 24/24/64); `tmp/paper_final_k16_restormer3d_large/registry.jsonl` (`gpu_name: NVIDIA L4`, `peak_gpu_mem_mb: 20517`, 362.4 s/vol).
- **Evidencia:** el paper afirma (líneas 505 y 642-644) que baseline y large comparten los ajustes de entrenamiento, con batch 64/128/256 para Restormer3D, y que "todos los experimentos" se hicieron en una T4 de 15 GB (línea 660). El large usó batch 24/24/64 (≈2.7×, 5.3× y 4× más pasos de optimizador por época) y una L4. Su pico de 20.5 GB no cabe en una T4.
- **Impacto:** la diferencia de +2.51 dB se interpreta "primariamente como capacidad", pero está confundida con el tamaño de batch y el número de pasos de Adam. Los ratios de coste "≈2.9×" y "13.6×" comparan GPUs distintas (L4 vs T4).
- **Arreglo sugerido:** declarar los batch sizes del large en `tab:implementation_schedule` y la GPU L4 en Hardware. Re-medir el tiempo del large en T4 (solo inferencia, que cabe por teselas) o el del baseline en L4. Idealmente, añadir un control baseline con 24/24/64.

### M4 — Mayor: inferencia sin semilla y variabilidad entre corridas nominalmente idénticas

- **Archivo:línea:** `reconstruction.py:313` (`np.random.default_rng(seed)` con `seed=None`); `run.py:756-777` no pasa `seed`. Las máscaras usan la RNG global de torch.
- **Evidencia:**
  - En CPU, dos corridas con las mismas semillas globales dan salidas distintas (max |Δ| = 0.75 con una red aleatoria y N_c=2).
  - En el registry, cuatro jobs Restormer D-Brain con la misma configuración (K=16, p=0.3, σ=0.1, seed 91021, reproducible, subset 0.6) en el mismo lote (`paper_final_k16_out`: `k16_ablation`, `maskp_03`, `sigma_100`, `arch_compare_parity`) tienen PSNR-ROI 23.14–23.17 (estrecho) pero **FA-MAE 0.2186–0.2585** (amplio). El rerun canónico da 23.43 / 0.2238.
  - La gran inestabilidad del FA con un PSNR casi constante es coherente con un ajuste DTI roto (C1).
- **Impacto:** las comparaciones de FA en Restormer (FiLM +16.3%, large 0.2596 vs 0.2238, Restormer-2D 0.2232 vs 0.2238 "ligeramente menor") caen dentro de la dispersión observada entre repeticiones. El paper (línea 628) afirma determinismo del "Hybrid RGS gradient sampler", lo cual solo es cierto en entrenamiento.
- **Arreglo sugerido:** pasar `seed=settings.train.seed` (o un `reconstruct.seed`) a `reconstruct_dwis_rgs` y reportar media ± sd de las repeticiones. Tras arreglar C1/M1, volver a medir la dispersión del FA.

### M5 — Mayor (posible confusor de la comparación 2D vs 3D): inferencia por teselas

- **Archivo:línea:** `reconstruction.py:281-293` (padding reflect), `:338-346,430-437` (pesos), `:521-546` (Gaussiana); `config.yaml:52-53` (`patch_size: 32`, `overlap: 1`); `model.py:162-191` (MDTA global por tesela).
- **Evidencia (CPU, `/tmp/rv_r3d/check_tiled_inference.py`):**
  - (a) La normalización de pesos es **correcta**: un modelo constante da exactamente 1, y uno passthrough con `mask_p=0` reproduce los datos con error de 6e-8. Bordes y recorte están bien cubiertos.
  - (b) Con overlap=1, solo 2–4 planos por dimensión caen en más de una tesela (por ejemplo 4/128 y 3/96). La **ponderación Gaussiana es prácticamente inerte**: en la práctica es un teselado sin solape (pesos: centro 0.996, cara 0.27, esquina 0.02).
  - (c) MDTA calcula la atención de canales sobre toda la tesela, así que la predicción depende de la partición. Con una red aleatoria, tesela vs volumen completo difieren 6% en media (máx. 0.67). No detecté un salto en la costura con la red aleatoria (Δx en la costura 0.097 vs 0.116 en otras zonas); con el modelo entrenado no se puede concluir sin GPU o checkpoint.
  - (d) Hay desajuste de tamaño entre entrenamiento e inferencia: el checkpoint final sale de la etapa 16³, pero se infiere con teselas de 32³, lo que cambia las estadísticas de la atención MDTA.
  - (e) El padding reflect pone **copias espejo de vóxeles reales del objetivo dentro de la misma tesela** con máscaras independientes: en el 20.9% de los vóxeles de borde enmascarados, su copia espejo está visible. Afecta solo a 2–3 planos de las caras lejanas, que en D-Brain son fondo, así que el impacto numérico es despreciable. Aun así viola el estimador estricto `eq:strict-masked-inference` cerca del borde.
- **Impacto:** `eq:inference-ensemble` escribe `f_θ(z_t)` sobre el volumen completo. La línea 658 lo matiza, pero "Gaussian weighting" sugiere un mezclado que no ocurre. (c) y (d) son confusores no controlados del déficit de Restormer3D frente a Restormer-2D, que el paper atribuye a la dimensionalidad.
- **Arreglo sugerido:** una ablación de solo inferencia (con el checkpoint cargado correctamente, ver C3) con patch 16/24/48, overlap 8–16 y, si cabe, volumen completo, para ver cuánto cambia el PSNR-ROI. Documentar overlap=1. Usar padding con ceros o recortar las predicciones del área reflejada si se quiere el estimador estricto.

### m1 — Menor: orden e inicialización de la cabeza de salida

- `model.py:444-472,541-546`: Conv3d → PReLU (o Sigmoid) → `output_scale·out + output_shift`, con `output_shift` inicializado en **1.0**. El paper (líneas 268 y 272, y la tabla de notación) dice "afín seguida de activación".
- Con sigmoid, la salida inicial cae en (1, 2), fuera del rango de los datos. Todas las corridas reportadas usan PReLU (`config.yaml:73`), pero el paper dice "sigmoid or PReLU".
- **Arreglo:** corregir el texto ("activación seguida de afín γ_out, β_out; β_out se inicializa en 1"), indicar que se usó PReLU, o cambiar la inicialización a β=0.

### m2 — Menor: "chunks of four"

- `config.yaml:49,197`: `pred_chunk_size: null`, así que la ruta Restormer procesa N_p = 12/23 máscaras en un solo batch. Ningún script lo sobreescribe. Solo afecta a memoria y tiempo, no a los números. **Arreglo:** corregir el texto o fijar `pred_chunk_size=4`.

### m3 — Menor: OLS vs WLS

- `paper_eval/dti_metrics.py:34-37`: `TensorModel(gtab)` usa `fit_method='WLS'` por defecto (DIPY 1.12.1). El paper (línea 341) dice OLS. **Arreglo:** pasar `fit_method="OLS"` o corregir el texto.

### m4 — Menor (texto): la explicación de las unidades de MD es incorrecta

- Línea 348 y notas de las tablas: con b en s/mm², las difusividades de DIPY salen en mm²/s y son **invariantes al escalado de intensidad**. Los MD-MAE en miles no son "unidades arbitrarias del fantoma", sino el síntoma de C1 (y M1). **Arreglo:** reescribir tras corregir C1; se esperan valores del orden de 1e-4 a 1e-3 mm²/s.

### m5 — Menor (texto): "randomly permute C_t" en `alg:sampling`

- `data.py:243-244`: no hay barajado explícito. `rng.choice` sin reemplazo ya produce un orden uniformemente aleatorio, así que la distribución es idéntica. **Arreglo:** redactar "the draw order is already uniformly random; no extra permutation is needed".

### m6 — Menor: los defaults de `config.yaml` no reproducen el paper

- `config.yaml:5,42`: `seed: 42`, `subset_fraction: 1.0`; el protocolo del paper depende de los `--set` de los scripts (por ejemplo, los jobs `inference_time_*` corrieron con seed 42). **Arreglo:** alinear los defaults con el protocolo publicado.

### m7 — Menor: `Upsample3D` ignora `target_size`

- `model.py:264-277`: con dimensiones no divisibles por 4 falla el `cat` (verificado con 18³ → RuntimeError). El docstring y el `__main__` afirman que la interpolación lo maneja. No afecta a los tamaños usados (32/24/16, teselas de 32).

### m8 — Menor (teórico): normalización de Stanford

- `utils/data.py:124-146`: el min–max de Stanford se calcula sobre datos ruidosos que incluyen vóxeles que luego se enmascaran. Es una estadística global con fuga despreciable, pero no es estrictamente J-invariante. En D-Brain el min–max se calcula sobre la GT limpia antes de añadir ruido, sin fuga.

### m9 — Menor: `target_channel` manual

- `run.py:133`: no se deriva de K. La inferencia solo **avisa** si `target_channel != K-1` (`reconstruction.py:267-271`), y en ese caso enmascararía un canal de contexto y dejaría el objetivo visible. El registry confirma `tc=K-1` en todo el barrido de K, así que no afecta a los números. **Arreglo:** derivarlo o lanzar un error.

---

## J-invariancia (resumen)

- **Entrenamiento: ✓ verificado.** El objetivo nunca está en el contexto (los índices son distintos). Los vóxeles enmascarados valen exactamente 0. La normalización de D-Brain no mezcla valores ruidosos. No hay BatchNorm ni Dropout. LayerNorm opera por vóxel sobre canales. MDTA atiende sobre canales con estadísticas espaciales globales, pero como el valor enmascarado es 0 en la entrada, no puede filtrarse: perturbar un vóxel objetivo enmascarado deja la entrada idéntica y la predicción con Δ = 0 en **todos** los vóxeles. Perturbar un vóxel visible lejano sí cambia la predicción en vóxeles enmascarados (3.98e-6), lo cual es esperado y legítimo, porque solo entran valores de J^c. El batch es independiente (Δ = 0 en modo eval y train).
- **Inferencia:** como el paper ya admite, el promedio de predicciones completas no es estrictamente J-invariante. Hay una fuga adicional menor por el padding reflect (M5e) y una pequeña fuga global en Stanford (m8).

---

## Chequeos ejecutados

| # | Comando | Resultado |
| --- | --- | --- |
| 1 | `PYTHONPATH=src .venv/bin/pytest -q tests/test_experiment_runtime.py tests/test_training_patch_subset.py tests/test_drcnet_objective_modes.py` | 22 passed (9.5 s). No hay tests específicos de `restormer_hybrid_rgs`. |
| 2 | `.venv/bin/python /tmp/rv_r3d/check_model_jinv.py` | Params: K=5/10/16/24/30 → 174,319 / 175,939 / 177,883 / 180,475 / 182,419; large 2,103,031; FiLM 184,699 (+3.83%). Formas de entrada → salida OK para 32³/24³/16³ (baseline y large); 18³ falla. Sin BN/Dropout. Cabeza = Conv→PReLU→afín (β₀=1). J-inv: t∉C ✓; máscara replicada ✓; P(masked)=0.2996 (0.3000 sobre 200 muestras); (a) vóxel enmascarado perturbado: entrada idéntica, Δpred=0 en todo el volumen; (b) vóxel visible: Δpred=8.3e-3; pérdida = MSE manual en enmascarados ✓; gradiente ≠0 solo en enmascarados ✓; batch independiente ✓. |
| 3 | `.venv/bin/python /tmp/rv_r3d/check_tiled_inference.py` | Normalización exacta (const→1.000000); stitching exacto (6e-8); cobertura con overlap=1: 2–4 planos solapados por dimensión; fuga espejo por reflect 20.9%; tesela vs volumen completo 6% de diferencia media (red aleatoria); inferencia no reproducible con semillas globales fijas (Δmax=0.75). |
| 4 | `.venv/bin/python /tmp/rv_r3d/check_bmatrix_fa.py` (D-Brain local `dbrain/`, solo CPU) | B-matrix = ExploreDTI (traza 2500±1e-4; términos cruzados con error <1e-4); error angular del código 44° de media; FA/MD de la GT inverosímiles con el gtab del código (tabla en C1). |
| 5 | `.venv/bin/python /tmp/rv_r3d/check_ckpt_roi.py` | `load_checkpoint` con archivo faltante o tamaño incompatible: sin excepción, pesos aleatorios. ROI DTI 92.4% vs ROI imagen 32.2%. |
| 6 | Lectura de `tmp/*/registry.jsonl` (script Python inline) | lr=0.00045 en todos los Restormer; large: L4, batch 24/24/64, 2,103,031 params, 362.4 s/vol; jobs `*_infer` con PSNR-ROI 10.9–15.2; dispersión de FA-MAE 0.2186–0.2585 en repeticiones K16. |
| 7 | `rg` sobre `experiments/` y `paper/` | `0.00044` solo en rutas de `--checkpoint` (manifest y checklist); ningún override de `pred_chunk_size` ni de `output_activation`; los números `*_infer` no aparecen en el `.tex`. |
| 8 | `python -c "inspect.signature(dipy.reconst.dti.TensorModel.__init__)"` | `fit_method='WLS'` (DIPY 1.12.1); torch 2.11.0. |

---

## Prioridad sugerida (antes de enviar)

1. **C1 + M1** (sin GPU para los métodos clásicos; inferencia o re-evaluación DTI para las redes): corregir el gtab y el ROI y re-evaluar FA/MD de **todos** los métodos de D-Brain. Reescribir la narrativa de FA, MD, MP-PCA y FiLM.
2. **C3** antes de cualquier job de solo inferencia o de Tier 1 (fail-fast en la carga y rutas correctas).
3. **C2:** re-entrenar las referencias supervisadas con GT limpia (GPU) o re-etiquetar la fila.
4. **M2–M5 y menores:** declarar el post-procesado, la configuración del large y el hardware; sembrar la inferencia; hacer la ablación de teselas; corregir el texto de la cabeza de salida, chunks, OLS y unidades.

> Nota: siguiendo la instrucción de esta revisión, no se modificaron archivos del repo salvo este reporte; la bitácora `experiments/tesis_cierre_progreso.md` **no** se actualizó.
