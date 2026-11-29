# Revisión de código: backbones 2D (Plain-CNN-2D, Res-CNN-2D, Restormer-2D) vs manuscrito

- **Fecha:** 2026-11-29
- **Alcance:** `src/drcnet_hybrid_rgs/{model2d,data2d,reconstruction2d,run2d_hybrid,run2d,fit}.py`, `src/restormer_hybrid_rgs/{model2d,restormer_arch_2d,run2d_hybrid,run2d,fit}.py`, ambos `config.yaml`, utilidades compartidas (`utils/data.py`, `utils/eval_protocol.py`, `utils/training_patch_subset.py`, `paper_eval/dti_metrics.py`), `experiments/paper_manifest_final.yaml`, `experiments/checklist_pruebas_paper.md`, registries locales en `tmp/`.
- **Manuscrito:** `paper/Sepulveda_dwmri_restormer.tex` (Hybrid RGS formulation, `alg:sampling`, "Two-Dimensional Backbones…", "Backbone Capacity and Spatial Dimensionality" / `tab:3d_vs_2d`, Inference, Implementation Details).
- **Restricciones:** sin modificar código, sin GPU, sin entrenamiento, sin datos reales. Scripts de prueba en `/tmp`.

## Veredicto

Los números de `tab:3d_vs_2d` para las filas 2D (PSNR-ROI, SSIM-ROI, FA-MAE, MD-MAE, params, tiempo) **coinciden exactamente con los registries** de lo que se corrió, y la construcción de J-invariancia en el camino 2D es **correcta** (verificada numéricamente). Sin embargo, **la descripción del protocolo 2D en el manuscrito es falsa en dos puntos con impacto en las conclusiones**. Primero, Res-CNN-2D y Restormer-2D se reconstruyeron con \(N_p=5\), no con 12. Segundo, ningún modelo 2D usa el schedule progresivo 32/24/16. Por eso las cifras de costo (3.9 s, 26.7 s, speedup 4.7×, 13.6×, "Res-CNN-2D el más rápido") están infladas a favor de 2D, y la comparación Restormer-2D vs Restormer3D **no es "controlada"** en el sentido que afirma el texto. Además, el job de Plain-CNN-2D **no es reproducible con HEAD** (lanza `TypeError`). Recomendación: re-inferir Res-CNN-2D y Restormer-2D con \(N_p=12\) (es barato: `--skip-train` con los checkpoints existentes) y corregir el texto sobre el schedule (o bien implementar el schedule progresivo en 2D y re-entrenar).

## Mapeo etiqueta → código (explícito)

| Etiqueta en el paper | `job_id` (manifest/registry) | Entrypoint | Clase | Params (registry / CPU) | \(N_c \times N_p\) usado |
| --- | --- | --- | --- | --- | --- |
| **Plain-CNN-2D** | `drcnet_dbrain_2d_rgs_k16_ablation` | `python -m drcnet_hybrid_rgs.run2d_hybrid` | `drcnet_hybrid_rgs.model2d.DenoiserNet2D` | 14,241 (0.0142M) | 16 × **12** |
| **Res-CNN-2D** | `restormer_dbrain_2d_rgs_k16_ablation` | `python -m restormer_hybrid_rgs.run2d_hybrid` (backbone por defecto `res_cnn_2d`) | `restormer_hybrid_rgs.model2d.ResCNN2D` (en la corrida del 2026-05-16 esta misma clase se llamaba `Restormer2D` dentro de `model2d.py`) | 14,916 (0.0149M) | 16 × **5** |
| **Restormer-2D** | `restormer_dbrain_restormer2d_rgs_k16_ablation` | `python -m restormer_hybrid_rgs.run2d_hybrid --set dbrain.model.backbone=restormer_2d` | `restormer_hybrid_rgs.restormer_arch_2d.Restormer2D` | 148,867 (0.1489M) | 16 × **5** |
| Restormer3D (ref.) | `restormer_dbrain_rgs_final` | `restormer_hybrid_rgs.run` | `restormer_hybrid_rgs.model` | 177,883 (0.178M) | 16 × 12 |

Notas de confusión de etiquetas: el job "drcnet 2d" **no** es DRCNet; es Plain-CNN-2D, y el registry lo marca `architecture: "drcnet"`. El job "restormer 2d" sin override de backbone **no** es Restormer; es Res-CNN-2D. El texto del paper sí aclara que ninguno de los dos es un port.

Registries de origen: `tmp/paper_final_k16_out/registry.jsonl` (Plain-CNN-2D y Res-CNN-2D, 2026-05-16) y `tmp/paper_final_k16_restormer2d_ablation/registry.jsonl` (Res-CNN-2D re-run y Restormer-2D, 2026-07-14). PSNR-ROI 27.1097 / 26.4355 / 25.2457, tiempos 4.678 / 3.874 / 26.6 s por volumen, FA-MAE 0.2296 / 0.2309 / 0.2232 y MD-MAE 3435 / 3432 / 3447. Todos coinciden con la tabla.

---

## Hallazgos

### C1 — crítico: Res-CNN-2D y Restormer-2D evaluados con \(N_p=5\), no con \(N_p=12\)

- **Archivo:línea:** `experiments/paper_manifest_final.yaml:880-881` (Res-CNN-2D) y `:924-925` (Restormer-2D) fijan `dbrain.reconstruct.n_preds=5`. El de Plain-CNN-2D (`:838-839`) usa 12. Lo mismo aparece en `experiments/checklist_pruebas_paper.md:92,94` y `experiments/rerun_k16_restormer2d_ablation.sh:40,68`.
- **Evidencia:** los registries guardan `inference_config: {n_context_samples: 16, n_preds: 5}` en todas las corridas de Res-CNN-2D y Restormer-2D, y `n_preds: 12` en Plain-CNN-2D y en todos los modelos 3D. El manuscrito afirma \(N_p=12\) para D-Brain "unless otherwise stated" (`tex:320`, `tex:657`, caption de `fig:hybrid_rgs_pipeline` en `tex:153`), y `tab:3d_vs_2d` no dice otra cosa. Ningún script ni nota justifica el 5.
- **Impacto en números del paper:**
  - **Tiempo.** Son 80 pasadas en vez de 192, unas 2.4× menos. Medido en CPU con la función real `reconstruct_dwis_rgs_2d`, el cociente t(\(N_p\)=12)/t(\(N_p\)=5) es 2.50 en Res-CNN-2D y 3.19 en Restormer-2D. Escalando de forma lineal, Res-CNN-2D pasaría de 3.9 a ≈9.3 s y Restormer-2D de 26.7 a ≈64 s o más. Con eso cambian varias cosas:
    - el speedup Restormer3D/Restormer-2D baja de "4.7×" (`tex:506`) a ≈2×;
    - el cociente large Restormer3D / Restormer-2D baja de "13.6×" (`tex:508`) a ≈5.7×;
    - el negrito de Time/vol (Res-CNN-2D, 3.9 s) pasaría a Plain-CNN-2D (4.7 s);
    - el rango "3.9 s for Res-CNN-2D" de `tex:661` y la frase de `tex:512` dejan de ser ciertos;
    - `fig:accuracy_cost_pareto` hereda el error.
  - **Calidad.** El ensemble Monte Carlo tiene más varianza con 80 miembros que con 192. Lo esperable es que el PSNR-ROI/SSIM-ROI de Res-CNN-2D y Restormer-2D esté ligeramente **subestimado**, lo cual es conservador para 2D. El efecto no se puede cuantificar sin GPU. Esto también contamina la comparación Plain-CNN-2D (192 pasadas) vs Res-CNN-2D (80 pasadas).
- **Arreglo sugerido (no aplicado):** re-inferir ambos modelos con `--skip-train` y `--set dbrain.reconstruct.n_preds=12`, usando los mismos overrides del manifest (incluidos `subset_fraction=0.6` y el `backbone`, que definen la ruta del checkpoint) y un `--output-root` nuevo para no sobrescribir. Después, actualizar la tabla, los speedups, `tex:661` y la figura Pareto. Como alternativa, declarar \(N_p=5\) explícitamente en la tabla y no comparar tiempos con los modelos de \(N_p=12\).

### C2 — crítico: los modelos 2D **no** usan el schedule progresivo in-plane (32/24/16, strides 8/6/4)

- **Archivo:línea:**
  - `src/drcnet_hybrid_rgs/run2d_hybrid.py:136-147`: un solo `TrainingDataSet2D` con `patch_size`=32 y `step`=8.
  - `:197-212`: un solo `fit_model` con `num_epochs`=360.
  - `src/restormer_hybrid_rgs/run2d_hybrid.py:192-204` y `:326-338`: idéntico.
  - `train.progressive` solo se **lee para el payload** (`drcnet run2d_hybrid.py:420-422`, `restormer run2d_hybrid.py:610-614`) y por eso el registry dice `progressive_enabled: True`, lo cual engaña.
  - En contraste, 3D usa `fit_progressive` (`src/restormer_hybrid_rgs/run.py:143-292`): dataset nuevo por etapa, Adam re-inicializado y filtrado de fondo.
- **Evidencia:** lo anterior es lectura directa del código. El código 2D de datos/recon/modelo no cambió desde la corrida (`git diff d153570 HEAD` vacío en esos archivos). El driver registró 1242 s para Plain-CNN-2D, consistente con 360 × 2.25 s/epoch más ≈281 s de inferencia, en una sola etapa.
- **Lo que afirma el paper:** "All 2D backbones use the same … progressive in-plane patch schedule" (`tex:306`), "The 2D architectures use the corresponding in-plane patch sizes and strides" (`tex:632`) y el caption de `tab:implementation_schedule` (`tex:636`). Las tres afirmaciones son falsas.
- **Impacto:** los números siguen siendo válidos para lo que se corrió, pero el protocolo descrito no lo es. Hay dos consecuencias:
  - La comparación Restormer-2D vs Restormer3D difiere en schedule, tamaño del último parche (32² vs 16³), re-init del optimizador, filtrado de fondo (M2), inferencia (M3) y \(N_p\) (C1). Por eso no "aísla la dimensionalidad" (`tex:306`, `tex:502`, `tex:506`).
  - El presupuesto de entrenamiento no está emparejado ni reportado. En 2D son 9,734 muestras/epoch (16,224 × 0.6): Plain-CNN-2D hace 77 pasos/epoch (≈27.7k en total) y Res-CNN-2D/Restormer-2D hacen 153 pasos/epoch (≈55k en total). En 3D las etapas tienen como máximo 1,521 / 4,212 / 17,661 parches sin filtrar, antes del 0.6.
- **Arreglo sugerido:** (a) corregir el texto: "the 2D backbones are trained in a single stage with 32×32 in-plane patches (stride 8) for 360 epochs", con su batch size, y moderar "controlled" a "approximately capacity-matched, protocol differs in …"; o (b) implementar el schedule progresivo en `run2d_hybrid` (por ejemplo, reutilizar el bucle de `fit_progressive` con `TrainingDataSet2D`) y re-entrenar. Además, que el payload registre el schedule realmente ejecutado.

### M1 — mayor: Plain-CNN-2D no es reproducible con HEAD (`TypeError`)

- **Archivo:línea:** `src/drcnet_hybrid_rgs/fit.py:162` llama `model(x, orientation_info=orientation_info)`, pero `src/drcnet_hybrid_rgs/model2d.py:22` define `def forward(self, x)`.
- **Evidencia:**
  - El chequeo [2] (abajo) da `TypeError: DenoiserNet2D.forward() got an unexpected keyword argument 'orientation_info'`.
  - El kwarg entró en `14ad4b7` (2026-05-30). La corrida reportada fue del 2026-05-16 con `d153570`, donde `fit.py:134` era `model(x)` y la pérdida ya era masked MSE `(1 - mask)`.
  - El **mismo error** se produjo en Lightning el 2026-07-11 con `ResCNN2D` (registry `failed`, mismo mensaje) y se corrigió solo en el lado Restormer (`3329212`). `DenoiserNet2D` quedó sin arreglar.
- **Impacto:** no cambia los números publicados, pero el job `drcnet_dbrain_2d_rgs_k16_ablation` falla en el primer batch, así que la fila con mejor PSNR-ROI de la tabla no se puede reproducir ni re-inferir con el código actual. Con `--skip-train`, la reconstrucción sí funciona porque llama `model(inp_b)` sin kwargs.
- **Arreglo sugerido:** `def forward(self, x, orientation_info=None): del orientation_info; return self.body(x)` en `DenoiserNet2D`, más un test de humo `fit_model × {DenoiserNet2D, ResCNN2D, Restormer2D}` en `tests/`.

### M2 — mayor: sin filtrado de parches de fondo en 2D

- **Archivo:línea:** `src/drcnet_hybrid_rgs/data2d.py:50-63` construye las coordenadas sin `clean_data` ni umbral. Los `run2d_hybrid` no pasan la referencia limpia. En 3D: `src/restormer_hybrid_rgs/data.py:65-73` (descarta `max(clean_patch) <= 0.02`).
- **Evidencia:** `TrainingDataSet2D` no tiene parámetro de filtrado. Entran todos los cortes z (96) y todas las posiciones, incluidos los cortes y parches 100 % fondo.
- **Paper:** `tex:94` y `tex:652` declaran el filtrado para la construcción del dataset de D-Brain, sin excepción para 2D.
- **Impacto:** cambia la distribución de entrenamiento: muchas muestras de fondo y, con `subset_fraction=0.6`, una fracción menor de tejido. Es otro confounder no reportado de 2D vs 3D; su dirección es desconocida.
- **Arreglo sugerido:** añadir el filtrado por `max(clean_patch_2d) <= 0.02` (u Otsu) a `TrainingDataSet2D`, o declarar explícitamente que 2D no filtra.

### M3 — mayor: protocolo de inferencia distinto entre Restormer-2D y Restormer3D

- **Archivo:línea:**
  - `src/drcnet_hybrid_rgs/reconstruction2d.py:74-100`: cortes completos de 128×128, fp32, sin `autocast`.
  - 3D: `src/restormer_hybrid_rgs/reconstruction.py:216-226` y siguientes (tiles de 32³, overlap 1, blending gaussiano, AMP según `config.yaml:46,52-53`).
- **Evidencia:** Restormer-2D se entrena con 32×32 y se infiere sobre 128×128, es decir con 16× más tokens. MDTA es atención transpuesta que agrega sobre todo \(H\times W\), así que hay un desajuste de extensión espacial entre entrenamiento y test, el problema conocido de Restormer a resoluciones distintas. Restormer3D, en cambio, infiere en tiles del tamaño de entrenamiento de la etapa 1.
- **Impacto:** es un confounder adicional de calidad (dirección incierta) y de tiempo (fp32 vs AMP; batch = \(N_p\) × 96 cortes) en la comparación "controlada". No afecta la J-invariancia.
- **Arreglo sugerido:** reportarlo, o evaluar Restormer-2D también con tiles de 32×32 para aislar el efecto.

### m1 — menor: etiquetas, metadatos y documentación confusos

- **Etiquetas:** el `job_id` "drcnet_*" y `architecture: "drcnet"` corresponden a Plain-CNN-2D, y el docstring de `drcnet_hybrid_rgs/run2d_hybrid.py:1-6` dice "DRCNet 2D". El job "restormer_dbrain_2d_*" corresponde a Res-CNN-2D, y al momento de la corrida su clase se llamaba `Restormer2D`.
- **Payload:** el registry dice `progressive_enabled: True` (ver C2) y no registra `subset_fraction`, `pred_chunk_size` ni `slice_chunk_size`.
- **Checklist:** `checklist_pruebas_paper.md:90,92` omite `subset_fraction=0.6`, que sí está en el manifest (`:827`, `:869`) y estaba ya el 2026-05-16 (verificado en `d153570`).
- **Arreglo:** renombrar los `job_id` y los campos `architecture`/`backbone` del payload (`plain_cnn_2d`, `res_cnn_2d`), registrar la configuración efectiva y sincronizar el checklist.

### m2 — menor: precisión descriptiva de las arquitecturas

- **Plain-CNN-2D** (`drcnet_hybrid_rgs/model2d.py:14-20`): tiene 3 Conv2D pero solo **2** PReLU; la última conv es lineal. El caption "three Conv2D+PReLU layers" (`tex:287`) debería decir "three Conv2D layers with PReLU between them".
- **Res-CNN-2D:** `num_blocks = sum([1,2,2]) = 5` y `dim=12` se heredan del config de Restormer (`restormer run2d_hybrid.py:262-281`). Es un acoplamiento implícito y el default del código es `dim=16` si falta la clave. No tiene activación de salida ni scale/shift, a diferencia de los modelos 3D.
- **Restormer-2D:** es una adaptación de **3 niveles** (el original tiene 4), sin residual global, K→1 y con scale/shift más PReLU (`restormer_arch_2d.py:1-16`). Decir "follows the original two-dimensional formulation" (`tex:280`, `tex:502`) es demasiado fuerte; `tex:298` es más preciso. El conteo 0.149M vs 0.178M (−16 %) sí respalda "approximately capacity matched".

### m3 — menor: batch sizes distintos entre los dos CNN 2D

Plain-CNN-2D usa batch 128 (`drcnet config.yaml:11`) y Res-CNN-2D/Restormer-2D usan 64 (`restormer config.yaml:9`). Con 360 epochs, Res-CNN-2D recibe unos 2× más pasos de optimizador (≈55k vs ≈27.7k). La comparación Plain vs Res no está emparejada en presupuesto. El paper solo dice "architecture-specific batch sizes".

### m4 — menor: normalización incorrecta en `reconstruct_dwis_sequential_sliding_k_2d` (no usada en el paper)

- **Archivo:línea:** `src/drcnet_hybrid_rgs/reconstruction2d.py:192-194`, `:198-201`. `pred_counts` suma `pred_chunk * slice_chunk`, pero `sum_preds` solo suma sobre predicciones, así que la salida queda dividida por \(N_p \cdot Z\).
- **Evidencia:** el chequeo [5] da que un modelo constante 1 produce 0.3333 con \(Z=3\) (debería dar 1.0). Además, solo cubre \(V-K+1\) volúmenes; el resto se devuelve como la entrada ruidosa.
- **Impacto:** ninguno en el paper (todas las filas 2D usan RGS). Una ablación 2D secuencial quedaría mal escalada; `rescale_mode=per_volume` lo enmascararía en las métricas de imagen, pero no en DTI.
- **Arreglo:** `pred_counts[global_target] += float(pred_chunk)` una sola vez por pasada sobre todos los cortes, o acumular por corte.

### m5 — menor: robustez de la carga de checkpoints

`model.load_state_dict(..., strict=False)` se ejecuta y, si el `.pth` no existe, el código sigue en silencio con el modelo en memoria (`drcnet run2d_hybrid.py:219-227`, `restormer run2d_hybrid.py:344-352`). Con `--skip-train` y una ruta equivocada (por ejemplo, olvidar `subset_fraction=0.6` o el `backbone`, que cambian la ruta), se evaluarían pesos aleatorios sin aviso. Además, `fit_model` reanuda desde `latest_checkpoint.pth` si existe; así, la "re-run" de Res-CNN-2D del 2026-07-14 (`sec_per_epoch=0.004`) no re-entrenó, y la coincidencia de PSNR no es una réplica independiente. **Arreglo:** `strict=True`, error explícito si falta el checkpoint y registrar la ruta y el epoch cargados.

### m6 — menor: redacción de `alg:sampling`

El algoritmo dice "randomly permute the entries of \(C_t\)". El código no permuta de forma explícita (`data2d.py:97`, `reconstruction2d.py:71-72`), pero `rng.choice(G, K, replace=False)` ya devuelve una tupla ordenada uniforme, así que la distribución es equivalente. En inferencia el contexto se muestrea de `others` y el target se concatena al final. Se puede dejar o anotar "(equivalently, the draw order is already uniformly random)".

### Nota compartida (no específica de 2D): ROI de DTI

El ROI de DTI se calcula sobre la GT **des-normalizada** con umbral 0.02 (`drcnet run2d_hybrid.py:315-317`; `paper_eval/dti_metrics.py:146` para Restormer 2D y para todo 3D). En unidades crudas (máximo de b0 = 7462, máximo de DWI ≈ 724–808, según `tmp/paper_final_shared_npy/norm_params.npy`), eso equivale a "cualquier vóxel > 0", un ROI más amplio que el de imagen (normalizado > 0.02). Es consistente entre métodos, pero conviene describirlo en Evaluation Metrics.

---

## Lo que sí coincide con el manuscrito (verificado)

- **Muestreo RGS:** `rng.choice(60, 16, replace=False)`, target = `indices[15]` (canal \(K-1\)), \(t\notin C_t\), tanto en entrenamiento (`data2d.py:97`) como en inferencia (`reconstruction2d.py:66,71-72`). Es la misma lógica que el dataset 3D (`restormer_hybrid_rgs/data.py:244`). Solo entran los 60 DWI; los b0 quedan excluidos (`run2d_hybrid.py:129`).
- **Máscara:** Bernoulli con \(p=0.3\) y reemplazo por cero, solo en el canal target (`data2d.py:111-118`; inferencia `reconstruction2d.py:83-96`). Convención: el `mask` del código es la máscara de **visibles** (\(=1-m\) del paper). La pérdida usa `(1 - mask)`, es decir los enmascarados (`drcnet fit.py:24-28`, `restormer fit.py:133-138`), lo que coincide con la ecuación `eq:rgs-loss`.
- **Optimizador:** Adam con lr \(4.5\times10^{-4}\) y `scheduler=None` en ambos `run2d_hybrid`. Semilla 91021, `subset_fraction=0.6` (manifest).
- **Procesamiento por cortes:** cortes axiales independientes; no hay contexto through-plane ni en entrenamiento ni en inferencia.
- **Evaluación:** \(N_c=16\); `rescale_to_01` per-volume, clip a \([0,1]\), ROI GT > 0.02 y des-normalización DTI con `norm_params` por volumen. Son las mismas funciones que en 3D (`apply_reconstruction_eval_protocol`, `invert_normalization`).
- **Restormer-2D:** anchos 12/24/48, bloques (1,2,2), heads (1,2,2), FFN 1.5, refinement 2, MDTA/GDFN 2D y PixelUnshuffle/PixelShuffle. `output_shift` se inicializa en 1, igual que en 3D (`restormer_hybrid_rgs/model.py:472`).
- **Res-CNN-2D:** embedding conv, 5 bloques residuales Conv–GELU–Conv y proyección a 1 canal.

## J-invariancia en el camino 2D

No se encontraron fugas.

- **Entrada:** el valor ruidoso de un píxel enmascarado del target no entra al tensor de entrada (queda en cero) y el volumen target completo no está en el contexto. La predicción en ese píxel no puede depender de él, sea cual sea la arquitectura.
- **Normalización:** para D-Brain, la normalización min–max por volumen se calcula sobre la referencia limpia **antes** de añadir el ruido (`utils/data.py:79-90`), así que no mezcla valores ruidosos enmascarados.
- **Arquitectura:** LayerNorm es por token sobre canales; MDTA, PixelUnshuffle y PixelShuffle solo reordenan o mezclan features derivadas de la entrada ya enmascarada. El reflect-pad no se activa para 16/24/32/128, y aun activo refleja la entrada enmascarada. No hay BatchNorm, así que no hay mezcla entre muestras del batch.
- **Ensamblado:** cada corte se procesa por separado.
- **Inferencia:** con \(N_c=N_p=1\) es J-invariante en los vóxeles enmascarados. El ensemble completo **no** es estrictamente J-invariante, como el paper ya declara (`eq:strict-masked-inference`).

---

## Chequeos ejecutados

Todos en CPU desde `DWMRI/`, con `PYTHONPATH=src WANDB_MODE=disabled`.

1. **Tests existentes aplicables:** `.venv/bin/pytest -q tests/test_drcnet_objective_modes.py tests/test_training_patch_subset.py tests/test_experiment_runtime.py` → **22 passed** (12.9 s). No existen tests específicos de los modelos o el pipeline 2D.
2. **Script `/tmp/review2d_checks.py`** (`.venv/bin/python /tmp/review2d_checks.py`, ≈8 min):
   - **[1] Parámetros y shapes con K=16:**
     - `DenoiserNet2D`: 14,241 parámetros.
     - `ResCNN2D(dim=12, num_blocks=5, bias=False)`: 14,916.
     - `Restormer2D` (config del repo): 148,867.
     - Las salidas son `(B,1,H,W)` para 16², 24², 32², 128² y 30×31.
   - **[2] Compatibilidad de `fit_model` (1 epoch sintético):** drcnet `fit_model` + `DenoiserNet2D` → **FAIL** `TypeError … 'orientation_info'`. restormer `fit_model` + `ResCNN2D` → OK; + `Restormer2D` → OK.
   - **[3] J-invariancia en el camino de entrenamiento real (`TrainingDataSet2D`, array sintético 32×32×3×20, K=16, semilla fija):**
     - target \(t\notin C_t\), canales de contexto sin máscara, píxeles enmascarados = 0;
     - el set de la pérdida `(1-mask)` coincide **exactamente** con los píxeles enmascarados, y `_masked_mse` y la fórmula inline de Restormer igualan la media manual (error 1.2e-7);
     - **(a)** perturbar el valor ruidoso de un píxel **enmascarado** del target deja la entrada idéntica (bit a bit) y |Δpred| en ese píxel = **0.00** en los 3 modelos (el target de la pérdida sí cambia, como debe);
     - **(b)** perturbar un píxel **visible** cambia la entrada y |Δpred| = 5.2e-3 / 3.9e-3 / 7.3e-3 (Plain / Res / Restormer-2D);
     - **(c)** perturbar otro corte z del target deja la entrada idéntica (independencia entre cortes).
   - **[4] Camino de inferencia (`reconstruct_dwis_rgs_2d`):**
     - con datos constantes por volumen, en 0 de las muestras registradas aparece el valor del target dentro de algún canal de contexto;
     - con \(N_c=N_p=1\), perturbar un vóxel enmascarado en esa realización da |Δrecon| = **0.00**;
     - con \(N_c=4, N_p=5\) da |Δrecon| = 5.0e-3 (ensemble no estricto, como declara el paper).
   - **[5] Secuencial 2D:** un modelo constante 1 produce 0.3333 con \(Z=3\) (debería dar 1.0), lo que confirma m4.
   - **[6] Costo vs \(N_p\)** (V=20, 64×64×8, \(N_c=2\)): Res-CNN-2D 7.78 s → 19.47 s (×2.50); Restormer-2D 98.9 s → 315.3 s (×3.19). La razón ideal es 2.40.
   - **[7] Presupuesto 2D:** 16,224 muestras/epoch antes del subset y 9,734 después. Son 77 pasos/epoch (batch 128) o 153 pasos/epoch (batch 64), es decir 27,720 o 55,080 pasos en 360 epochs. Los parches 3D sin filtrar por etapa son 1,521 / 4,212 / 17,661.
3. **Registries y procedencia:**
   - Se extrajeron todas las entradas 2D y 3D de `tmp/*/registry.jsonl`, que confirman \(N_p\), parámetros, tiempos y métricas.
   - `driver_events.jsonl`: Plain-CNN-2D tardó 1242 s.
   - Se revisaron los commits `d153570` (estado del código en la corrida del 2026-05-16), `14ad4b7` (introduce `orientation_info`) y `3329212` (fix solo en Restormer).
   - La versión histórica del manifest (`git show d153570:…paper_manifest_final.yaml`) confirma `subset_fraction=0.6` y `n_preds=12` para Plain-CNN-2D.

## Acciones sugeridas (por prioridad; ninguna aplicada)

1. **GPU (Lightning), barato:** re-inferir Res-CNN-2D y Restormer-2D con `--skip-train`, `n_preds=12` y un `--output-root` nuevo. Actualizar `tab:3d_vs_2d`, speedups, `tex:661` y la figura Pareto.
2. **Texto:** corregir el schedule 2D (C2), el filtrado (M2) y el protocolo de inferencia (M3). Moderar "controlled / isolate spatial dimensionality" en `tex:306`, `tex:502`, `tex:506` y `tex:510`.
3. **Código:** firma de `DenoiserNet2D.forward` (M1), test de humo de `fit_model` con los tres backbones 2D, `strict=True` más un error si falta el checkpoint (m5) y payload del registry fiel a lo ejecutado (m1).
4. **Opcional:** schedule progresivo y filtrado en 2D, y re-entrenar las tres filas para que el "same protocol" sea literal.
