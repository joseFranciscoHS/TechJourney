# Revisión de código: protocolo de evaluación entre brazos + baselines Patch2Self / MP-PCA

- **Fecha:** 2026-11-29
- **Alcance:** `src/utils/{metrics,eval_protocol,data,noise}.py`, `src/paper_eval/dti_metrics.py`, `src/paper_eval/baselines/*.py`, `src/p2s/{run.py,sklearn_patch2self.py,config.yaml}`, call sites de métricas/DTI en `src/drcnet_hybrid_rgs/run.py`, `src/restormer_hybrid_rgs/run.py`, `src/mds2s/run.py`. Manuscrito: `paper/Sepulveda_dwmri_restormer.tex` (Data Representation, Datasets and Protocols, Evaluation Metrics, Baselines, Implementation Details/Normalization, `tab:main_comparison`, `tab:sigma_sweep`).
- **Restricciones:** no se modificó código del repo; scripts de prueba solo en `/tmp`; solo CPU, sin entrenamiento ni descargas.

---

## 0. Veredicto (TL;DR)

1. **El protocolo de imagen (PSNR/SSIM/MSE, ROI) es coherente entre Hybrid RGS, MP-PCA y Patch2Self**, y el código cumple lo que dice el paper para el pico PSNR, el ROI, la configuración de SSIM y el ruido Rician. **Excepciones:** (a) **MD-S2S calcula todas sus métricas de imagen en layout `(Z,V,X,Y)`**, así que el rescale "por volumen", el ROI y el eje de canal del SSIM caen sobre el eje equivocado. Su fila (15.14 / 15.28 dB) **no es válida**. (b) El paper dice que las salidas solo se recortan (*clip*) a [0,1], pero el código aplica además un **min–max por volumen sobre la propia salida**, y esto mueve el PSNR full de DRCNet en **+4.06 dB**.
2. **Todas las columnas FA/MD/AD/RD de D-Brain (todas las tablas, todos los brazos) son inválidas.** `DBrainDataLoader.load_gradient_table` decodifica mal la b-matrix de ExploreDTI: el error angular de los b-vectors es de 42° de mediana y 89° como máximo, y el número de condición de la matriz de diseño tensorial es 1.1×10⁸ (frente a 1.6 con la decodificación correcta). Por eso aparecen MD "en a.u." de ~3400 y una GT con MD de hasta 8.8×10⁵. Con la métrica tal como está programada, **el input ruidoso tiene mejor FA-MAE (0.2377) que DRCNet, MP-PCA, Patch2Self y los supervisados**.
3. **MP-PCA usa un protocolo DTI distinto al del resto (desajuste crítico entre brazos).** Su stack es solo DWI, se desnormaliza con `norm_params[:60]` (corrido 6 volúmenes) y usa `gtab[:60]`, con lo que los 6 primeros DWI se tratan como b0. Esa ruta **reproduce exactamente** los valores guardados (FA 0.0898, MD 4650.24, AD 11333, RD 1332.1). Con el protocolo de los demás brazos, MP-PCA da FA 0.2525 / MD 3421. La conclusión previa de la bitácora ("no es artefacto de de-normalización") **es incorrecta**. Todas las filas MP-PCA de `tab:sigma_sweep` (FA 0.1009 / 0.0898 / 0.0978 / 0.0863) tienen el mismo problema.
4. **Patch2Self arma su stack DTI de forma distinta:** usa b0 **ruidosos** (no la GT limpia) y la salida **cruda** (sin el rescale que sí se aplica a los demás). Con la `gtab` rota el efecto de los b0 es nulo (bit-idéntico); con la `gtab` corregida cuesta unos +0.006–0.008 de FA-MAE y +50 % de MD-MAE. Además, DIPY ≥ 1.10 (el `uv.lock` fija 1.11.0/1.12.1) ejecuta por defecto **Patch2Self `version=3`** (*count-sketch*, voxel a voxel), no el Patch2Self 2020 que cita el paper.
5. **Fila "noisy input" (σ=0.1, protocolo compartido), que falta en el paper:** PSNR 17.83 · SSIM 0.3125 · MSE 0.01647 · PSNR-ROI 20.01 · SSIM-ROI 0.3801 · MSE-ROI 0.00998 · FA-MAE 0.2377 / MD-MAE 3727 con el protocolo del código; con `gtab` correcta y ROI del paper, FA 0.0464 / MD 5.94×10⁻⁵ mm²/s. **Patch2Self queda por debajo del input en PSNR full (17.65 < 17.83) y en MSE (0.01719 > 0.01647)** y solo le gana +1.30 dB en PSNR-ROI.

**Acción mínima para cerrar:** recalcular en CPU, desde los arrays exportados, todas las métricas tensoriales con una `gtab` correcta, un stack DTI único y el ROI del paper. Re-evaluar MD-S2S desde su salida guardada (sin re-entrenar) con el layout correcto. Corregir en el `.tex` la descripción del post-procesado, quitar la nota "a.u." y añadir la fila noisy. Detalle en §5.

---

## 1. Tabla de protocolo por brazo (lo que hace el código)

| Aspecto | Hybrid RGS (DRCNet / Restormer) | MP-PCA (`mppca_run`, manifest `mppca_dbrain_final`) | Patch2Self (DIPY, `p2s.run`) | MD-S2S (`mds2s.run`) |
|---|---|---|---|---|
| Datos / ruido | `set_seed(91021)` → `load_data()`; norm. por volumen sobre el FOV completo 128×128×97; Rician tras normalizar, clip [0,1] | `noisy_dwi_xyzv.npy` / `gt_dwi_xyzv.npy` del export (misma realización: diferencia 6×10⁻⁸) | igual que Hybrid (mismo seed y loader) | igual que Hybrid |
| Referencia de imagen | GT normalizada, solo DWI (vols 6:66), crop 128×128×96, `(X,Y,Z,V)` | igual (crop 96) | GT normalizada `[..., bvals>50]`, **sin crop (Z=97)** | GT normalizada DWI, **sin crop (Z=97)**, **layout `(Z,V,X,Y)`** |
| Post-proceso de salida antes de métricas | `rescale_mode=per_volume` (min/max **de la propia salida** → [0,1]) + clip, eje V | igual | igual | igual, pero **sobre el último eje = Y** (128 "volúmenes" que en realidad son cortes Y) |
| Pico PSNR | `max(GT DWI)` ≈ 1 (array completo) | igual | igual | igual (PSNR/MSE no dependen del layout, el rescale sí) |
| PSNR-ROI | `psnr_masked` con `max(GT[ROI])`, equivalente a `max(GT)` | igual | igual | igual |
| SSIM | skimage, `data_range=max−min(GT)`, `channel_axis=3`=V, ventana 7³ por defecto | igual | igual | `channel_axis=3`=**Y**; la ventana 3D recorre **(Z, V, X)**, o sea mezcla gradientes |
| ROI de imagen | `any_V(GT>0.02)` → máscara 3D, 32.2 % del FOV | igual | igual (Z=97) | `any_Y(GT>0.02)` → máscara `(Z,V,X)`, **61 %** de voxels |
| SSIM-ROI | bbox del ROI | igual | igual | bbox de la máscara errónea |
| Volúmenes evaluados | 60 DWI | 60 DWI | 60 DWI (`dwi_mask`) | 60 DWI |
| Stack DTI | 66 = **6 b0 GT limpios** + 60 DWI **post-rescale**; desnorm `params[0:6]` / `params[6:66]` | **60 DWI, sin b0**; desnorm `params[0:60]` (**corrido 6**); GT también con `params[0:60]` | 66 = **6 b0 ruidosos** + 60 DWI **crudos** (sin rescale); `params[0:66]` | 66 = b0 GT limpios + DWI rescalados **por eje Y**; params alineados |
| `gtab` DTI | loader `[:66]` (**b-vectors mal decodificados**) | loader `[:60]` → los **6 primeros DWI quedan con b=0** y los bvecs corridos 6 | loader `[:66]` | loader `[:66]` |
| ROI DTI | `(GT_física > 0.02).any()` → **92.4 % del FOV** (1 454 063 vox) | `(GT_física_desalineada > 0.02).any()` → 77.8 % | igual que Hybrid (Z=97) | igual que Hybrid (Z=97) |
| Modelo DTI | DIPY `TensorModel` OLS (`min_signal` fijo) | igual | igual | igual |

**Lo que dice el paper** (líneas 90–93, 326–339, 341, 343–348, 655): normalización por volumen ✓; ruido Rician tras normalizar + clip ✓; métricas sobre el array 4D ✓; ROI `max_g X_i(g) > 0.02` sobre la GT limpia ✓ (salvo MD-S2S ✗ y el ROI DTI ✗); pico PSNR `max(X)` ✓, también en PSNR-ROI ✓; SSIM con `data_range` y canal = 4.ª dimensión ✓ (salvo MD-S2S ✗); SSIM-ROI en bbox ✓; "outputs clipped to [0,1]" ✗ (además hay rescale per-volume); "restored to phantom scale with stored per-volume min/max" ✓ para Hybrid/P2S/MD-S2S, ✗ para MP-PCA (desalineado); OLS ✓; b0 con `b≤50` combinados con los DWI ✓, pero son b0 **limpios** en 3 brazos y **ruidosos** en P2S (el paper no lo dice); FA/MD-MAE "sobre Ω_ROI^eval" ✗ (el código usa otro ROI); diffusividades "en a.u. de la escala del phantom" ✗ (DTI es invariante a la escala; los miles vienen de la `gtab` rota).

---

## 2. Hallazgos

### C1 · CRÍTICO (entre brazos) — MD-S2S evalúa en layout `(Z,V,X,Y)`

- **Dónde:** `src/mds2s/run.py:167-174` (transpone GT y ruido a `(Z,V,X,Y)`), `src/mds2s/reconstruction.py:37-39` (devuelve `(Z,V,X,Y)`; el transpose a `(X,Y,Z,V)` está comentado), `src/mds2s/run.py:302-314` (`apply_reconstruction_eval_protocol` sobre `(Z,V,X,Y)`), `:381` (`compute_metrics`), `:385` (`compute_roi_mask`), `:391-393` (ROI). Las utilidades compartidas asumen `(X,Y,Z,V)` (`src/utils/data.py:228-287` rescala por el último eje; `src/utils/metrics.py:39-44,117-122` usan `channel_axis=3`; `src/utils/eval_protocol.py:30-35` hace `any(axis=-1)`).
- **Evidencia (emulación en CPU):** apliqué la misma ruta MD-S2S (transpose + protocolo + métricas) a arrays conocidos:

  | Array evaluado | PSNR / SSIM / PSNR-ROI con layout correcto | con la ruta MD-S2S |
  |---|---|---|
  | Input ruidoso (Z=97) | 17.82 / 0.3095 / 20.01 | 16.58 / 0.2917 / 17.01 |
  | **Salida DRCNet** (export) | 23.64 / 0.4381 / 26.89 | **16.51 / 0.4421 / 16.54** |

  La ruta MD-S2S sola hunde la salida de DRCNet de 26.89 a 16.54 dB y deja PSNR ≈ PSNR-ROI, que es justo la firma de la fila MD-S2S del paper (15.14 / 15.28). El ROI emulado cubre el 61 % de los voxels frente al 32 % correcto. Mecanismo: el rescale estira cada corte Y (casi todo fondo en los bordes) a [0,1].
- **Impacto en el paper:** las columnas PSNR, SSIM, MSE, PSNR-ROI, SSIM-ROI y MSE-ROI de MD-S2S en `tab:main_comparison` y la columna MD-S2S de `tab:sigma_sweep` (16.77 / 15.28 / 15.10 / 14.57) son inválidas. Sus FA/MD-MAE también salen del output rescalado por eje Y (`run.py:432-449`). El texto que dice que DRCNet mejora a MD-S2S en +11.65 dB, y el hedge "cannot be attributed to slice-wise processing alone", se apoyan en un artefacto de evaluación. Esto contradice la conclusión de la bitácora ("no es un desajuste de referencia/layout").
- **Arreglo sugerido:** transponer `reconstructed_dwis` y `original_data` a `(X,Y,Z,V)` **antes** de `apply_reconstruction_eval_protocol` y `compute_metrics`, y recortar a 128×128×96. Añadir un `assert` de layout en `compute_metrics` (p. ej. pasar `n_volumes` esperado). **No hace falta re-entrenar:** basta re-evaluar desde `denoised_mds2s_raw.npy` (`MDS2S_SAVE_VOLUME_DIR`) o con `--skip-train` sobre el checkpoint existente.

### C2 · CRÍTICO (entre brazos) — MP-PCA: stack DTI desalineado; los valores guardados vienen de esa ruta

- **Dónde:** `src/paper_eval/baselines/mppca_run.py:60-76` (`bvals_bvecs_truncated_from_dbrain_matrix(n_volumes=60)` → `gtab[:60]`; `invert_normalization(..., norm_params[:nv])`), `src/paper_eval/dti_metrics.py:107-125`, `experiments/paper_export_dbrain_volume_pair.py:83-87` (guarda `norm_params[:66]` con los b0 primero), `experiments/paper_manifest_final.yaml:14-37` y `:3735-4189` (jobs σ).
- **Evidencia:** reproduje la ruta (stack de 60 DWI, `params[0:60]`, `gtab[:60]`, ROI física desalineada) con el array MP-PCA exportado: **FA 0.08984 · MD 4650.24 · AD 11333.0 · RD 1332.10**, idénticos a `baselines/mppca/dbrain/metrics.json`. La misma salida MP-PCA con el protocolo de los demás brazos (b0 limpios + 60 DWI, `gtab[:66]`) da **FA 0.2525 · MD 3421**. Como control, DRCNet por la ruta MP-PCA da FA 0.0793 (mejor que el 0.0898 de MP-PCA), y el input ruidoso da 0.0981. La cifra baja de FA depende de la ruta, no del método.
- **Estado del "DTI de-normalization fix":** el fix (`--norm-params`) **sí está en el manifest y se usó**, pero introdujo el desalineamiento: los params tienen 66 entradas y se cortan `[:60]`. Los números guardados **son coherentes con el código actual y por eso mismo son incorrectos**. El MD-MAE "anómalo" de 4650 sale de esta ruta. La verificación Tier 0 de la bitácora ("no es artefacto… No requiere re-correr") debe revertirse.
- **Impacto en el paper:** FA-MAE 0.0898 / MD-MAE 4650 en `tab:main_comparison`, los FA entre paréntesis de MP-PCA en `tab:sigma_sweep`, la figura `sigma_robustness` (panel FA) y la narrativa de la línea 670 ("lowest FA-MAE…; MD-MAE remains high… does not necessarily imply uniform improvement") se apoyan en un protocolo distinto. Con el protocolo correcto (ver C3), MP-PCA es el **mejor en FA y en MD**, así que la narrativa del *trade-off* FA/MD es un artefacto.
- **Arreglo sugerido:** que todos los brazos usen una única función `assemble_dti_stack(den_dwi01, gt_full01, norm_params, nb0)` que haga `concat(b0, invert(den_dwi01, params[nb0:nb0+G]))` con `gtab[:nb0+G]`. En `mppca_run`, como mínimo, `norm_params[nb0:nb0+nv]` y un stack de 66 volúmenes. Recalcular desde el `denoised.npy` existente (CPU) sin volver a correr MP-PCA.

### C3 · CRÍTICO (entre brazos) — Patch2Self: stack DTI distinto (b0 ruidosos, salida sin el protocolo)

- **Dónde:** `src/p2s/run.py:508-529`: `den_for_dti = denoised_data` (salida **cruda** de DIPY para los 66 volúmenes; los b0 salen **ruidosos** porque `b0_denoising=False`, ver `:150-160`), mientras que la ruta de imagen usa `den_dwi` post-protocolo (`:424-436`). Los demás brazos usan b0 **GT limpios** y DWI **post-rescale** (`drcnet_hybrid_rgs/run.py:946-977`, `restormer_hybrid_rgs/run.py:896-925`, `mds2s/run.py:431-462`).
- **Evidencia:** con la `gtab` actual, cambiar b0 limpios por ruidosos deja FA/MD-MAE **bit-idénticos** (noisy: 0.2377/3727.29 en ambos casos; MP-PCA: 0.2525/3421.05 en ambos). Es otro síntoma de la matriz de diseño degenerada: el ajuste ignora la información de b0. Con la `gtab` correcta y el ROI del paper, los b0 ruidosos suben el FA-MAE de 0.0464→0.0528 (noisy) y de 0.0252→0.0332 (MP-PCA), y el MD-MAE en +52 % (5.94→9.05×10⁻⁵) y +51 % (5.71→8.62×10⁻⁵). El efecto de usar la salida cruda en vez de la rescalada no lo puedo cuantificar en local (la salida P2S no está en `tmp/…/arrays/p2s`).
- **Impacto en el paper:** el FA-MAE 0.2393 / MD-MAE 3438 de P2S no es comparable con las otras filas. Hoy el impacto de los b0 es nulo solo porque la métrica está rota; tras corregir C4, P2S quedaría penalizado de forma artificial frente a los brazos que reciben b0 limpios.
- **Arreglo sugerido:** el mismo `assemble_dti_stack` y la misma política de b0 para todos. Lo ideal es usar b0 ruidosos (o denoised) en todos los brazos, que es lo realista; si se mantienen b0 limpios, declararlo en el paper. Pasar también la salida post-protocolo, o ninguna post-protocolo (ver M2).

### C4 · CRÍTICO (todos los brazos) — `gtab` de D-Brain mal decodificada → FA/MD sin sentido físico

- **Dónde:** `src/utils/data.py:42-46` toma las columnas 3, 4, 5 de la b-matrix ("xy, xz, yz") como b-vector; `:58-59` decide `bvals` con `sum(row) > 0`, que sí funciona aquí. El archivo `dbrain/D_BRAIN_b2500_6_60_HCP_b_matrix.txt` está en formato **ExploreDTI `[bxx, 2bxy, 2bxz, byy, 2byz, bzz]`**: la traza `bxx+byy+bzz` vale exactamente 2500 en las 60 filas DWI y cada fila es de rango 1. Las columnas 3–5 son `byy, 2byz, bzz`, que no son una dirección.
- **Evidencia:**
  - Error angular de los bvecs del loader frente a los verdaderos (vector propio principal de B): mínimo 6.5°, **mediana 41.9°, máximo 88.6°**. Todos los bvecs del loader caen en el octante x≥0, z≥0.
  - Número de condición de la matriz de diseño tensorial: **1.1×10⁸ con el loader frente a 1.6 con la decodificación correcta**.
  - GT limpia con la `gtab` del loader: MD mediana 370.7, p99 58 420 (el registry guarda rangos de MD de la GT hasta 8.8×10⁵ y, en algunos runs, FA del denoised ≥ 0.76 en todo el ROI: `dti_sanity_*`). Con la `gtab` correcta: MD mediana 7.9×10⁻⁴, p99 2.5×10⁻³ mm²/s. En un slab central, FA p50/p90 = 0.216/0.595, y el 32 % de los voxels tiene FA>0.4 (cerebro plausible). El residuo del ajuste tensorial es 13.7 con el orden verdadero frente a 99.4 con gradientes barajados, lo que confirma la asociación volumen↔fila.
  - Corridas DRCNet K16 casi idénticas (mismo PSNR-ROI ≈ 26.92–26.94) dan FA-MAE entre 0.227 y 0.260 (`registry.jsonl`: `maskp_03`, `npreds_10`, `npreds_20`, `sigma_100`). Es inestabilidad del ajuste, no señal.
- **Impacto en el paper:** **todas** las columnas FA-MAE / MD-MAE de D-Brain (main, sampling, K-sweep, 2D vs 3D, σ-sweep, FiLM, supervisados) son inválidas. La nota "MD-MAE in arbitrary units derived from the phantom intensity scale" (línea 348 y notas de tabla en las líneas 410 y 699) es falsa: las diffusividades DTI no dependen de la escala de intensidad, y los miles vienen del mal condicionamiento. Comparación por protocolos (arrays exportados; DRCNet y Restormer son exports de otra inferencia, ver M4):

  | Brazo | Protocolo del código (gtab loader, ROI física) FA / MD | Ruta `mppca_run` FA / MD | gtab loader, ROI del paper FA / MD | **gtab correcta, ROI del paper** FA / MD (mm²/s) |
  |---|---|---|---|---|
  | Noisy input | 0.2377 / 3727 | 0.0981 / 4681 | 0.0794 / 658.6 | **0.0464 / 5.94×10⁻⁵** |
  | MP-PCA | 0.2525 / 3421 | **0.0898 / 4650 (= paper)** | 0.0648 / 188.4 | **0.0252 / 5.71×10⁻⁵** |
  | DRCNet-Hybrid (export) | 0.2553 / 3417 | 0.0793 / 4591 | 0.0722 / 198.8 | **0.0348 / 5.85×10⁻⁵** |
  | Restormer-Hybrid (export) | 0.2556 / 3415 | — | — | **0.0451 / 8.32×10⁻⁵** |

  Con el protocolo del código, el input ruidoso le gana en FA-MAE a DRCNet (0.2575 en el paper), a MP-PCA con el protocolo compartido (0.2525), a P2S (0.2393) y a los dos supervisados (0.2387 / 0.2374). Con el protocolo correcto el orden tiene sentido: MP-PCA < DRCNet < Restormer < noisy en FA. En MD, el export de Restormer es **peor que el input ruidoso** (8.32 frente a 5.94×10⁻⁵); hay que confirmarlo con la corrida exacta del paper.
- **Arreglo sugerido:** decodificar la b-matrix como `b = trace(B)` y `g` = vector propio principal de `B` (o `gx=√(bxx/b)` y los signos de `gy`/`gz` a partir de `2bxy`/`2bxz`, con cuidado cuando `gx≈0`). Añadir un test que exija número de condición < 10 y MD de la GT en [10⁻⁴, 5×10⁻³]. Añadir una compuerta de sanidad sobre `dti_sanity_gt` en `try_compute_dti_errors`. Recalcular todas las métricas DTI (CPU, desde los exports) y reportar MD en mm²/s.

### C5 · CRÍTICO (paper ↔ código, todos los brazos) — post-proceso de la salida no descrito: rescale min–max por volumen

- **Dónde:** `src/utils/eval_protocol.py:22-27` y `src/utils/data.py:253-262` (`per_volume`: `(vol − min(vol)) / (max(vol) − min(vol))` con los extremos **de la salida**), activado en todos los brazos por `experiments/paper_protocol_final.yaml:29-32` y el manifest (`dbrain.reconstruct.rescale_mode=per_volume`). El paper (línea 655) solo dice "Denoised outputs are clipped to this range".
- **Evidencia:**
  - DRCNet (export) con clip solamente: 19.58 / 0.4035 / **26.15** dB. Con rescale + clip: 23.64 / 0.4381 / **26.89** dB, es decir **+4.06 dB de PSNR full** y +0.75 dB de PSNR-ROI.
  - Input ruidoso: +0.004 dB, efecto nulo.
  - Mecanismo: el mínimo de la GT por volumen es 0 (`phys min = 0.0`), y la salida nativa de DRCNet tiene un *offset* de fondo (mínimo 0.035) que el rescale elimina. El fondo es el 68 % del FOV.
  - Al revés, un *overshoot* penaliza: el export de Restormer tiene máximo 1.312, así que todo el volumen se comprime por 1/1.312.
  - En el test sintético, un solo voxel atípico por volumen baja el PSNR-ROI de 40.2 a 12.0 dB.
- **Impacto en el paper:** el PSNR full en negrita de DRCNet (23.90) y la ventaja en PSNR full sobre MP-PCA (22.59) dependen de un paso no declarado. El efecto cambia según el método: premia el *offset* constante y castiga el *overshoot*. No es un desajuste entre brazos (salvo el eje de MD-S2S), pero el protocolo publicado no reproduce las cifras.
- **Arreglo sugerido:** (a) declarar el rescale en *Normalization* y en *Evaluation Metrics*, junto con su justificación, o (b) pasar a solo-clip (que es lo que dice el paper) y recalcular. En ambos casos conviene reportar las dos variantes en un apéndice. Preferir (b) o un mapeo afín estimado sin GT y robusto (percentiles), no min/max.

### M1 · MAYOR — el ROI del DTI no es Ω_ROI^eval

- **Dónde:** `src/paper_eval/dti_metrics.py:97-104,146` aplica `gt > 0.02` sobre la GT que recibe, y todos los call sites le pasan la GT **desnormalizada (física)**: `drcnet_hybrid_rgs/run.py:957-976`, `restormer_hybrid_rgs/run.py:906-925`, `p2s/run.py:517-528`, `mds2s/run.py:440-461`, `mppca_run.py:68-75`.
- **Evidencia:** ROI DTI de 1 454 063 voxels (92.4 % del FOV) frente al ROI de imagen de 506 452 (32.2 %). Con la `gtab` del loader, el FA-MAE de DRCNet pasa de 0.2553 (ROI física) a 0.0722 (ROI del paper).
- **Impacto en el paper:** la Eq. `eq:fa-mae` (líneas 344-346) afirma Ω_ROI^eval y el código promedia casi todo el FOV, fondo incluido.
- **Arreglo:** calcular el ROI una sola vez sobre la GT DWI normalizada (la misma máscara de las métricas de imagen) y pasarlo explícitamente a `compute_dti_errors(roi_mask=...)`.

### M2 · MAYOR — el DTI se ajusta sobre salidas reescaladas por volumen (distorsiona S(g)/S0)

- **Dónde:** `drcnet_hybrid_rgs/run.py:960-963` (y sus análogos en Restormer, MD-S2S y MP-PCA) desnormaliza `reconstructed_dwis` **después** del rescale per-volume. El propio código lo reconoce en `run.py:873-876` para el export de CSD ("per-volume rescale … would distort each volume's S(g)/S0").
- **Impacto:** cada DWI queda multiplicado por un factor distinto antes del ajuste tensorial. Eso sesga FA/MD de forma dependiente del método. P2S no recibe el rescale (C3).
- **Arreglo:** ajustar el DTI sobre la salida **nativa** (`reconstructed_dwis_native`) desnormalizada, en todos los brazos.

### M3 · MAYOR — Patch2Self ejecutado = DIPY `version=3` (sketching), no el Patch2Self 2020 citado

- **Dónde:** `src/p2s/run.py:151-160` no pasa ni `version` ni `patch_radius`. En DIPY 1.12.1 (local; el `uv.lock` fija 1.11.0/1.12.1) la firma es `patch2self(..., patch_radius=(0,0,0), ..., version=3)`, y `_patch2self_version3` usa `count_sketch` y no tiene `patch_radius`.
- **Uso correcto, sin fuga:** es *leave-one-volume-out* solo entre DWI; los b0 no son predictores ni objetivos (`b0_denoising=False`); no entra la GT; `model='ols'`, `shift_intensity=True`, `clip_negative_vals=False`; aplicado sobre datos normalizados con el mismo σ en todos los volúmenes. Está bien para un baseline.
- **Impacto:** la identidad del método en el paper ("Patch2Self with the DIPY OLS backend", cita `fadnavis2020patch2self`) no coincide. Hay que declarar la versión (v3 / Patch2Self2-style sketch) y que es voxel a voxel, o forzar `version=1` (patch radius 0) y volver a correr (CPU).
- **Además:** P2S y MD-S2S se evalúan sin crop (Z=97 frente a 96). El efecto medido sobre el input ruidoso es ≤ 0.01 dB (17.824 frente a 17.834 full; ROI idéntico), así que es menor.

### M4 · MAYOR — procedencia de las cifras: el CSV agregado no contiene las filas K16 del paper

- **Evidencia:** en `tmp/paper_final_k16_out/paper_tables/paper_metrics_summary.csv`, la fila DRCNet `rgs_G60_K16/noise_rician_sigma_0.1` está sobrescrita por una corrida `n_context=48, n_preds=20` rota (PSNR 5.37, SSIM −0.10), y la de Restormer igual (PSNR 15.48). Los valores del paper (23.8977 / 0.4402 / 26.9310 / FA 0.2575 / MD 3450.7) salen de `tmp/paper_final_k16_rerun_20260628T042410Z/`. Los arrays de `tmp/paper_final_k16_dbrain_exports/arrays/{drcnet3d,restormer3d}` corresponden a otra inferencia: DRCNet 23.64 / 26.89 y Restormer 22.68 / 23.77, frente a 23.90 / 26.93 y 22.98 / 23.43 en el paper.
- **Arreglo:** congelar un único `paper_metrics_summary.csv` con las filas canónicas (job_id + ruta del run) y exportar los arrays de esas mismas corridas.

### M5 · MAYOR — falta la fila *noisy input* y cambia la lectura de la tabla principal

- Con el protocolo compartido: **PSNR 17.83 · SSIM 0.3125 · MSE 0.01647 · PSNR-ROI 20.01 · SSIM-ROI 0.3801 · MSE-ROI 0.00998 · FA-MAE 0.2377 · MD-MAE 3727** (los dos últimos con el protocolo DTI actual, inválido). Con solo-clip la fila es igual a ±0.005 dB.
- Patch2Self: PSNR full 17.65 **<** 17.83 y MSE 0.01719 **>** 0.01647 (peor que no hacer nada en full-volume); +1.30 dB en PSNR-ROI.
- MD-S2S: por debajo del input en todo, pero ver C1.
- DRCNet: +6.07 dB full / +6.92 dB ROI. MP-PCA: +4.76 / +8.44.
- El paper lista "the unprocessed noisy input" como comparador (línea 357) pero no lo reporta en ninguna tabla.

### Menores

- **m1** `src/utils/metrics.py:92-99`: `psnr_masked` usa por defecto `max(original[ROI])` y no el pico del array completo. Es numéricamente equivalente siempre que el umbral sea menor que el máximo (el voxel máximo global cae siempre en el ROI), cosa que verifiqué en el test sintético. Para que coincida literalmente con el paper, pasar `max_value=float(original.max())`.
- **m2** `src/utils/metrics.py:38-49` y `:115-127`: si SSIM falla, devuelve `0` o `nan` en silencio, con solo un `logging.error`/`debug`. Mejor levantar la excepción en evaluación.
- **m3** `src/paper_eval/baselines/mppca_dbrain.py:21-46` (wrapper piloto, no usado en el paper): `DBrainDataLoader` sin `noise_sigma`, así que toma el default **0.01** aunque el directorio de salida diga `noise_sigma_0.1`; evalúa los 66 volúmenes (b0 incluidos); no pasa `norm_params`; `--seed` no se usa. Es una trampa si alguien lo reutiliza. Conviene borrarlo o alinearlo.
- **m4** MP-PCA (`mppca_run.py:40`): `patch_radius=2` (5³=125 ≥ 60 vols ✓), `pca_method='eig'`, aplicado a datos normalizados (correcto aquí porque el ruido es homoscedástico en ese espacio) y **solo a los DWI** (b0 excluidos de la PCA). El paper no reporta ni el radio ni la exclusión de b0, y debería.
- **m5** Las corridas Stanford se guardan bajo `b1000` aunque Stanford HARDI es b=2000 (`StanfordDataLoader` ignora `bvalue` y lee los bvals reales). Solo afecta a la etiqueta.
- **m6** `src/utils/data.py:12`: `np.random.seed(91021)` al importar el módulo, y `add_noise` usa el RNG global. La realización es idéntica entre brazos solo porque todos llaman `set_seed(91021)` justo antes de `load_data()` (verificado: diferencia 6×10⁻⁸ frente al export compartido). Es frágil; mejor un `Generator` local con semilla explícita.

### Verificado correcto

Normalización por volumen sobre todos los voxels con ε=1e-6 (`data.py:169-187`). Ruido Rician `√((s+η₁)²+η₂²)` por voxel y volumen, con clip [0,1] (`noise.py:61-82`), verificado contra la ecuación. Pico PSNR = máximo del array GT completo (`metrics.py:21-22`). SSIM con `data_range=max−min(GT)`, `channel_axis=3` y ventana por defecto (`metrics.py:35-44`). SSIM-ROI sobre la bbox (`metrics.py:105-127`). ROI de imagen = `any_g(GT>0.02)` (`eval_protocol.py:30-35`) en Hybrid/MP-PCA/P2S. `invert_normalization` hace el round-trip con error relativo 1.4×10⁻⁷. Los `norm_params` compartidos son idénticos a los del loader (diferencia 0.0). Misma realización de ruido en todos los brazos. Las métricas de imagen de MP-PCA se reproducen exactas (22.590 / 0.4350 / 28.445). Restormer y DRCNet usan call sites idénticos y transponen a `(X,Y,Z,V)` antes de métricas. `subtract_background_estimate=false`, así que no hay post-proceso con máscara de GT.

---

## 3. Fila *noisy input* (D-Brain, Rician σ=0.1, protocolo compartido)

| Variante | PSNR | SSIM | MSE | PSNR-ROI | SSIM-ROI | MSE-ROI | FA-MAE | MD-MAE |
|---|---|---|---|---|---|---|---|---|
| Protocolo del código (per-volume rescale + clip) | **17.83** | **0.3125** | **0.01647** | **20.01** | **0.3801** | **0.00998** | 0.2377 † | 3727 † |
| Solo clip (lo que describe el paper) | 17.83 | 0.3125 | 0.01648 | 20.01 | 0.3800 | 0.00999 | — | — |
| DTI con `gtab` correcta + ROI del paper (b0 limpios) | — | — | — | — | — | — | **0.0464** | **5.94×10⁻⁵ mm²/s** |

† Mismo protocolo DTI (inválido, C4/M1) con el que están calculadas las filas del paper; sirve para comparar directamente con ellas.

## 4. Chequeos ejecutados

| Comando (desde `DWMRI/`) | Resultado |
|---|---|
| `.venv/bin/python -c "import dipy…; inspect.signature(patch2self/mppca)"` | DIPY 1.12.1 (`uv.lock`: 1.11.0/1.12.1); `patch2self(..., version=3)` por defecto; skimage 0.26.0 |
| `.venv/bin/python /tmp/rev_gtab.py` | nii 128×128×97×66 float64; traza de B = 2500 en las DWI; 6 b0 en los índices 0–5 (correcto); error angular de bvecs med 41.9°/máx 88.6°; cond(X) 1.1e8 (loader) frente a 1.6 (correcta) |
| `.venv/bin/python /tmp/rev_unit.py` | ALL UNIT CHECKS OK: PSNR=20.000 dB en el caso conocido; ROI 512/512; PSNR-ROI con pico por defecto = pico global; Rician + clip = ecuación; round-trip 1.4e-7; un atípico/volumen: clip 40.24 dB frente a rescale 12.03 dB |
| `.venv/bin/python -u /tmp/rev_dbrain.py` (parte de imagen; la parte DTI se abortó por lenta y se sustituyó por la siguiente) | norm_params idénticos; noisy regenerado = export (6e-8); fila noisy; reproducción de MP-PCA exacta; DRCNet/Restormer (exports); clip frente a rescale; emulación MD-S2S |
| `.venv/bin/python -u /tmp/rev_dti.py` | Tabla de protocolos DTI (C2/C3/C4/M1); MP-PCA por la ruta `mppca_run` = 0.0898/4650.24/11333/1332.1 (exacto) |
| `.venv/bin/python /tmp/rev_fa_sanity.py` | `gtab` correcta: FA p50/p90 0.216/0.595, MD p50 7.3e-4; residuo tensorial 13.7 (orden real) frente a 99.4 (barajado) |
| `PYTHONPATH=src .venv/bin/pytest -q tests/test_export_denoised.py tests/test_experiment_runtime.py tests/test_training_patch_subset.py` | 22 passed. No hay tests para `utils/metrics.py`, `eval_protocol.py` ni `dti_metrics.py` |

No se pudo reproducir en local: la salida de Patch2Self y la de MD-S2S (los directorios `arrays/{p2s,mds2s}` solo tienen bvals/bvecs) ni las corridas exactas DRCNet/Restormer del paper (los exports son de otra inferencia, M4).

## 5. Plan de corrección sugerido (por costo)

1. **CPU, sin re-entrenar:** corregir la `gtab` (C4), el ROI DTI (M1), el stack DTI unificado sobre la salida nativa (C2/C3/M2) y recalcular FA/MD/AD/RD de todas las filas D-Brain desde los arrays guardados. Recalcular MP-PCA desde su `denoised.npy` y los σ-sweep. Añadir la fila noisy.
2. **Lightning, sin re-entrenar:** re-evaluar MD-S2S con el layout correcto (C1) desde el checkpoint o `denoised_mds2s_raw.npy`, para las 4 σ. Exportar los arrays de las corridas canónicas K16 y de P2S (M4).
3. **Decisión de protocolo (C5):** fijar solo-clip o rescale declarado y recalcular las métricas de imagen de todos los brazos con esa única regla. Decidir la versión de Patch2Self (M3).
4. **Manuscrito:** reescribir *Normalization* / *Evaluation Metrics* (post-proceso, ROI DTI, política de b0), quitar "a.u.", reportar MD en mm²/s, revisar la narrativa de MP-PCA (línea 670) y la de MD-S2S (+11.65 dB), y actualizar `tab:main_comparison`, `tab:sigma_sweep` y la figura `sigma_robustness`.
5. **Bitácora:** revertir el ítem Tier 0 "MP-PCA verificado… no requiere re-correr" y corregir el diagnóstico de MD-S2S ("no es un desajuste de layout" → sí lo es).
