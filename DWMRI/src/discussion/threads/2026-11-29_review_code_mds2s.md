# Revisión de código: baseline MD-S2S (anomalía de PSNR-ROI, fidelidad al método, receta de re-run)

- **Fecha:** 2026-11-29
- **Alcance:** `src/mds2s/{run.py, fit.py, model.py, reconstruction.py, config.yaml, README.md}`, `src/utils/{eval_protocol.py, metrics.py, data.py, noise.py}`, `src/paper_eval/{dti_metrics.py, baselines/mppca_run.py}`, `experiments/{paper_manifest_final.yaml, checklist_pruebas_paper.md, driver.py, collect_paper_artifacts.py, export_dbrain_qualitative_volumes.sh}`, `tmp/paper_final_k16_out/{paper_tables/paper_metrics_summary.csv, driver_events.jsonl}`, `paper/Sepulveda_dwmri_restormer.tex` (`tab:main_comparison`, `tab:sigma_sweep`, `fig:dbrain_qualitative`), `paper/references.bib` (`kang2024mds2s`, `self2self`) y el código oficial de Kang et al.
- **Restricciones:** no se modificó código del repo. Los scripts de prueba están solo en `/tmp/mds2s_audit/`. Todo corrió en CPU, sin entrenamiento ni descargas de datos. D-Brain b2500 ya estaba en `DWMRI/dbrain/`.
- **Relación con otras revisiones de hoy:** [`2026-11-29_review_code_baselines_eval.md`](2026-11-29_review_code_baselines_eval.md) (C1) llega por su cuenta al mismo diagnóstico de layout, y también documenta la `gtab` rota y la ruta DTI de MP-PCA. Aquí lo confirmo con controles adicionales (GT identidad, demo sintética y la figura publicada) y **corrijo un punto de su receta**: re-evaluar desde `denoised_mds2s_raw.npy` no sirve (ver M1).

---

## 0. TL;DR

**Causa más probable (confianza alta, ~95 %): bug de layout en la evaluación, no en el modelo.** `mds2s/run.py` pasa arrays en layout `(Z, V, X, Y)` a utilidades compartidas que asumen `(X, Y, Z, V)`:

- el rescale `per_volume` normaliza cada **plano Y** (128 planos espaciales) con su propio min/max, en vez de cada uno de los 60 volúmenes DWI;
- el ROI es `any` sobre **Y** (61 % de los vóxeles, frente al 32 % correcto);
- el SSIM usa **Y** como canal y una ventana 3D que recorre `(Z, V, X)`, o sea que mezcla gradientes como si fueran espacio.

Pruebas clave:

- Con esa ruta, **la GT perfecta evaluada contra sí misma saca solo 31.3 dB** de PSNR-ROI (debería dar ~128 dB).
- **La salida de DRCNet baja de 26.89 a 16.54 dB** y el input ruidoso de 20.01 a 17.01 dB.
- La firma PSNR ≈ PSNR-ROI (15.14 / 15.28) aparece igual en DRCNet evaluado así (16.51 / 16.54).
- La figura cualitativa publicada muestra bandas horizontales en el fondo del panel MD-S2S, que es el efecto visual del estiramiento por plano.

**Qué significa para el paper:**

- Los 15.28 dB no dicen nada sobre la calidad de MD-S2S. No es un baseline saboteado por hiperparámetros, sino una métrica rota.
- Todas las métricas de imagen de MD-S2S en `tab:main_comparison` y `tab:sigma_sweep` (16.77 / 15.28 / 15.10 / 14.57), la frase "+11.65 dB" y el panel MD-S2S de las figuras son inválidos.
- **La fila tiene que cambiar con certeza.** No hace falta re-entrenar: basta re-inferir desde el checkpoint (`--skip-train`) con el layout corregido.
- El SSIM casi no depende del bug (DRCNet: SSIM-ROI 0.5226 → 0.5194). El SSIM-ROI de MD-S2S (0.508) sugiere, con confianza media, que su PSNR-ROI real queda **por encima** del input ruidoso (20.0 dB).

**Salto con `num_volumes_24`:** es una corrida obsoleta del 2026-05-05 (`in_channel: 24`, 2000 épocas), hecha antes del fix de des-normalización DTI (`c6b38e9`, 2026-05-08). En esa época el DTI se calculaba en espacio normalizado y con ROI sobre la GT normalizada. Repliqué esa ruta con la salida de DRCNet: FA-MAE 0.072 / MD-MAE 803, la misma escala que 0.0627 / 811. No es una propiedad de MD-S2S.

---

## 1. Chequeos ejecutados

Python: `DWMRI/.venv/bin/python` (numpy 2.4.4, dipy 1.12.1, skimage 0.26.0, torch 2.11.0). Datos: `dbrain/D_BRAIN_b2500_6_60_14_HCP_nless.nii`, con forma `(128, 128, 97, 66)` en float64. El ruido se generó con `set_seed(91021)` y luego `DBrainDataLoader(...).load_data()`, igual que `run.py:117,143`. Los exports físicos están en `tmp/paper_final_k16_dbrain_exports/arrays/*` (`(128,128,96,66)`) y `tmp/paper_final_shared_npy/norm_params.npy` (min=0 en los 66 volúmenes).

| # | Comando | Qué prueba | Resultado |
|---|---|---|---|
| 1 | `python /tmp/mds2s_audit/check_eval.py 0.1` | Ruta exacta de MD-S2S (transpose `(2,3,0,1)` → `apply_reconstruction_eval_protocol(per_volume, clip)` → `compute_metrics` → `compute_roi_mask(·,0.02)`) frente a la ruta híbrida `(X,Y,Z,V)`, con la GT como "reconstrucción" y con el input ruidoso σ=0.1 | Ver tabla A |
| 2 | `python /tmp/mds2s_audit/check_exports.py drcnet3d mppca noisy` | Las salidas exportadas de DRCNet3D y MP-PCA (llevadas a [0,1] con `norm_params`) pasadas por ambas rutas | Ver tabla A |
| 3 | `python /tmp/mds2s_audit/synthetic_demo.py` | Fantoma sintético de 48×48×32×12: rescale con outliers, sesgo afín y layout | Ver tabla B |
| 4 | `python /tmp/mds2s_audit/check_dti.py` | Contaminación del DTI por la ruta MD-S2S; régimen `take=30` (6+24); verificación de bvecs | Ver tabla C |
| 5 | `python /tmp/mds2s_audit/check_dti2.py` | Réplica pre-fix (DTI normalizado + ROI normalizado, 6+24); sensibilidad a bvecs correctos | Ver tabla C |
| 6 | `python /tmp/mds2s_audit/check_mppca_dti.py` | Reproducción de la ruta DTI de `mppca_run.py` | FA 0.08981 / MD 4650.24 (idénticos al paper) |
| 7 | `git log --follow -- src/mds2s/config.yaml`; `git show 31ac23e:…/config.yaml`; `git show c6b38e9^:…/mds2s/run.py` | Origen de `num_volumes_24` | `num_volumes: 24` / `in_channel: 24` solo entre `31ac23e` (2026-05-05) y `5c79217` (2026-05-07); `invert_normalization` en DTI aparece en `c6b38e9` (2026-05-08) |
| 8 | `rg mds2s tmp/paper_final_k16_out/driver_events.jsonl` | Historial de jobs | `mds2s_dbrain_final` OK en 4230 s (2026-05-13); `sigma_100` en 224 s (reanudó el checkpoint de σ=0.1 y solo reconstruyó); `sigma_050/150/200` entrenaron (~3800–4200 s) |
| 9 | Lectura de `paper/figures/dbrain_qualitative_main.png` | Firma visual | El panel MD-S2S tiene bandas horizontales brillantes arriba y abajo del fondo, y franjas en el mapa de error |
| 10 | WebSearch/WebFetch: PMC11341249 y `raw.githubusercontent.com/B9Kang/MD-S2S-Multidimensional-Self2Self/main/model_Resnet_relu.py` | Fidelidad al método publicado | Ver §4 |

### Tabla A — misma salida, dos rutas de evaluación (D-Brain, σ=0.1, 60 DWI)

| Array evaluado | PSNR / SSIM / PSNR-ROI / SSIM-ROI con la ruta híbrida `(X,Y,Z,V)` | Con la ruta MD-S2S `(Z,V,X,Y)` |
|---|---|---|
| **GT = reconstrucción perfecta** (Z=97) | 132.99 / 1.000 / 128.03 / 1.000 | **33.47 / 0.945 / 31.33 / 0.933** |
| Input ruidoso (Z=97, loader) | 17.82 / 0.309 / **20.01** / 0.380 | 16.58 / 0.292 / **17.01** / 0.358 |
| Input ruidoso (export, Z=96) | 17.83 / 0.312 / 20.01 / 0.380 | 16.59 / 0.295 / 17.01 / 0.358 |
| **DRCNet3D K16** (export) | 23.64 / 0.438 / **26.89** / 0.523 | **16.51 / 0.442 / 16.54 / 0.519** |
| MP-PCA (export) | 22.59 / 0.435 / **28.44** / 0.521 | 17.08 / 0.401 / 17.35 / 0.481 |
| *MD-S2S (paper, ruta MD-S2S)* | — | *15.14 / 0.425 / 15.28 / 0.508* |
| ROI | 506 452 vóxeles 3D (32 %) | máscara `(Z,V,X)` con 455 008 entradas, difundida a Y (61 %) |

- Las cifras híbridas reproducen el paper: DRCNet 26.89 frente a 26.93 (otra inferencia del mismo modelo) y MP-PCA 28.44 exacto. La replicación es fiel.
- Planos Y de la GT: el máximo va de 0.0245 a 1.0 (mediana 0.98). La ganancia del rescale llega a **40.8×** en los planos de borde.
- **Respuesta directa a la pregunta 2:** el input ruidoso da **20.01 dB** de PSNR-ROI con la ruta canónica y 17.01 dB con la de MD-S2S. Los 15.28 dB están por debajo del ruidoso en ambas rutas. Pero bajo la ruta MD-S2S **DRCNet también queda por debajo del ruidoso** (16.54 < 17.01), así que esa comparación no permite concluir que MD-S2S sea peor que no hacer nada.

### Tabla B — demo sintética (PSNR-ROI, dB)

| Caso | `(X,Y,Z,V)` per_volume | `(Z,V,X,Y)` como MD-S2S | Solo clip |
|---|---|---|---|
| Perfecta (=GT) | 124.26 | 34.79 | ∞ |
| Input ruidoso | 20.31 | 13.71 | 20.31 |
| Buen denoiser (GT + N(0, 0.01)) | 34.23 | **10.39** | 40.04 |
| Sesgo afín 0.9·GT + 0.03 | 123.33 | 34.79 | 29.15 |
| Buen denoiser + 1 vóxel caliente = 3.0 por volumen | **8.02** | 10.67 | 40.04 |
| Buen denoiser + offset de fondo suave 0.02 | 36.29 | 10.39 | 40.04 |

Lectura de la tabla:

1. El layout MD-S2S castiga más a un buen denoiser que al input ruidoso. La salida suave tiene máximos bajos en los planos de borde, así que la ganancia del rescale se dispara. En los planos ruidosos, el máximo lo fija el propio ruido.
2. Con el layout correcto, `per_volume` también es frágil: **un solo outlier por volumen hunde el PSNR**, porque el rescale usa el min/max de la propia salida. Además borra cualquier sesgo afín (123 dB frente a 29 dB con solo clip), lo que favorece a salidas con ganancia u offset global. Esto afecta a todos los brazos (ver m2).

### Tabla C — DTI (DIPY `TensorModel`, ROI de `try_compute_dti_errors` = GT física > 0.02)

| Caso | FA-MAE | MD-MAE |
|---|---|---|
| GT identidad, ruta híbrida | 0.0030 | 0.0008 |
| GT identidad, **ruta MD-S2S** | 0.0063 | **355.5** |
| DRCNet, ruta híbrida / ruta MD-S2S | 0.2552 / 0.2339 | 3417 / 3447 |
| Ruidoso, ruta híbrida / ruta MD-S2S | 0.2377 / 0.2377 | 3727 / 3728 |
| MP-PCA, ruta híbrida (la consistente) | 0.2524 | 3421 |
| MP-PCA, ruta de `mppca_run.py` (60 DWI, `gtab[:60]`, `norm_params[:60]`) | **0.0898** | **4650** (= paper) |
| **6+24 volúmenes, código actual** (físico): DRCNet / ruidoso, ruta MD-S2S | 0.2360 / 0.2415 | 8641 / 9224 |
| **6+24, réplica pre-`c6b38e9`** (normalizado, ROI normalizado): DRCNet / ruidoso, ruta MD-S2S | **0.0724 / 0.0797** | **803 / 1634** |
| *MD-S2S `num_volumes_24` (CSV)* | *0.0627* | *811* |
| bvecs del loader frente a bvecs correctos (decodificando `[bxx,2bxy,2bxz,byy,2byz,bzz]`) | error angular: mediana 41.9°, máximo 88.6°; 85 % de las direcciones con más de 20° | GT: mediana de MD en el ROI **370.7** (loader) frente a **1.23×10⁻³ mm²/s** (correcto); mediana de FA 0.775 (degenerado, √0.6) frente a 0.133 |
| Con **bvecs correctos**: ruidoso / DRCNet / MP-PCA (ruta híbrida) | 0.202 / 0.184 / 0.159 | 3.6 / 1.4 / 2.3 ×10⁻³ |

---

## 2. Hallazgos

### C1 · CRÍTICO — MD-S2S calcula todas sus métricas de imagen en layout `(Z,V,X,Y)`

- **Archivo:línea:**
  - `src/mds2s/run.py:167-174` transpone el ruido y la GT a `(Z,V,X,Y)`.
  - `src/mds2s/reconstruction.py:37-39` devuelve `(Z,V,X,Y)`; el transpose de vuelta está comentado.
  - `src/mds2s/run.py:302-314` llama a `apply_reconstruction_eval_protocol` con `(Z,V,X,Y)`.
  - `run.py:381`, `:385` y `:391-393` llaman a `compute_metrics` y `compute_roi_mask` con ese mismo layout.
  - Las utilidades suponen `(X,Y,Z,V)`: `src/utils/data.py:253-258` reescala por `data.shape[-1]`; `src/utils/eval_protocol.py:35` hace `.any(axis=-1)`; `src/utils/metrics.py:43,121` usan `channel_axis=3`.
  - Contraste: DRCNet transpone a `(X,Y,Z,V)` antes de evaluar (`drcnet_hybrid_rgs/run.py:848-849`).
- **Evidencia:** tablas A y B. La GT perfecta saca 31.3 dB y la salida de DRCNet cae 10.4 dB solo por la ruta. La figura publicada muestra las bandas.
- **Impacto en el paper:**
  - `tab:main_comparison`: la fila MD-S2S (PSNR, SSIM, MSE, PSNR-ROI, MSE-ROI) es inválida.
  - `tab:sigma_sweep` y la figura `sigma_robustness`: la columna MD-S2S (16.77 / 15.28 / 15.10 / 14.57) es inválida.
  - Texto en L552, L554 y L672 ("improves PSNR-ROI by 11.65 dB").
  - El abstract y la conclusión ("substantially improves upon Patch2Self and MD-S2S") quedan sin sustento en lo que toca a MD-S2S.
  - El hedge "cannot be attributed to slice-wise processing alone" tapa un artefacto de evaluación.
  - Contradice la conclusión de la bitácora ("no es un desajuste de referencia/layout"). El *alineamiento* GT↔reconstrucción sí es correcto; lo que está mal es el *eje* que usan las utilidades.
- **Arreglo sugerido (no aplicado):** justo después de `reconstruct_dwis`, transponer reconstrucción y referencia a `(X,Y,Z,V)`, recortar `Z` a 96 (igual que `take_z` del híbrido) y llamar al protocolo, al ROI y a las métricas en ese layout (ver el parche en §7). Añadir un test de regresión: la GT identidad debe dar PSNR-ROI > 100 dB.

### C2 · CRÍTICO (figuras) — el volumen MD-S2S de los paneles cualitativos sale del array reescalado por plano Y

- **Archivo:línea:** `src/mds2s/run.py:319-378`. Guarda `_raw = reconstructed_dwis` **después** de `apply_reconstruction_eval_protocol` (`:302`) y arma el 4D físico con `save_arm` a partir de ese array (`:334, :360, :373`).
- **Evidencia:** las bandas horizontales del panel MD-S2S y del mapa |err| en `paper/figures/dbrain_qualitative_main.png`. El interior cerebral se ve nítido y limpio, y el fondo de borde, estirado.
- **Impacto en el paper:** el panel MD-S2S de `fig:dbrain_qualitative` y probablemente el de `fig:dbrain_fa_md` (mismo volumen) son engañosos.
- **Arreglo sugerido:** guardar la salida **nativa** `(X,Y,Z,V)` antes del protocolo, que es lo que hace DRCNet con `reconstructed_dwis_native` (`drcnet_hybrid_rgs/run.py:873-876`), y regenerar las figuras.

### M1 · MAYOR — `denoised_mds2s_raw.npy` no es crudo ni se puede invertir

- **Archivo:línea:** `src/mds2s/run.py:322-324`.
- **Evidencia:** se guarda después del rescale por plano Y. Ese rescale es afín *por plano*, y los min/max de cada plano no se guardan, así que no se puede deshacer.
- **Impacto:** la receta de la otra revisión ("re-evaluar desde `denoised_mds2s_raw.npy`") daría otra vez números contaminados. **Hay que re-inferir desde el checkpoint.**
- **Arreglo:** renombrar a `denoised_mds2s_eval.npy` y guardar además `denoised_mds2s_native_xyzv.npy` antes del protocolo.

### M2 · MAYOR (fidelidad) — dropout apagado en inferencia

- **Archivo:línea:** `src/mds2s/reconstruction.py:15` (`model.eval()`), con `model.py:13,23` (`nn.Dropout`).
- **Evidencia:** Kang et al. (PMC11341249, Methods): *"In the test phase, the dropout layers are consistently active as in the training phase … bootstrap aggregation effect"*. Self2Self (Quan et al., 2020) también usa dropout en test. Aquí el ensemble de `n_preds=10` solo varía la máscara de entrada.
- **Impacto:** inferencia más ruidosa que la publicada. Probablemente pesa menos que C1, pero es una desviación frente a lo que dice el paper (L353: "evaluated using their published formulations").
- **Arreglo:** flag `reconstruct.mc_dropout: true`, que tras `model.eval()` vuelva a poner en `train()` solo los `nn.Dropout` (BatchNorm se queda en eval). Reportar esta variante como la fiel y la actual como sensibilidad.

### M3 · MAYOR (fidelidad, efecto no verificado) — calendario de entrenamiento lejos del publicado

- **Archivo:línea:** `src/mds2s/config.yaml:3-11` (1000 épocas, `lr 1e-4`, `batch_size 8`, `StepLR(500, 0.5)`), `src/mds2s/fit.py:74-117` (sin augmentation).
- **Evidencia:**
  - Publicado para DWI: **30 000 épocas, Adam lr 1e-5, batch 3**, con flips aleatorios horizontal, vertical y diagonal en cada época. Para MTC-MRF: lr 1e-4, batch 1.
  - Aquí hay 97 cortes / 8 ≈ 13 iteraciones por época × 1000 ≈ **13 k iteraciones**. En el paper: 45 cortes / 3 = 15 × 30 000 ≈ **450 k iteraciones** (unas 34× más, con un lr 10× menor).
  - El `StepLR` deja el lr en 2.5×10⁻⁵ desde la época 1000.
  - Las curvas de loss (`mds2s/losses/dbrain/.../losses.json`) solo están en Lightning, así que no pude verificar la convergencia.
- **Impacto:** posible subentrenamiento secundario. No explica la firma PSNR ≈ PSNR-ROI ni el techo de 31 dB.
- **Arreglo:** decidir tras la re-evaluación (ver §8). Como mínimo, declarar las desviaciones en *Baselines*.

### M4 · MAYOR — el DTI de MD-S2S se ajusta sobre la salida reescalada por plano Y

- **Archivo:línea:** `src/mds2s/run.py:432-449`. Transpone de vuelta correctamente (`(2,3,0,1)` desde `(Z,V,X,Y)` da `(X,Y,Z,V)`), pero sobre el array ya contaminado.
- **Evidencia:** tabla C. La GT identidad pasa a MD-MAE 355.5 (antes 0.0008). DRCNet cambia FA 0.255 → 0.234 y MD 3417 → 3447. El FA casi no se mueve.
- **Impacto:** las "métricas tensoriales competitivas" de MD-S2S (0.2298 / 3449) están afectadas en parte por el artefacto. Además, en la métrica actual, todos los brazos quedan al nivel del ruidoso (0.2377 / 3727), por la `gtab` rota (ver T1). Hoy no discriminan entre métodos.
- **Arreglo:** con C1 corregido, el DTI usa el array `(X,Y,Z,V)`. Luego hay que recalcular junto con los arreglos transversales.

### m1 · MENOR — sin recorte Z=96

`run.py:161-174` evalúa con Z=97, mientras el híbrido y el paper (L88) usan 128×128×96 (`drcnet_hybrid_rgs/config.yaml:109-111`). El efecto es pequeño (tabla A: ruidoso 20.01 en ambos), pero hay que alinearlo.

### m2 · MENOR (todos los brazos) — `per_volume` usa el min/max de la propia salida

`utils/data.py:253-258`. Es frágil a outliers y oculta sesgos afines (tabla B). MD-S2S termina en `ReLU` sin cota superior (`model.py:80`), así que un vóxel caliente comprimiría su volumen entero. El paper dice solo "clipped to [0,1]". Conviene reportar también la variante de solo clip para todos los brazos (ya lo señala la otra revisión).

### m3 · MENOR — reanudación silenciosa

`fit.py:44-53` carga `latest_checkpoint.pth` si existe, y la ruta (`run.py:230-236`) solo codifica bvalue, volúmenes, σ y lr. Un re-run con otras épocas, otro dropout o flips **continúa o se salta el entrenamiento** sin avisar. Así pasó en `sigma_100` (224 s). Aquí fue benigno, pero es una trampa para re-entrenar.

### m4 · MENOR — la fila `num_volumes_24` es obsoleta

Viene de una config de 2026-05-05 y de código anterior al fix DTI (§5). Hay que sacarla del CSV y de cualquier tabla.

### m5 · MENOR — CLI y documentación

`mds2s.run` **no acepta `--set`** (`run.py:580-593`); sus overrides solo son `--seed`, `--reproducible`, `--device`, `--num-epochs`, `--noise-sigma`, `--nii-path`, `--bvecs-path`, `--skip-train`, `--skip-reconstruct`, `--no-images` y `--no-wandb`. El manifest es coherente con eso. `src/mds2s/README.md` está vacío (0 líneas).

### m6 · MENOR — Stanford tiene el mismo bug de layout

La fila MD-S2S de Stanford (`num_volumes_150`, PSNR 19.07, auto-referencia ruidosa) usa la misma ruta. No aparece en el `.tex`, pero no debe usarse.

### Transversales (no son de MD-S2S, pero cambian el contexto de su fila)

- **T1 · CRÍTICO — `gtab` mal decodificada.** `utils/data.py:42-46` toma las columnas `[byy, 2byz, bzz]` de una b-matrix en formato ExploreDTI `[bxx,2bxy,2bxz,byy,2byz,bzz]`. Tabla C: con los bvecs correctos, la MD de la GT pasa de 370 (imposible) a 1.23×10⁻³ mm²/s, y el ranking de FA-MAE cambia por completo (ruidoso 0.202 > DRCNet 0.184 > MP-PCA 0.159). Todas las columnas FA/MD de D-Brain son inválidas. Coincide con [`2026-11-29_review_code_baselines_eval.md`](2026-11-29_review_code_baselines_eval.md) y [`2026-11-29_review_code_drcnet3d.md`](2026-11-29_review_code_drcnet3d.md).
- **T2 · CRÍTICO — DTI de MP-PCA desalineado.** `mppca_run.py:60-76` con los arrays solo-DWI del export. Reproduje exacto 0.08981 / 4650.24. Con la ruta consistente da 0.2524 / 3421. El argumento "MP-PCA gana en FA" usado para contrastar con MD-S2S y DRCNet es un artefacto.

---

## 3. Veredicto por hipótesis candidata

| Hipótesis | Veredicto | Evidencia |
|---|---|---|
| (a) El rescale `per_volume` de la salida cambia la escala | **Sí, pero por el layout.** Con `(X,Y,Z,V)` correcto, `per_volume` es inocuo para el ruidoso (20.007 frente a 20.006 con solo clip); con `(Z,V,X,Y)` estira cada plano Y hasta 40× | Tablas A y B |
| (b) Subentrenamiento / hiperparámetros | **Posible y secundario; no verificable en local.** No explica el techo de 31 dB de la GT ni que DRCNet caiga a 16.5 dB | §2 M2–M3 |
| (c) Layout / orden de canales | **Sí, es la causa raíz**, pero solo en la evaluación. El orden de V, el alineamiento Z↔slices (`shuffle=False`, `batch_size=1`, `run.py:286`) y el transpose del DTI están bien | §2 C1 |
| (d) Normalización ruidosa frente a limpia | **No.** El ruido se añade después de normalizar (`data.py:79-90`) y MD-S2S entrena y reconstruye en la misma escala que la GT | — |
| (e) Clipping | **No.** El clip posterior al rescale por plano no hace nada (todo queda ya en [0,1]) y la salida `ReLU` es ≥ 0 | — |

---

## 4. Fidelidad al método publicado (Kang et al. 2024, MRM; Self2Self, Quan et al. 2020)

| Aspecto | Publicado | `src/mds2s` | Estado |
|---|---|---|---|
| Arquitectura | ResNet con dropout entre las convoluciones de cada ResBlock y una conv 1×1 al final (`model_Resnet_relu.py` oficial: 10 bloques × 64 canales, BN, ReLU, `p=0.3`, salida ReLU) | `model.py` es **idéntico** línea a línea | ✓ |
| Canales | Las dimensiones de contraste (b-values, scans) como canales de una red 2D por corte | 60 gradientes como canales, cortes Z como muestras | ✓ (adaptación razonable) |
| Máscara de entrenamiento | Bernoulli por píxel, `p=0.3` excluidos; loss solo en `(1−M)` | `fit.py:98-110` (máscara independiente por píxel y canal, MSE sobre `1−mask`) | ✓ |
| Inferencia | `N_pred` máscaras independientes promediadas; **dropout activo**; 10 ≈ 100 | `n_preds=10`, máscara `p=0.3`, **dropout inactivo** (`model.eval()`) | ✗ (M2) |
| Optimización | Adam, 30 000 épocas; DWI con lr 1e-5 y batch 3 | Adam, 1000 épocas, lr 1e-4 con StepLR, batch 8 | ✗ (M3) |
| Augmentation | Flips H, V y diagonal aleatorios por época (`data_augmentation.py` oficial) | Ninguna | ✗ (M3) |
| Normalización | Imágenes normalizadas por S0 (rango [0,1]) | Min-max por volumen sobre el FOV completo, igual que los otros brazos | ~ (consistente entre brazos; hay que declararlo) |
| Self2Self | Máscara Bernoulli + dropout en test + ensamble | Igual que arriba | Mismo veredicto |

El texto del paper sobre MD-S2S (L76-77, L188-203, L353, L360) es correcto en lo conceptual. Pero "evaluated using their published formulations" no se sostiene en inferencia ni en entrenamiento sin declarar M2 y M3.

---

## 5. El salto de escala con `num_volumes_24`

1. **Origen:** `src/mds2s/config.yaml` tuvo `num_volumes: 24`, `in_channel: 24`, 2000 épocas y `batch_size: 12` solo en `31ac23e` (2026-05-05). Con la config actual (`in_channel: 60`), una corrida de 24 volúmenes ni siquiera arrancaría (`conv_first` espera 60 canales).
2. **Código DTI de esa época:** antes de `c6b38e9` (2026-05-08), `run.py` no llamaba a `invert_normalization`. El DTI se ajustaba sobre GT y salida **normalizadas por volumen** (b0 en [0,1], DWI en [0,1]), lo que distorsiona S/S0. Además, `roi_threshold=0.02` se aplicaba a la GT normalizada: 595 723 vóxeles de tejido, frente a 1 454 032 con la GT física actual.
3. **Réplica:** con la salida de DRCNet en ese régimen (6+24, normalizado, ruta MD-S2S) obtuve FA-MAE 0.0724 / MD-MAE 803. El ruidoso da 0.0797 / 1634. Es la misma escala que la fila MD-S2S `num_volumes_24` (0.0627 / 811). Con el código actual y 6+24 volúmenes, DRCNet daría 8641 de MD-MAE. La escala depende del régimen de cálculo y del número de gradientes (agravado por la `gtab` rota), no del denoiser.
4. **Por qué el PSNR-ROI se queda en ~15.6:** la ruta de imagen con layout `(Z,V,X,Y)` era la misma en ambas épocas, así que el piso de ~15–17 dB se mantiene.

**Conclusión:** la fila `num_volumes_24` no aporta información sobre MD-S2S y debe descartarse.

---

## 6. Causa más probable y nivel de confianza

| Afirmación | Confianza |
|---|---|
| Los 15.14 / 15.28 dB y la columna σ de MD-S2S son artefacto del layout de evaluación (C1) | **Alta (~95 %)**: reproducido con la GT identidad, DRCNet, MP-PCA, el ruidoso y una demo sintética; la firma PSNR ≈ PSNR-ROI coincide y la figura publicada muestra el patrón |
| Con el layout corregido, MD-S2S supera al input ruidoso (> 20.0 dB PSNR-ROI) | **Media**: el SSIM casi no cambia con el bug y el SSIM-ROI de MD-S2S (0.508) está cerca del de DRCNet por la misma ruta (0.519) y por encima de MP-PCA (0.481); el interior del panel se ve limpio |
| MD-S2S sigue por debajo de DRCNet-Hybrid-RGS tras corregir | **Media-baja**: no se puede predecir sin re-inferir; M2 y M3 podrían pesar |
| La fila del paper debe cambiar | **Certeza** |

---

## 7. Receta de re-run en Lightning AI (GPU)

### 7.1 Cambios de código (aplicar en local, luego commit y push a `main`)

Parche mínimo en `src/mds2s/run.py`, justo después de `reconstruct_dwis(...)` (`:287-294`). Es una propuesta y no está aplicada:

```python
recon_zvxy = reconstructed_dwis
tz = int(getattr(settings.data, "take_z", 96))
recon_native_xyzv = np.transpose(recon_zvxy, (2, 3, 0, 1))[:, :, :tz, :]
ref_xyzv = np.transpose(original_data, (2, 3, 0, 1))[:, :, :tz, :]
reconstructed_dwis = apply_reconstruction_eval_protocol(
    recon_native_xyzv, ref_xyzv, rescale_to_01=..., rescale_mode=..., clip_to_range=...,
)
# metrics / ROI in (X, Y, Z, V), same as hybrid runners
metrics = compute_metrics(ref_xyzv, reconstructed_dwis)
roi_mask = compute_roi_mask(ref_xyzv, roi_threshold)
metrics_roi = compute_metrics(ref_xyzv, reconstructed_dwis, mask=roi_mask)
```

Además:

- **DTI:** `den_dwi_xyzv = reconstructed_dwis` sin transpose (`:432-434`) y `gt_xyzv_for_dti = gt_xyzv_for_dti[:, :, :tz]`.
- **Export (`:319-378`):** guardar `recon_native_xyzv` como `denoised_mds2s_native_xyzv.npy` **antes** del protocolo y armar `save_arm` desde esa salida nativa.
- **Imágenes (`:536-571`):** `fully_compare_volumes` y `visualize_single_volume` indexan `[slice, vol]`, así que hay que pasarles `np.transpose(reconstructed_dwis, (2, 3, 0, 1))`, que vuelve a `(Z,V,X,Y)`, junto con la GT y el ruidoso recortados igual.
- **Configuración:** `data.take_z: 96` en `src/mds2s/config.yaml`.
- **Opcional (fidelidad, M2):** en `reconstruction.py`, después de `model.eval()`, si `reconstruct.mc_dropout` está activo, poner en `train()` cada `torch.nn.Dropout` (con su `# TODO: tech debt — …`). Exponerlo con un flag de CLI `--mc-dropout`, porque `mds2s.run` no tiene `--set`.
- **Test:** `tests/test_mds2s_eval_layout.py`, con un array sintético `(Z,V,X,Y)` y la GT identidad; exigir PSNR-ROI > 100.
- Correr `ruff check src && ruff format src && pytest`.

### 7.2 Comandos en Lightning AI (re-inferencia, sin re-entrenar)

```bash
cd ~/TechJourney/DWMRI            # ajustar al path del studio
git pull origin main
uv sync --extra dev && source .venv/bin/activate
export PAPER_OUT="$PWD/tmp/paper_final_k16_out"

# 1) Localizar los checkpoints (uno por sigma; deben existir de los jobs mds2s_dbrain_*_final)
ls src/mds2s/checkpoints/dbrain/bvalue_2500/num_volumes_60/noise_sigma_*/learning_rate_0.0001/best_loss_checkpoint.pth
ls "$PAPER_OUT"/mds2s/checkpoints/dbrain/bvalue_2500/num_volumes_60/noise_sigma_*/learning_rate_0.0001/ 2>/dev/null
# Si solo están bajo $PAPER_OUT, enlazar a la ruta que resuelve run.py (cwd = src):
#   mkdir -p src/mds2s/checkpoints && ln -sfn "$PAPER_OUT/mds2s/checkpoints/dbrain" src/mds2s/checkpoints/dbrain

# 2) Respaldar las métricas viejas (layout roto) antes de sobrescribir
cp -r src/mds2s/metrics/dbrain "src/mds2s/metrics/dbrain_zvxy_bug_backup_$(date +%Y%m%d)"
[ -d "$PAPER_OUT/mds2s/metrics/dbrain" ] && cp -r "$PAPER_OUT/mds2s/metrics/dbrain" "$PAPER_OUT/mds2s/metrics/dbrain_zvxy_bug_backup_$(date +%Y%m%d)"

# 3) Re-inferencia + evaluación corregida (mismo seed => misma realización de ruido que los demás brazos)
cd src
for s in 0.1 0.05 0.15 0.2; do
  MDS2S_SAVE_VOLUME_DIR="$PAPER_OUT/mds2s_reeval/noise_sigma_${s}" \
  python -m mds2s.run --dataset dbrain --skip-train --seed 91021 --reproducible true \
    --no-wandb --no-images --noise-sigma "$s" 2>&1 | tee "../tmp/mds2s_reeval_sigma_${s}.log"
done
# (Opcional, variante fiel M2) repetir σ=0.1 con --mc-dropout y MDS2S_SAVE_VOLUME_DIR=.../noise_sigma_0.1_mcdropout,
# copiando antes el metrics_dir resultante del paso anterior porque la ruta de salida es la misma.
cd ..

# 4) Llevar las métricas al árbol que recolecta el colector (rglob metrics.json bajo $PAPER_OUT)
rsync -a src/mds2s/metrics/dbrain/ "$PAPER_OUT/mds2s/metrics/dbrain/"
python experiments/collect_paper_artifacts.py --output-root "$PAPER_OUT" \
  --registry "$PAPER_OUT/registry.jsonl" --out-dir "$PAPER_OUT/paper_tables"

# 5) Regenerar paneles cualitativos con el volumen nativo (sin GPU)
python -m paper_eval.plot_dbrain_qualitative --require-hybrids   # apuntar los arrays mds2s al export nuevo
```

- Si al final se re-entrena, usar `--num-epochs` con un **directorio de checkpoints limpio** (ver m3). Para eso hay que correr desde otro `cwd` con `PYTHONPATH=$REPO/src`, porque las rutas de `config.yaml` son relativas.
- **Costo esperado:** solo inferencia, unos minutos por σ en GPU (97 cortes × 10 predicciones). Cabe incluso en CPU.

### 7.3 Salidas esperadas y dónde quedan

- **Métricas:** `src/mds2s/metrics/dbrain/bvalue_2500/num_volumes_60/noise_sigma_{σ}/learning_rate_0.0001/`, con `metrics.json`, `metrics_roi.json`, `dti_metrics.json` y `run_manifest.json`. Copiarlas a `$PAPER_OUT/mds2s/metrics/...` y comprobar que aparecen en `paper_tables/paper_metrics_summary.csv`.
- **Volúmenes:** `$PAPER_OUT/mds2s_reeval/noise_sigma_{σ}/` (nativo `(X,Y,Z,V)` y 4D físico vía `save_arm`).
- **Checks de sanidad en el log:**
  - ROI de unos 506 452 vóxeles (≈ 32 %), no 61 %.
  - Forma de evaluación `(128, 128, 96, 60)`.
  - Recalcular en CPU desde el `.npy` nativo con la ruta híbrida (como en `/tmp/mds2s_audit/check_exports.py`) y verificar que coincide con `metrics_roi.json` (±0.01 dB).
- **Rangos esperados (orientativos):** PSNR-ROI por encima del ruidoso (20.0 dB a σ=0.1, confianza media). Desaparecen la firma PSNR ≈ PSNR-ROI y las bandas del panel. Las métricas DTI cambiarán un poco, pero siguen sujetas a T1 y T2.

---

## 8. Cómo decidir qué cambia en el paper

1. **La fila cambia siempre:** `tab:main_comparison` (MD-S2S), la columna MD-S2S de `tab:sigma_sweep`, la figura `sigma_robustness`, el panel MD-S2S de `fig:dbrain_qualitative` y `fig:dbrain_fa_md`, y el texto de L552, L554, L672 (+11.65 dB), el abstract y la discusión. Hay que reemplazarlos con los números re-evaluados. La fila `num_volumes_24` se descarta.
2. **Si el PSNR-ROI corregido de MD-S2S a σ=0.1 es ≥ 20.01 dB** (por encima del ruidoso): se usa el número nuevo y se reescribe la comparación con el margen real frente a DRCNet. Se quita el hedge de "slice-wise processing" si ya no hace falta. Se declaran M2 y M3 en *Baselines*, o se reporta la variante `--mc-dropout` como principal.
3. **Si queda < 20.01 dB, o la curva `losses.json` no convergió** (pendiente distinta de cero en las últimas 100 épocas): el baseline sí está flojo. Antes de publicar, re-entrenar con un calendario más fiel en un checkpoint limpio: flips, dropout en test, unas 5000 épocas con lr constante 1e-4 o 1e-5 sin `StepLR`, ≈ 6 h al ritmo observado de ~70 min por 1000 épocas. Si no, declarar explícitamente que es una configuración reducida.
4. **Si MD-S2S corregido ≥ DRCNet-Hybrid-RGS** (posible, aunque poco probable): cambia la narrativa central de "Hybrid RGS supera a MD-S2S". Hay que discutirlo con el asesor antes de editar.
5. **Columnas FA/MD:** no se actualizan en aislamiento. Se recalculan para **todos** los brazos desde los arrays nativos cuando estén resueltos T1 (`gtab`), T2 (stack de MP-PCA) y el ROI DTI (ver [`2026-11-29_review_code_baselines_eval.md`](2026-11-29_review_code_baselines_eval.md)). Por eso el re-run de MD-S2S debe guardar el volumen nativo.
6. **Bitácora** (`experiments/tesis_cierre_progreso.md`): corregir "no es un desajuste de referencia/layout" por "bug de layout en la evaluación (C1)". Este reporte no la modificó por la restricción de la tarea.
