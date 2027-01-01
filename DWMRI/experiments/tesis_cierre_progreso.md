# Tesis DWMRI (Hybrid RGS) — Bitácora central de cierre

> **Documento vivo y central.** Rastrea el progreso de cierre de la tesis de maestría (CIMAT, Ciencias de la Computación), modalidad **por artículo**: el paper _es_ la tesis. Cada plan subsecuente debe **actualizar este archivo** (estado de la hoja de ruta + nueva entrada en "Registro de evaluaciones" o "Changelog"). No sustituye a los docs existentes; los consolida.

## Cómo usar este documento

- **Fuente de verdad del progreso.** Antes de abrir un plan nuevo, lee el snapshot y la hoja de ruta de abajo.
- Al cerrar un plan, marca el ítem correspondiente en "Hoja de ruta", añade una fila al "Changelog" y, si hubo una revisión de fondo, una entrada nueva en "Registro de evaluaciones".
- Convenciones de estado: `[ ]` pendiente · `[~]` en progreso · `[x]` hecho · `⚠` con alerta abierta.
- Docs relacionados (no duplicar, enlazar):
  - Manuscrito: [`paper/Sepulveda_dwmri_restormer.tex`](../paper/Sepulveda_dwmri_restormer.tex)
  - Checklist operativo de experimentos: [`checklist_pruebas_paper.md`](checklist_pruebas_paper.md)
  - Pendientes previos: [`pruebas_faltantes_todos_20260701.md`](pruebas_faltantes_todos_20260701.md)
  - Resultados parciales (vivo, mayo 2026): [`../src/resultados_parciales_paper.md`](../src/resultados_parciales_paper.md)
  - Revisión técnica del asesor/skill: [`../paper/review-2026-07-08-014147.tex`](../paper/review-2026-07-08-014147.tex)
  - Regla de continuidad (always-applied): [`../.cursor/rules/tesis-cierre-continuity.mdc`](../.cursor/rules/tesis-cierre-continuity.mdc)
  - Skill para retomar/registrar progreso: [`../.cursor/skills/dwmri-tesis-progreso/SKILL.md`](../.cursor/skills/dwmri-tesis-progreso/SKILL.md)

## Estado actual (snapshot)

| Campo | Valor |
| --- | --- |
| Última actualización | 2027-01-01 (Tier 1d cerrado) |
| Modalidad | Tesis por artículo (el paper es la tesis) |
| Meta inmediata | Enviar el PDF al asesor. Siguiente batch: Tier 1e. |
| Manuscrito | `paper/Sepulveda_dwmri_restormer.tex` (elsarticle, target `Medical Image Analysis`) |
| Autores | Francisco Hernandez-Sepulveda, Mariano Rivera (asesor) |
| Figuras | El manuscrito v2 dejó 22 figuras; Tier 0c las revisa y consolida a 17. |
| Veredicto global | Tier 1a corrige las frases que las tres semillas no sostienen. El [PDF](../paper/Sepulveda_dwmri_restormer.pdf) recompilado tiene 53 páginas y no tiene referencias indefinidas. El PDF versionado anterior era del 28 de diciembre (46 páginas) y no incluía las réplicas de semilla. La ventaja de RGS sobre el muestreo secuencial no es consistente entre semillas. Con tres semillas, DRCNet supera a Patch2Self en PSNR-ROI en 1 de 3 y Restormer en 2 de 3. Tier 1b versionó el sesgo de intensidad: el piso Rician de la entrada ruidosa es +0.0233; DRCNet en 91021 queda en ese piso y las réplicas añaden exceso. Tier 1c llevó ese sesgo al manuscrito y reportó, como exploratorio, que RGS gana en SSIM-ROI en 6 de 6 pares del recorte y en 5 de 6 dentro de la máscara. Tier 1p midió SSIM dentro de la máscara en las 6 filas de `tab:3d_vs_2d`: Restormer-2D no gana (0.9237 contra 0.9239), así que su ventaja de SSIM-ROI salió del abstract y de la Discusión. Tier 1d retiró del manifest 54 jobs que solo variaban la inferencia (38 habrían entrenado de nuevo y 16 habrían escrito sobre las métricas de la fila principal); el manifest queda en 94 jobs y un test impide que vuelvan. Ver [Evaluación 4](#evaluación-4--2026-12-30--las-semillas-alcanzan-otras-frases-del-pdf), [`tier0b_results/intensity_bias.json`](tier0b_results/intensity_bias.json) y [`tier0b_results/ssim_mask_split.json`](tier0b_results/ssim_mask_split.json). |

## Próximo paso

Al iniciar, invoca el skill `dwmri-tesis-progreso` (modo `resume`) o lee este documento completo.

- **La Evaluación 2 (2026-11-29) cambió las prioridades.** Los bugs detectados en FA/MD, MD-S2S, las filas supervisadas y la comparación secuencial se corrigieron en Tier 0b. Usar sus protocolos v2 en los siguientes experimentos.
- **Próxima acción sugerida (en orden):**
  1. **Local, sin GPU (Tier 0b, parte A):** gtab ExploreDTI corregida (`src/utils/gradients.py`). Stack DTI único y ROI = `Ω_ROI^eval` ya en los 7 brazos (`evaluate_dti_canonical`). Recálculo DTI por fila en `tmp/dti_v2/`. Protocolo de imagen v2 (clip principal, rescale en el apéndice) y fila *noisy input* en `tmp/image_v2/`. Parche de layout de MD-S2S hecho. Evaluación secuencial hecha (ventana clamped). Checkpoints estrictos, inferencia sembrada, rutas sin colisión y Plain-CNN-2D hechos.
  2. **Tier 0b cerrado en local (2026-12-23).** Infer y retrain ya estaban en el job `tier0b-l4-d13d`. El post no hace falta: las métricas v2 salen de los registries y de los JSON de MD-S2S. Tabla: [`tier0b_results/dbrain_v2_table.csv`](tier0b_results/dbrain_v2_table.csv).
  3. **Manuscrito v2 (2026-12-28):** tablas, figuras y narrativa actualizadas.
  4. **Tier 0c cerrado (2026-12-29):** ver la sección [Tier 0c](#tier-0c--entregable-sin-nada-incorrecto).
  5. **Tier 1a cerrado (2026-12-30):** frases de Patch2Self, `K` y comparaciones de una semilla corregidas. Enviar el [PDF](../paper/Sepulveda_dwmri_restormer.pdf) al asesor.
  6. **Tier 1b cerrado (2026-12-31):** sesgo de intensidad versionado en [`tier0b_results/intensity_bias.json`](tier0b_results/intensity_bias.json).
  7. **Tier 1c cerrado (2026-12-31):** el manuscrito separa el piso Rician del exceso de cada modelo y reporta SSIM-ROI en el recorte y dentro de la máscara.
  8. **Tier 1p cerrado (2026-12-31):** SSIM dentro de la máscara de las 6 filas de `tab:3d_vs_2d`. Restormer-2D no gana dentro de la máscara; el texto sigue la regla.
  9. **Tier 1d cerrado (2027-01-01):** 54 jobs de inferencia retirados del manifest; la regla `inference_variants` y el validador impiden que un barrido de inferencia entrene o pise métricas. Siguiente: Tier 1e y el resto de Tier 1, y la propuesta S²-Hybrid (Tier 2).

## Entorno y flujo de GPU (Lightning AI)

- El entorno **local no tiene GPU**. Las pruebas que requieran GPU se corren en **Lightning AI**.
- Flujo para un job con GPU:
  1. `commit` + `push` de la rama `main` con los últimos cambios.
  2. En Lightning AI, `pull` de `main` antes de ejecutar.
  3. Correr el job GPU allá; traer resultados/métricas y registrarlos aquí (Changelog + hoja de ruta).
- Sin GPU en local: edición del `.tex`, figuras ya generadas, docs y análisis.

## Mecanismos de continuidad entre sesiones

- **Regla always-applied** `.cursor/rules/tesis-cierre-continuity.mdc`: obliga a leer esta bitácora al iniciar y a actualizarla al terminar; documenta el flujo GPU. (Creada.)
- **Skill** `dwmri-tesis-progreso`: `resume` (retomar: lee bitácora + referencias) y `checkpoint` (registrar avance). Para traspaso completo a otro agente, `dwmri-handoff`.
- **Skill** `dwmri-plan-con-tests` y regla always-applied [`.cursor/rules/planes-con-tests.mdc`](../.cursor/rules/planes-con-tests.mdc): todo plan de implementación trae pasos, unit tests y código crítico.

## Hoja de ruta (estado)

Referencia detallada: plan `tesis_dwmri_evaluacion` (ver "Registro de planes").

### Tier 0 — Mínimo para defender (barato, sin GPU pesada)
- [x] 15 `\todo` eliminados/resueltos y `todonotes` quitado; PDF recompila limpio (52 págs, sin refs indefinidas). Los 3 `\todo` de figuras Stanford se convirtieron en prosa; se añadieron referencias en el cuerpo a `fig:stanford_2d3d` y `fig:stanford_fixels` (antes colgaban sin citar).
- [x] MP-PCA reabierto en la Evaluación 2 y recalculado en Tier 0b (salida nativa, gtab corregida, ROI del paper). Números en [`tier0b_results/dbrain_v2_table.csv`](tier0b_results/dbrain_v2_table.csv).
- [x] MD-S2S: layout `(X,Y,Z,V)` y re-inferencia `--skip-train` hechas. PSNR-ROI clip σ=0.10: **26.34** (el 15.28 del paper era el layout invertido). Números en [`tier0b_results/dbrain_v2_table.csv`](tier0b_results/dbrain_v2_table.csv).
- [x] Consistencia numérica confirmada: sin valores viejos (23.82/26.90/23.39/0.2499/0.2577/26.88/23.22); canónicos K16 (26.93/23.43/0.2238/0.2575) uniformes en tablas y narrativa; seeds 91021/91022, sin "seed 42".
- [x] Pseudocódigo (`Algorithm~\ref{alg:sampling}`) de los modos RGS y secuencial añadido en Sampling Strategy Ablations.

### Hallazgos de verificación Tier 0

- **Superado por la Evaluación 2.** El diagnóstico de MD-S2S de esta sección ("no es un desajuste de referencia/layout") era incorrecto: la referencia sí es la GT correcta, pero las utilidades compartidas reciben el eje equivocado. La fila `num_volumes_24` es una corrida obsoleta (anterior al fix de de-normalización) y se descarta. Detalle en [`2026-11-29_review_code_mds2s.md`](../src/discussion/threads/2026-11-29_review_code_mds2s.md).

### Tier 0b — Corrección de la medición (cerrado en local, 2026-12-23; integrado al `.tex` el 2026-12-28)

Parte A, local sin GPU:
- [x] Decodificar la b-matrix ExploreDTI `[bxx, 2bxy, 2bxz, byy, 2byz, bzz]` en [`src/utils/gradients.py`](../src/utils/gradients.py) y `DBrainDataLoader.load_gradient_table`. Condición del diseño direccional en el archivo real: **1.58** (antes 1.1e8). Slab central de la GT b2500: mediana de FA **0.368**, mediana de MD **6.68e-4 mm²/s**; la compuerta de sanidad pasa. Tests: `tests/test_dbrain_gradient_table.py`, `tests/test_rewrite_dbrain_bvecs.py`. Sidecars locales reescritos en `tmp/paper_final_k16_dbrain_exports/arrays/*/bvecs` (respaldo `bvecs.corrupt_bmatrix_cols345`).
- **Sigue inválido hasta el recálculo:** FA/MD/AD/RD ya guardados en registries y `metrics.json` de las filas neuronales. Los colectores (`collect_paper_artifacts.py`, `summarize_registry.py`) ahora dejan en blanco todo DTI sin `dti_protocol_version == 2`. Las filas FiLM de D-Brain hay que re-entrenarlas en Lightning porque `q_t` usaba las direcciones corruptas.
- [x] ROI del DTI = `Ω_ROI^eval` y un único stack DTI para todos los brazos (b0 GT limpios, salida nativa, gtab completa). API `evaluate_dti_canonical` en DRCNet/Restormer 3D y 2D, P2S, MD-S2S y MP-PCA. Test real del input ruidoso (σ=0.1): ROI 506452 vóxeles, FA-MAE 0.0464, MD-MAE 5.94e-5 mm²/s. Tests: `tests/test_dti_canonical_protocol.py`.
- [x] Recalcular FA/MD/AD/RD de **todas** las filas D-Brain y reportar MD en mm²/s. Números v2 en [`tier0b_results/dbrain_v2_table.csv`](tier0b_results/dbrain_v2_table.csv). El manuscrito v2 ya reporta esas unidades.
  - **Listas (v2, ROI 506452, DIPY 1.12.1; MD/AD/RD en mm²/s):** noisy σ=0.10: FA 0.0464, MD 5.95e-5. MP-PCA re-corrido en CPU con salida nativa, σ 0.05/0.10/0.15/0.20: FA 0.0151/0.0253/0.0371/0.0532, MD 3.78e-5/7.32e-5/1.10e-4/1.49e-4. P2S σ=0.10: FA 0.0615, MD 7.59e-5. Las métricas de imagen de MP-PCA (PSNR-ROI 33.33/28.44/25.54/23.55) y P2S (21.31) reproducen el paper, así que es la misma realización de ruido.
  - **Observación:** MP-PCA y P2S empeoran el MD frente al input ruidoso, y P2S también el FA. El array viejo de MP-PCA (con rescale) daba MD 5.71e-5, mejor que el nativo: el MD es sensible a la escala de intensidad (relevante para la decisión solo-clip vs rescale).
  - **No hay arrays válidos de filas neuronales.** Los exports locales de DRCNet3D/Restormer3D se infirieron sobre el ruido de la semilla **91022** (`export_dbrain_qualitative_volumes.sh` fijaba `train.seed=91022`; corregido a 91021). La correlación del residuo con el ruido 91021 es 0.13/0.11, frente a 0.25/0.35 con 91022. Las 29 filas restantes quedan `pending_lightning`/`pending_retrain` en el inventario.
  - **Resuelto el 2026-12-28:** las tablas reportan unidades físicas y las figuras cualitativas usan los arrays validados contra el CSV v2 (ver cierre del manuscrito).
- [x] Añadir la fila *noisy input* a las tablas. Números v2 en la tabla consolidada y en el manuscrito. Salida: [`tmp/image_v2/dbrain_image_rows.csv`](../tmp/image_v2/dbrain_image_rows.csv). Herramienta: `python -m paper_eval.dbrain_image_rows`. σ=0.10, variante clip (la del paper): PSNR 17.83, SSIM 0.3125, MSE 0.01648, PSNR-ROI 20.01, SSIM-ROI 0.3800, MSE-ROI 0.00999; FA-MAE 0.0464, MD-MAE 5.95e-5 mm²/s (idéntico a `tmp/dti_v2/`). Las cuatro σ (0.05/0.10/0.15/0.20), clip PSNR / PSNR-ROI: 23.92/26.01, 17.83/20.01, 14.30/16.57, 11.81/14.17. FA 0.0237/0.0464/0.0667/0.0848, MD 3.15e-5/5.95e-5/8.42e-5/1.10e-4. Clip y rescale difieren ≤ 0.005 dB en el input ruidoso.
- [x] Decidir el post-proceso de evaluación: **solo-clip es el número principal** (lo que ya dice el paper, línea 655). El rescale min–max por volumen queda como variante de apéndice. Un solo `evaluate_image_canonical` calcula las dos; `metrics.json` guarda el clip y `image_metrics.json` guarda ambas (`image_protocol_version == 2`). Los seis productores de tablas D-Brain lo usan (DRCNet/Restormer 3D, ambos 2D, P2S, MP-PCA). Los flags `rescale_to_01` del manifest se ignoran y se anotan en `run_manifest.json`. Los colectores etiquetan filas viejas como `image_postprocess=rescale_per_volume` (no se borran: son válidas, con otra política). Tests: `tests/test_image_protocol.py`, `tests/test_dbrain_image_rows.py`.
  - **Efecto medido en los arrays que ya existen (rescale − clip, PSNR / PSNR-ROI):** MP-PCA σ 0.05/0.10/0.15/0.20: +3.80/−0.57, +2.99/+1.18, +3.46/+2.61, +4.03/+3.95 dB. El PSNR-ROI del paper (33.33/28.44/25.54/23.55) es la variante rescale; con clip queda 33.90/27.27/22.93/19.60. P2S σ=0.10: rescale **empeora** (−1.70 / −3.74 dB). Con clip, P2S supera al input ruidoso en PSNR full (19.36 > 17.83); con rescale queda por debajo (17.66). La correlación del residuo de P2S con la semilla 91021 es 0.112 frente a 0.111 con 91022: el margen 0.02 de `check_noise_realization` no aplica a un denoiser que ya quitó el ruido; se acepta si la semilla esperada gana.
  - **Diferido:** `tab:stanford_k_sweep` sigue en números rescale (los runners 3D/2D ahora reportan clip también para Stanford; no se reescribió la tabla). Quitar los flags inertes de `paper_manifest_final.yaml`, `validate_protocol_final.py`, `rerun_k16_*.sh` y los `config.yaml`.
- [x] Parchear el layout de evaluación de MD-S2S (`src/mds2s/run.py`) y guardar el volumen nativo. `zvxy_to_xyzv` recorta a `data.take_z=96` y a partir de ahí `evaluate_image_canonical` y `evaluate_dti_canonical` ven `(X,Y,Z,V)`. El export (solo si hay GT limpia y `MDS2S_SAVE_VOLUME_DIR`) escribe `denoised_mds2s_native_xyzv.npy` (`dwi01_npy`) y `denoised_mds2s.npy` (`array`, vía `save_arm`); ya no existe `denoised_mds2s_raw.npy`. `--checkpoint` falla si el archivo no está; `--mc-dropout` (apagado por defecto) escribe en `inference_mc_dropout/`. Test real de esta ruta con el input ruidoso σ=0.10: ROI 506452, clip PSNR 17.829, PSNR-ROI 20.006. Tests: `tests/test_mds2s_eval_layout.py`. Se eliminó `paper_eval/finalize_mds2s_dbrain_volume.py` (solo sabía leer el array contaminado).
- [x] Arreglar la evaluación secuencial. `sequential_target_orders` (`sliding_target_clamped_edges`) en DRCNet 3D, Restormer 3D y 2D: el target sigue en el canal K-1, los volúmenes interiores usan la ventana de entrenamiento y los de borde (0..K-2) usan la ventana más cercana que los contiene. Ya no se copia el input ruidoso. También: el 2D dividía la salida por Z, y Restormer evaluaba los K canales de cada ventana para quedarse con uno. Los colectores dejan en blanco (o `read_run_metrics_row` rechaza) las filas secuenciales sin esa `window_policy`. Tests: `tests/test_sequential_reconstruction.py`. `consolidate_results.py` no alimenta las tablas y no justifica un re-run.
  - **Manuscrito (cuando vuelvan los números):** declarar la convención clamped en L417 y `alg:sampling`, y reescribir L389, L417, L443 y las filas Sequential de `tab:sampling_ablations` y `tab:objective_controlled_ablation` con el número de la pasada igualada (`N_p=192`), no con el 23.60 de la evaluación vieja.
  - **Re-runs en GPU (sí, los que dejen el número más exacto).** Un riesgo de medición no se publica como nota al pie si Lightning lo cierra. Para este ítem:
    1. **Re-inferir, obligatorio.** `drcnet_dbrain_seq_k16_ablation` y `restormer_dbrain_seq_k16_ablation`, con `save_denoised_npy=true` y semilla 91021, en la tanda Lightning. Las máscaras de Restormer ya salen de `resolve_inference_seed`, así que el orden dentro de la tanda no cambia el resultado. Criterio: ningún volumen igual al input ruidoso, `window_policy == sliding_target_clamped_edges`, y el PSNR-ROI clip de DRCNet secuencial claramente por encima de 23.60 y del ruidoso 20.01.
    2. **Igualar pases, recomendado en la misma tanda.** El secuencial publicado usaba `N_p=12` y RGS `N_c×N_p=192`. Re-inferir el secuencial también con `N_p=192` sobre el mismo checkpoint (sin re-entrenar). Ese es el número de la comparación. `N_p=12` solo se conserva si hace falta la columna de tiempo del protocolo original.
    3. **Re-entrenar el borde, solo si el subconjunto lo pide.** Los volúmenes 0..K-2 nunca fueron targets en el entrenamiento (L417); la ventana clamped los denoisa igual. Al volver el array, medir PSNR-ROI en 15..59 y en 0..14. Si el borde queda tan por debajo que mueve la conclusión, re-entrenar el secuencial con la misma convención clamped (el borde sí entra como target) y volver a inferir. Ese re-entrenamiento es el número más exacto; no se deja el `# TODO: tech debt` de `utils/sequential_windows.py` como sustituto.
- [x] Arreglar rutas de checkpoint de los jobs de inferencia y el fallback silencioso a red aleatoria (`utils/checkpoint.py`); sembrar el muestreo de contextos en inferencia; evitar colisiones de rutas (mask_p). `load_model_for_inference` falla si falta el archivo o no coincide el state dict. La inferencia usa `resolve_inference_seed`. `data.noise_seed` (default = `train.seed`) fija el ruido. `run_dirs` añade `_var_` solo fuera de los ajustes del paper, y `ensure_training_dir` rechaza un directorio con pesos de otra config salvo `--resume`. Los 16 jobs `--skip-train` ya no traen `--checkpoint`. Tests: `test_checkpoint_loading.py`, `test_inference_seed.py`, `test_noise_seed.py`, `test_run_paths.py`, `test_manifest_inference_jobs.py`.
- [x] Hacer reproducible Plain-CNN-2D (`TypeError` con `orientation_info`). `DenoiserNet2D.forward` acepta el argumento y lo ignora. Test: `test_plain_cnn_2d.py` (humo de `fit_model` con los tres backbones 2D y recarga estricta).

Parte B, Lightning (después de commit + push):

#### Tier 0b parte B: ejecución en Lightning (estado vivo)

Plan: `.cursor/plans/tier_0b_run_cuidadoso_c6eb0642.plan.md`. Retomar con `python -m paper_eval.tier0b_gates --stage status --root . --out tmp/tier0b`. El handoff `.cursor/handoffs/2026-12-07_tier0b_gpu.md` está en el disco de este studio; esa carpeta está en `.gitignore`, así que no viaja con el commit.

- [x] Paso 1 (CPU, 2026-12-07): `uv sync`, pytest 342 passed / 9 skipped / 0 failed. Dry-run `infer` = 29 jobs (24 híbridas + `mds2s_s005/s010/s015/s020` + `mds2s_s010_mcdropout`). Dry-run `retrain` = 4 (`drcnet_supervised_s010`, `restormer_supervised_s010`, `drcnet_film_k16`, `restormer_film_k16`), sin entrenar MD-S2S. El NIfTI b2500 y su b-matrix responden `OSError [Errno 5]`; `dbrain` no se enlazó. `git push --dry-run origin main` falla: el studio no tiene GitHub conectado.
- [x] Paso 2 (CPU): `src/paper_eval/tier0b_gates.py` y `tests/test_tier0b_gates.py` (17 passed, 1 skipped opt-in real).
- [x] Paso 3 (CPU): plan copiado, este handoff y el commit de las compuertas. El push queda pendiente hasta conectar GitHub o hacerlo desde la laptop.
- [x] Paso 4 (L4, 2026-12-13): smoke, `tmp/tier0b/gates/smoke.json`, resumen: `smoke: PASS=8 WARN=1 FAIL=0 gpu_hours=0.20 rows=plain_cnn_2d_k16__smoke`. Probe `tier0b-probe-cpu-d13` leyó `PROBE_SHAPE 128 128 97 66`. El primer L4 (`tier0b-l4-d13`) murió en la compuerta por un `KeyError: objective_mode` en filas Restormer/2D; el arreglo está en el commit local `0bbdad1` y el job `tier0b-l4-d13d` lo aplicó en el disco del studio antes de correr.
- [x] Paso 5 (L4): infer, `infer: PASS=61 WARN=6 FAIL=0`, 24.38 h. WARN: `drcnet_angular_only_k16`, `drcnet_rgs_k16_s015`, `drcnet_rgs_k16_s020`, `restormer_rgs_k16_s005`, `restormer_rgs_k16_s020`, `restormer_seq_k16`. 29/29 filas `succeeded`.
- [x] Paso 6 (L4/CPU): las 4 filas de retrain terminaron (11.71 h). La primera compuerta falló por `train.mask_p=0.3` en supervised; ese valor no entra al entrenamiento supervised (máscara de unos y target limpio). Re-chequeo en CPU: `retrain: PASS=10 WARN=1 FAIL=0`, WARN `restormer_film_k16` (PSNR-ROI 25.71 vs 22.69).
- [x] Paso 7-8: el post en Lightning se detuvo en `drcnet_angular_only_k16` porque el chequeo de ruido no aplica a un modelo angular-only (corr 0.0902 vs 0.0897). Esa fila se conserva (PSNR-ROI 18.26). El `tgz` ya no hace falta: los registries y los JSON de MD-S2S están versionados en [`tier0b_results/`](tier0b_results/). Cierre local el 2026-12-23: tabla de 45 filas, Patch2Self en 4 σ (σ=0.10 reprodujo 25.05 dB), `edge_report.json` con 2 pares y `retrain_edge=false`.

- [x] Re-inferir MD-S2S para σ ∈ {0.05, 0.10, 0.15, 0.20} con `--skip-train`. Hecho en la ola `infer` del job `tier0b-l4-d13d`. JSON en [`tier0b_results/mds2s/`](tier0b_results/mds2s/). PSNR-ROI clip: 29.73 / 26.34 / 22.81 / 19.57. MC-dropout σ=0.10: 26.26 (no entra al paper salvo decisión posterior). Receta original, ya ejecutada:

```bash
for s in 0.05 0.1 0.15 0.2; do
  ck="$PAPER_OUT/mds2s/checkpoints/dbrain/bvalue_2500/num_volumes_60/noise_sigma_${s}/learning_rate_0.0001/best_loss_checkpoint.pth"
  MDS2S_SAVE_VOLUME_DIR="$PAPER_OUT/mds2s_reeval/noise_sigma_${s}" \
  python -m mds2s.run --dataset dbrain --skip-train --checkpoint "$ck" \
    --seed 91021 --reproducible true --no-wandb --no-images --noise-sigma "$s"
done
MDS2S_SAVE_VOLUME_DIR="$PAPER_OUT/mds2s_reeval/noise_sigma_0.1_mcdropout" \
python -m mds2s.run --dataset dbrain --skip-train --checkpoint "$PAPER_OUT/mds2s/checkpoints/dbrain/bvalue_2500/num_volumes_60/noise_sigma_0.1/learning_rate_0.0001/best_loss_checkpoint.pth" \
  --seed 91021 --reproducible true --no-wandb --no-images --noise-sigma 0.1 --mc-dropout
```

  `--mc-dropout` no pisa la variante por defecto. El paper usa la corrida sin MC-dropout (26.34 dB) salvo decisión posterior.
- [x] Re-inferir Res-CNN-2D y Restormer-2D con `N_p=12`. La ola `infer` ya usó `n_context_samples=16` y `n_preds=12` (192 pases). Tiempos nuevos: Plain-CNN-2D 3.61 s, Res-CNN-2D 8.70 s, Restormer-2D 48.46 s por volumen.
- [x] Filas "supervised": re-entrenadas con target limpio en la ola `retrain`. DRCNet supervised PSNR-ROI 29.48 y MD-MAE 4.06e-5 (mejor que el input ruidoso). Restormer supervised PSNR-ROI 27.08, pero MD-MAE 2.63e-4, más de 4 veces el input ruidoso: marcada en la tabla, no usarla como cota superior sin revisarla.
- [x] Re-inferir y re-entrenar las filas D-Brain de protocolo v2. Métricas en [`tier0b_results/dbrain_v2_table.csv`](tier0b_results/dbrain_v2_table.csv). El inventario YAML todavía dice `pending_*`; las tablas del paper se alimentan de la CSV versionada.

### Cierre del manuscrito v2

- [x] Actualizar las seis tablas D-Brain con [`paper_tables.py`](../src/paper_eval/paper_tables.py). La [fuente consolidada](tier0b_results/dbrain_v2_table.csv) mantiene las 45 filas y sus valores originales, añade MSE, parámetros, tiempos medidos y GPU, y enlaza cada fila a su fuente cruda.
- [x] Actualizar resultados, Métodos, abstract, discusión y conclusión en el [manuscrito](../paper/Sepulveda_dwmri_restormer.tex). Los fragmentos auditables y sus operaciones están en [`paper_claims_v2.yaml`](paper_claims_v2.yaml). Incluye WLS, seis b0 limpios, MD en unidades físicas, entrenamiento 2D en una sola etapa, ventana secuencial clamped, 192 predicciones por volumen en los brazos DRCNet/Restormer, y hardware/tiempos diferenciados de Stanford.
  - Los tiempos de entrenamiento se estimaron con `control_metrics.sec_per_epoch × train_config.epochs`, sin incluir reconstrucción, en los registries locales de `tmp/paper_final_k16_out/`, `tmp/paper_final_k16_rerun_20260628T042410Z/` y `tmp/paper_final_k16_restormer3d_large/`. La corrida DRCNet de 1.159 h se presenta como 1.2 h al redondear a un decimal.
- [x] Regenerar las tres figuras numéricas desde el CSV; las líneas de MP-PCA, Patch2Self y MD-S2S no presuponen tiempos. Regenerar las tres cualitativas con los seis brazos verificados contra PSNR-ROI v2 y máscara de 506,452 vóxeles. Solo se descargó el export nativo de MD-S2S de `tier0b-l4-d13d`; no se repitió inferencia en GPU.
- [x] Validación local: Ruff y `paper_tables --check` pasan; pytest completo: 417 aprobadas, 8 omitidas (pruebas opt-in con datos reales o CUDA). [PDF](../paper/Sepulveda_dwmri_restormer.pdf) de 46 páginas sin referencias indefinidas, con las 42 filas renderizadas de las seis tablas cotejadas con el generador. Se conservaron los valores de notación, calendario de entrenamiento y Stanford.
- [ ] Revisar con el asesor la contribución redactada. Tier 1a ya está cerrado; el PDF de 53 páginas se puede enviar. La alerta de MD de Restormer supervisado y las réplicas de semilla ya están en el manuscrito. La brecha respecto de MD-S2S es descriptiva, no una prueba de equivalencia.

### Tier 0c — Entregable sin nada incorrecto

Plan: [`.cursor/plans/tier_0c_entregable_tesis_e9349e0c.plan.md`](../.cursor/plans/tier_0c_entregable_tesis_e9349e0c.plan.md). Diagnóstico en [Evaluación 3](#evaluación-3--2026-12-28--patch2self-de-dipy-y-revisión-de-figuras).

**Regla de calidad:** nada incorrecto ni ilegible entra al documento. Se corrige, aunque haya que correr en Lightning (CPU o GPU). Si no se puede corregir, se elimina. "No hay GPU en local" no es motivo para dejarlo.

- [x] Paso 1: bitácora, regla de calidad y Evaluación 3. Test: `test_ledger_tracks_t0c`.
- [x] Paso 2: Patch2Self propio (OLS exacto) en D-Brain (4 σ) y Stanford. Tests: `test_p2s_exact.py`. D-Brain PSNR-ROI 31.110 / 25.511 / 21.609 / 18.567; Stanford corrido en `backend_exact_ols`.
- [x] Paso 3: revisión por dirección de las 45 filas. Tests: `test_good_arm_passes`, `test_copied_direction_fails`, `test_audit_report_covers_every_row`. Reporte: [`tier0b_results/direction_audit.json`](tier0b_results/direction_audit.json) (45 filas, 0 FAIL).
- [x] Paso 4: MD de Restormer supervised. Causa escrita en el manuscrito: 28,250 vóxeles de la ROI (5.6 %) con DWI $\le 0$, 83.7 % del error de MD. MD-S2S: 628 vóxeles y 3.6 %. Números en [`tier0b_results/md_nonpositive.json`](tier0b_results/md_nonpositive.json). Test: `test_nonpositive_share`.
- [x] Paso 5: CSV, tablas y frases con Patch2Self exacto. Tests: `test_only_expected_rows_change`, `test_rankings_against_patch2self`, `test_md_scale_and_tie`.
- [x] Paso 6: diagramas desde código. Tests: `test_pipeline_labels_match_method`, `test_sequential_marks_match_sampler`, `test_diagrams_match_models`.
- [x] Paso 7: figuras de resultados. FA/MD, cualitativa, Pareto y Stanford corregidos; fixels y DWI de Stanford consolidados en 2 figuras. Tests: `test_maps_ignore_background`, `test_fonts_are_readable`, `test_every_float_is_referenced`. PDF revisado página por página.
- [x] Paso 8: recorte del ruido, Angular-Only, Stanford, memoria y mancha de MD-S2S. Tests: `test_noise_clipping_is_stated`, `test_unsupported_statements_are_gone`.
- [x] Paso 9: DDM2, Patch2Self2, SSDLFT y sesgo Rician. Test: `test_required_citations`.
- [x] Paso 10: 8 réplicas en el job L4 `tier0c-seeds-l4`, compuerta `seeds` con 0 FAIL y tabla [`tier0b_results/seed_replicates.csv`](tier0b_results/seed_replicates.csv). La ventaja de RGS no es positiva en las 6 comparaciones; el manuscrito lo dice. Tests: `test_seed_jobs_change_only_training_seed`, `test_replicates_match_registry`, `test_sampling_claim_follows_rule`.
- [x] Paso 11: ruff, pytest, PDF de 51 páginas revisado, checkpoint, commit y push. Test: `test_t0c_is_closed`.

### Afirmaciones del `.tex` que cambian (registro histórico de Tier 0b)

Fuente: [`tier0b_results/dbrain_v2_table.csv`](tier0b_results/dbrain_v2_table.csv). Las líneas y los números viejos corresponden al diagnóstico del 2026-12-23; para la redacción final ver el [manuscrito](../paper/Sepulveda_dwmri_restormer.tex) y sus [afirmaciones auditables](paper_claims_v2.yaml). Una sola semilla: las diferencias de 0.4–0.5 dB no tienen intervalo.

| Línea | Afirmación actual | Número viejo | Número v2 |
| --- | --- | --- | --- |
| 33 | Hybrid RGS "substantially improves upon Patch2Self and MD-S2S" | MD-S2S 15.28; P2S 21.31; DRCNet 26.93 | MD-S2S **26.34**; P2S **25.05**; DRCNet **26.16**; Restormer **25.67**. MD-S2S queda 0.18 dB por encima de DRCNet |
| 33 | Restormer mejor K-sweep en $K=10$ (26.60) | K=10, 26.60 | Mejor Restormer: **K=5, 26.15**. DRCNet sigue en K=16 (**26.16**) |
| 33 | Restormer-2D supera a Restormer3D en PSNR-ROI, SSIM-ROI y FA-MAE | 25.25 vs 23.43; FA 0.2232 vs 0.2238 | PSNR-ROI **27.00 vs 25.67**; SSIM-ROI **0.4914 vs 0.4904**; FA **0.0351 vs 0.0334** (FA ya no favorece a 2D) |
| 33 | FiLM baja PSNR-ROI | DRCNet 26.93→26.24; Restormer 23.43→22.69 | DRCNet **26.16→25.06**; Restormer **25.67→25.71** (Restormer ya no baja) |
| 51 | El muestreo aleatorio supera a las ventanas secuenciales en ROI PSNR | DRCNet +3.33; Restormer +1.79 | DRCNet **+0.43** (26.16 vs 25.73); Restormer **+0.49** (25.67 vs 25.18) |
| 348, 410, 543, 619, 699 | MD en "a.u." / no mm²/s | MD ~3400–4650 | MD en **mm²/s** (~6e-5–2e-4). Input ruidoso σ=0.10: **5.95e-5** |
| 381 | Hybrid RGS "substantially outperform" Patch2Self y MD-S2S | 26.93 vs 21.31 y 15.28 | 26.16 vs **25.05** y **26.34**. Ya no supera a MD-S2S |
| 385 | Angular-Only 10.87 dB | 10.87 | **18.26**, aún bajo el ruidoso 20.01 |
| 389 | Spatial-Only 24.47 supera a Sequential 23.60; queda 2.46 bajo Hybrid | 24.47 / 23.60 / 2.46 | Spatial **23.73**, Sequential **25.73**, Hybrid **26.16**. Sequential ahora supera a Spatial; Hybrid queda **0.43** sobre Sequential |
| 391 | Hybrid 26.93 y 0.5247 SSIM-ROI; mayor fidelidad de la ablación | 26.93 / 0.5247 | **26.16 / 0.4861**. Sigue siendo el máximo de esa ablación, con margen 0.43 dB |
| 402–405 | Tabla ablación por objetivo | ver paper | Angular 18.26 / 0.3467 / FA 0.1895 / MD 8.83e-5; Spatial 23.73 / 0.4537 / 0.0403 / 9.36e-5; Sequential 25.73 / 0.4823 / 0.0377 / 7.62e-5; Hybrid **26.16 / 0.4861 / 0.0363 / 7.59e-5** |
| 443 | RGS vs secuencial: 23.60→26.93 y 21.64→23.43; FA DRCNet empeora | +3.33 y +1.79; FA 0.2390→0.2575 | **25.73→26.16** y **25.18→25.67**. FA DRCNet **0.0377→0.0363** (ahora mejora); Restormer **0.0368→0.0334** |
| 456 | DRCNet máximo en K=16 (26.93); Restormer máximo en K=10 (26.60); K=16 Restormer 23.43 | ver paper | DRCNet K=5/10/16/24/30: 25.14 / 25.25 / **26.16** / 25.34 / 24.59. Restormer: **26.15** / 26.02 / 25.67 / 25.47 / 25.87 |
| 458 | Restormer favorece K=10; se retiene K=16 porque es óptimo para DRCNet | K=10 | DRCNet sigue óptimo en K=16. Restormer favorece **K=5** |
| 504 | Plain-CNN-2D máximo de `tab:3d_vs_2d` (27.11) | 27.11 | Máximo: **Restormer-2D 27.00**. Plain-CNN-2D **24.87**; Res-CNN-2D **26.30**; DRCNet3D **26.16** |
| 506 | Restormer-2D 25.25 vs Restormer3D 23.43; speedup 4.7× (26.7 vs 126.8 s) | 25.25 / 23.43 / 4.7× | **27.00 vs 25.67**; tiempos **48.5 vs 78.7 s** (~1.6×, ya con $N_p=12$) |
| 508 | Large Restormer +2.51 dB (23.43→25.94); mejor SSIM-ROI y MD-MAE | +2.51 | **25.67→26.70** (+1.04). SSIM-ROI large 0.4908 vs Restormer-2D 0.4914. MD large 7.66e-5, no el mejor |
| 550 | MP-PCA máximo en todo el barrido; DRCNet 29.76→23.52; Restormer 27.19→23.02 | rescale | Clip: MP-PCA **33.90→19.60**. DRCNet **30.45→18.59**. Restormer **31.34→19.44** |
| 552 | σ=0.05: DRCNet 29.76 vs P2S 23.74 y MD-S2S 16.77 | ver paper | DRCNet **30.45** vs P2S **29.42** y MD-S2S **29.73**. Restormer **31.34**, FA 0.0251 vs DRCNet 0.0291 |
| 554 | σ=0.15/0.20: DRCNet cerca de MP-PCA; Hybrid muy por encima de P2S y MD-S2S | 25.11 vs 25.54; 23.52 vs 23.55; MD-S2S 15.10 / 14.57 | σ=0.15: DRCNet **21.05**, MP-PCA **22.93**, MD-S2S **22.81**, P2S **21.43**. σ=0.20: DRCNet **18.59**, MP-PCA **19.60**, MD-S2S **19.57**, Restormer **19.44**. DRCNet ya no queda cerca de MP-PCA ni por encima de MD-S2S |
| 565–568 | `tab:sigma_sweep` | rescale / layout viejo | MP-PCA 33.90 / 27.27 / 22.93 / 19.60; P2S 29.42 / 25.05 / 21.43 / 18.44; MD-S2S 29.73 / 26.34 / 22.81 / 19.57; DRCNet 30.45 / 26.16 / 21.05 / 18.59; Restormer 31.34 / 25.67 / 22.20 / 19.44 |
| 608–623 | FiLM: DRCNet PSNR full +1.50 y ROI −0.69; Restormer ROI −0.74 | ver paper | DRCNet full **19.58→19.35** (−0.23), ROI **−1.10**. Restormer full **19.74→19.90** (+0.16), ROI **+0.04** |
| 668 | DRCNet pico K=16 26.93; Restormer pico K=10 26.60 | 26.93 / 26.60 | **26.16** en K=16; Restormer pico **26.15** en K=5 |
| 670 | MP-PCA 28.44 y FA 0.0898; MD 4650. P2S 21.31. MD-S2S 15.28 y FA 0.2298 | rescale / gtab rota / layout | MP-PCA **27.27**, FA **0.0253**, MD **7.32e-5**. P2S **25.05**, FA 0.0615. MD-S2S **26.34**, FA **0.0309** |
| 672 | DRCNet 23.90 / 0.4402 / 26.93; +5.62 vs P2S; +11.65 vs MD-S2S; FA 0.2575 | ver paper | **19.58 / 0.4035 / 26.16**; **+1.11** vs P2S; **−0.18** vs MD-S2S; FA **0.0363** (mejor que P2S 0.0615, peor que MD-S2S 0.0309 y MP-PCA 0.0253) |
| 674 | Restormer 22.98 / 23.43; FA 0.2238; 126.8 s | ver paper | **19.74 / 25.67**; FA **0.0334**; **78.7 s**. Sigue debajo de DRCNet en PSNR-ROI en K=16, con mejor FA |
| 676 | Supervised 22.92 y 22.60, por debajo de Hybrid RGS | 22.92 / 22.60 | DRCNet supervised **29.48** (sí supera). Restormer supervised **27.08**, MD-MAE **2.63e-4** (alerta) |
| tablas | Falta fila *noisy input* | — | σ=0.10: PSNR 17.83, PSNR-ROI **20.01**, FA 0.0464, MD **5.95e-5** |
| MD-MAE | (implícito: los denoisers mejoran MD) | MD a.u. | En σ=0.10 **ningún** modelo auto-supervisado ni MP-PCA mejora el MD del input ruidoso (5.95e-5). Solo DRCNet supervised (4.06e-5) |

Borde secuencial ([`tier0b_results/edge_report.json`](tier0b_results/edge_report.json)): DRCNet sequential edge 25.67 vs interior 25.76; Restormer 25.15 vs 25.18. `retrain_edge=false` en ambos pares. No se re-entrenó el borde.

### Tier 1 — Recomendado antes de defender (costo medio; requiere Tier 0b)

Dieciséis batches chicos, de 1a a 1p. Cada uno tiene su propio plan. Programar, correr en GPU y escribir en el paper son batches distintos. Regla fijada antes de correr: un valor de `mask_p` o de `K` es mejor que otro solo si gana en las 3 semillas. Todo Tier 1 suma unas 72 h de L4. Las horas salen de las duraciones de los registries; el costo extra de los promedios parciales no está medido.

La variabilidad por semilla ya está medida para `K=16` y σ=0.10: tabla [`tier0b_results/seed_replicates.csv`](tier0b_results/seed_replicates.csv). No cubre FiLM, los modelos 2D ni los otros niveles de ruido. Los jobs `*_ncontext24_seed_*_infer` ya no están en el manifest.

**Corregir lo que ya sabemos**

- [x] **Tier 1a — Frases que las semillas no sostienen.** Dónde: local. Qué: abstract, elección de `K`, comparación principal, discusión y conclusión; advertencia sobre las comparaciones de una semilla. Hecho cuando: ninguna frase generaliza la ventaja sobre Patch2Self y el PDF compila. Después se puede enviar al asesor. Depende de: ninguna. Plan: [`.cursor/plans/tier_1a_frases_semillas_1aa0210c.plan.md`](../.cursor/plans/tier_1a_frases_semillas_1aa0210c.plan.md). PDF recompilado: 52 páginas.
- [x] **Tier 1b — Medir el sesgo de intensidad.** Dónde: CPU. Qué: las 12 corridas con semilla y 5 filas de referencia; se bajaron los 6 arrays que faltaban. Hecho cuando: hay un JSON versionado con sesgo, PSNR-ROI, SSIM-ROI y FA por corrida. Depende de: ninguna. Plan: [`.cursor/plans/tier_1b_sesgo_intensidad_92d331a2.plan.md`](../.cursor/plans/tier_1b_sesgo_intensidad_92d331a2.plan.md). Reporte: [`tier0b_results/intensity_bias.json`](tier0b_results/intensity_bias.json). Compuerta `bias`: PASS=17, FAIL=0.
- [x] **Tier 1c — Llevar 1b al paper.** Dónde: local. Qué: el sesgo medido, separando el piso de ruido Rician del exceso de cada modelo, y, como exploratorio, que RGS gana en SSIM-ROI en 6 de 6 pares del recorte y en 5 de 6 dentro de la máscara. Los modelos 2D y Restormer-large pasan a 1p. Hecho cuando: el texto cita el JSON de 1b. Depende de: 1a, 1b. Plan: [`.cursor/plans/tier_1c_sesgo_al_paper_3fb41582.plan.md`](../.cursor/plans/tier_1c_sesgo_al_paper_3fb41582.plan.md). Reportes: [`tier0b_results/intensity_bias.json`](tier0b_results/intensity_bias.json) y [`tier0b_results/ssim_mask_split.json`](tier0b_results/ssim_mask_split.json). Compuerta `ssimsplit`: PASS=12, FAIL=0.

**Inferencia estricta y Pareto**

- [x] **Tier 1d — Retirar jobs peligrosos del manifest.** Dónde: local. Qué: se retiraron 54 jobs de 6 recetas (`n_context_sensitivity`, `n_preds_sensitivity`, `architecture_parity`, `n_context_stability`, `training_inference_gap_proxy`, `inference_time_grid`); el manifest queda en 94 jobs. La regla `paper_eval.manifest_rules.inference_variants` marca un job que repite el entrenamiento de otro y solo cambia la inferencia. Hecho cuando: un test impide que un barrido de inferencia entrene. Depende de: ninguna. Plan: [`.cursor/plans/tier_1d_manifest_seguro_767c9720.plan.md`](../.cursor/plans/tier_1d_manifest_seguro_767c9720.plan.md). Queda abierto: `manifest_dual_regime.yaml` entrena sin supervisión los jobs que llama supervisados (`train.supervised=true` sin prefijo), y el barrido de `N_c` en Stanford no tiene reemplazo.
- [ ] **Tier 1e — Inferencia estricta en DRCNet.** Dónde: CPU. Qué: promedio solo donde el vóxel estuvo enmascarado, más promedios parciales de `N_c` y `N_p`. Hecho cuando: el promedio completo no cambia. Depende de: ninguna.
- [ ] **Tier 1f — Inferencia estricta en Restormer.** Dónde: CPU. Qué: lo mismo que 1e, con sus mosaicos y pesos. Hecho cuando: el promedio completo no cambia. Depende de: 1e.
- [ ] **Tier 1g — Correr la inferencia estricta.** Dónde: Lightning (unas 5.4 h de L4). Qué: 6 checkpoints RGS, sin entrenar. Hecho cuando: se reproduce el PSNR-ROI publicado de las 6. Depende de: 1d, 1e, 1f.
- [ ] **Tier 1h — Estricta contra completa en el paper.** Dónde: local. Qué: comparar la inferencia estricta con la completa. Hecho cuando: el texto reporta las dos. Depende de: 1c, 1g.
- [ ] **Tier 1i — Figura de Pareto de `N_c` y `N_p`.** Dónde: local. Qué: calidad contra costo con los promedios parciales de 1g. Hecho cuando: la figura está en el PDF y citada. Depende de: 1g.

**Sensibilidad a `mask_p` y a `K`, con 3 semillas**

- [ ] **Tier 1j — Preparar las olas.** Dónde: CPU. Qué: `mask_p` en 0.1, 0.2, 0.5 y 0.7 para ambos modelos, con 3 semillas; `K` en 5, 10, 24 y 30 para DRCNet, con las 2 semillas nuevas. Hecho cuando: el dry-run da 12, 12 y 8 jobs, todos con rutas distintas. Depende de: ninguna.
- [ ] **Tier 1k — Correr `mask_p` en DRCNet.** Dónde: Lightning (unas 17 h de L4). Qué: los 12 jobs de DRCNet. Hecho cuando: las 12 corridas pasan la compuerta. Depende de: 1j.
- [ ] **Tier 1l — Tabla y texto de `mask_p`.** Dónde: local. Qué: la tabla de DRCNet, con la regla fijada. Hecho cuando: el texto dice si `p=0.3` gana en las 3 semillas. Depende de: 1k.
- [ ] **Tier 1m — Correr `mask_p` en Restormer.** Dónde: Lightning (unas 38 h de L4). Qué: los 12 jobs de Restormer, lanzados por semilla, unas 13 h cada una. Hecho cuando: las 12 corridas pasan la compuerta. Depende de: 1k.
- [ ] **Tier 1n — Correr el barrido de `K` en DRCNet.** Dónde: Lightning (unas 12 h de L4). Qué: `K` en 5, 10, 24 y 30 con las 2 semillas nuevas. Hecho cuando: las 8 corridas pasan la compuerta. Depende de: 1j.
- [ ] **Tier 1o — Llevar 1m y 1n al paper.** Dónde: local. Qué: la tabla de `mask_p` con Restormer y la elección de `K`. Hecho cuando: la tabla incluye a Restormer y la elección de `K` sigue la regla. Depende de: 1l, 1m, 1n.

**Extra, surgido de 1c**

El abstract, Resultados y Discusión dicen que Restormer-2D supera a Restormer3D en SSIM-ROI. El margen es de 0.0010 (0.4914 contra 0.4904) y el 61 % del recorte es fondo. En 1c, una ganancia de 0.0033 en el recorte se invirtió dentro de la máscara. Regla fijada antes de medir: si Restormer-2D no gana también dentro de la máscara, la ventaja en SSIM-ROI sale del abstract y de la Discusión, y Resultados reporta las dos cifras.

- [x] **Tier 1p — SSIM dentro de la máscara en 2D contra 3D.** Dónde: CPU. Qué: extender `ssimsplit` a las 6 filas de `tab:3d_vs_2d` (los 6 arrays ya están en local) y ajustar las frases de SSIM-ROI de Restormer-2D y Restormer-large. Restormer-2D no gana dentro de la máscara (0.9237 contra 0.9239); el margen del recorte viene del fondo. El modelo grande lidera dentro de la máscara (0.9287). Hecho cuando: las 6 filas están en un JSON versionado y el texto sigue la regla de arriba. Depende de: 1c. Plan: [`.cursor/plans/tier_1p_ssim_2d_3d_10b5f79d.plan.md`](../.cursor/plans/tier_1p_ssim_2d_3d_10b5f79d.plan.md). Reporte: [`tier0b_results/ssim_mask_split.json`](tier0b_results/ssim_mask_split.json). Compuerta `ssimsplit`: PASS=16, FAIL=0.

### Tier 2 — Para publicar en journal fuerte (costo alto, GPU)
- [ ] Evaluación multi-sujeto (bloqueador #1 para MedIA).
- [ ] Baseline neuronal reciente (DDM2 / Patch2Self2 / denoiser por difusión). Citar prior art hoy ausente (DDM2, SSDLFT, Patch2Self2).
- [ ] FA: re-medir primero (Tier 0b). Con la gtab correcta, MP-PCA nativo queda en 0.0253 frente a 0.0464 del input. El 0.0348 de DRCNet salió de un export con otra realización de ruido: hay que re-inferir. Después, pérdida Rician/SPD-aware o contexto con geometría.
- [ ] Evaluación real cuantitativa (test-retest / adquisiciones repetidas).
- [ ] Estadística formal (tests, intervalos de confianza).
- [ ] **Línea de investigación nueva: S²-Hybrid** (ver Evaluación 2 → propuesta). MVP de 2 semanas con la variante SH-LOO como fallback.

## Registro de evaluaciones

### Evaluación 4 — 2026-12-30 — Las semillas alcanzan otras frases del PDF

**Contexto:** Tier 0c midió tres semillas de entrenamiento para RGS contra secuencial y dejó el resto del PDF en la semilla 91021. Al preparar Tier 1, esas mismas corridas contradicen otras frases. Fuentes: [`tier0b_results/seed_replicates.csv`](tier0b_results/seed_replicates.csv) y [`tier0b_results/dbrain_v2_table.csv`](tier0b_results/dbrain_v2_table.csv).

- Frente a Patch2Self (25.51 dB): DRCNet: 1 de 3 semillas queda por encima; Restormer: 2 de 3. El abstract, la comparación principal y la conclusión presentan esa ventaja como resultado general.
- El PSNR-ROI de RGS cambia 1.47 dB entre semillas en DRCNet y 3.62 dB en Restormer. El barrido de `K` en DRCNet abarca 1.57 dB; Restormer-2D contra Restormer3D, 1.33 dB; FiLM en DRCNet, 1.10 dB. Esas comparaciones usan una sola semilla.
- Medición versionada en [`tier0b_results/intensity_bias.json`](tier0b_results/intensity_bias.json) (Tier 1b, 2026-12-31). El sesgo es la media de `clip(predicción) − limpio` en la ROI. El piso de ruido es el de la entrada ruidosa: +0.0233. DRCNet en 91021 queda en ese piso (+0.0233 RGS, +0.0231 secuencial). Las réplicas de DRCNet añaden un exceso de +0.008 a +0.017. Restormer añade exceso en 5 de 6 corridas; el máximo es Restormer RGS 91041, +0.0653 (exceso +0.042), 68 % del error. En las 12 corridas el sesgo explica entre 15 % y 68 % del error. Patch2Self y MP-PCA quedan en el piso; DRCNet supervisado, +0.0007.
- SSIM-ROI, versionado en [`tier0b_results/ssim_mask_split.json`](tier0b_results/ssim_mask_split.json) (Tier 1c, 2026-12-31). El recorte rectangular deja el 61 % de sus vóxeles fuera de la máscara. RGS gana SSIM-ROI en 6 de 6 pares del recorte y en 5 de 6 dentro de la máscara. El único par perdido dentro de la máscara es Restormer 91041 (−0.0017): ahí la ganancia del recorte (+0.0033) viene del fondo. En los 3 pares donde RGS pierde PSNR-ROI, la diferencia de sesgo² es al menos el 93.7 % de la diferencia de MSE-ROI. RGS tiene menor varianza del error en 5 de 6 pares.
- SSIM dentro de la máscara en `tab:3d_vs_2d` (Tier 1p, 2026-12-31), misma fuente. Restormer-2D gana SSIM-ROI en el recorte (0.4914 contra 0.4904) y no dentro de la máscara (0.9237 contra 0.9239): el margen viene del fondo. El modelo grande lidera dentro de la máscara (0.9287); su margen de 0.0048 sobre Restormer3D es menor que el rango de 0.0080 de ese baseline entre sus 3 semillas. El trato del modelo grande (sacar SSIM-ROI del abstract y de la Discusión, y dar las dos cifras en Resultados) se decidió después de medir, porque la regla previa solo cubría Restormer-2D.

### Evaluación 3 — 2026-12-28 — Patch2Self de DIPY y revisión de figuras

**Contexto:** tras actualizar el manuscrito v2, una inspección visual de las figuras y una auditoría numérica por dirección mostraron que el PDF todavía no es entregable. El detalle numérico está en el [plan de Tier 0c](../.cursor/plans/tier_0c_entregable_tesis_e9349e0c.plan.md); aquí solo el diagnóstico.

**Patch2Self (DIPY 1.12.1):**
- `version=3` (la usada en las tablas) lee mal los últimos `V % 5` volúmenes. En D-Brain, `V = 66`, el volumen 65 es copia del 64 y esa dirección queda cerca de 16.5 dB. Stanford tiene 160 volúmenes y no se afecta.
- `version=1` tampoco sirve con scikit-learn 1.8: `Ridge(copy_X=False)` centra los datos en su lugar y la predicción pierde la media de cada volumen.
- Decisión: implementación propia, OLS exacto con intercepto, cada dirección a partir de las otras `G-1`. Las salidas viejas se conservan en `backend_dipy_model_ols`; las nuevas van a `backend_exact_ols`. El hilo previo ya había señalado el desajuste de versión: [`2026-11-29_review_code_baselines_eval.md`](../src/discussion/threads/2026-11-29_review_code_baselines_eval.md).

**Figuras:**
- Contenido incorrecto: [`hybrid_rgs_description.png`](../paper/figures/hybrid_rgs_description.png) (pérdida en `m_i = 0`, target llamado Ground Truth), [`paperbanana-rgs_vs_sequential_schematic.png`](../paper/figures/paperbanana-rgs_vs_sequential_schematic.png) (`G-1` marcado como nunca target) y [`paperbanana-arch_restormer2d.png`](../paper/figures/paperbanana-arch_restormer2d.png) (bloques FiLM que el código 2D no tiene).
- Ilegibles o con mala escala: [`dbrain_fa_md_preservation.png`](../paper/figures/dbrain_fa_md_preservation.png) (el colormap se satura con el fondo), cualitativa de D-Brain, Pareto y paneles Stanford. Los fixels y las DWI por ROI se consolidan.

**Resto:** solo se había mirado el PSNR por dirección en 6 de 45 filas; Restormer supervised tiene un MD-MAE sin explicar; faltan citas de DDM2, Patch2Self2, SSDLFT y del sesgo Rician; la afirmación RGS contra secuencial necesita réplicas de semilla.

### Evaluación 2 — 2026-11-29 — Revisión paralela: tesis, código por modelo y propuesta geométrica

**Contexto:** antes de ir a Lightning, el usuario pidió revisar en paralelo (7 subagentes, uno por frente) la tesis, el código de cada modelo (lectura + chequeos en CPU, sin modificar código) y proponer una línea nueva con topología/variedades/grupos de Lie orientada a reducir cómputo. Reemplaza las conclusiones de la Evaluación 1 sobre MP-PCA y MD-S2S.

**Reportes (fuente; no se duplican aquí):**
- Tesis, ideas y enfoque: [`2026-11-29_review_thesis_approach.md`](../src/discussion/threads/2026-11-29_review_thesis_approach.md)
- DRCNet3D: [`2026-11-29_review_code_drcnet3d.md`](../src/discussion/threads/2026-11-29_review_code_drcnet3d.md)
- Restormer3D y large: [`2026-11-29_review_code_restormer3d.md`](../src/discussion/threads/2026-11-29_review_code_restormer3d.md)
- Backbones 2D: [`2026-11-29_review_code_2d_backbones.md`](../src/discussion/threads/2026-11-29_review_code_2d_backbones.md)
- MD-S2S: [`2026-11-29_review_code_mds2s.md`](../src/discussion/threads/2026-11-29_review_code_mds2s.md)
- P2S, MP-PCA y protocolo compartido: [`2026-11-29_review_code_baselines_eval.md`](../src/discussion/threads/2026-11-29_review_code_baselines_eval.md)
- Propuesta geométrica: [`2026-11-29_proposal_geometric_dwmri.md`](../src/discussion/threads/2026-11-29_proposal_geometric_dwmri.md)

**Lo que sí está bien (verificado numéricamente en CPU):** el núcleo de Hybrid RGS hace lo que dice el paper. El muestreo, la máscara `p=0.3` con ceros, la pérdida solo en vóxeles enmascarados y la J-invariancia en sitios supervisados pasan la prueba de perturbación en DRCNet3D, Restormer3D y los tres backbones 2D. Los conteos de parámetros coinciden (116,002; 0.174–0.182M; 2.103M; 14,241; 14,916; 148,867). Las métricas de imagen de MP-PCA, Patch2Self y los híbridos son comparables entre sí. Todos los tests existentes pasan.

**Hallazgos críticos (afectan números del paper):**
1. **Tabla de gradientes de D-Brain corrupta** (`src/utils/data.py:42-46`; encontrado por 4 subagentes por separado y verificado aquí). Los "bvecs" son `(byy, 2byz, bzz)` normalizados, no direcciones (cumplen \(y^2=4xz\)). **Todas las columnas FA/MD/AD/RD de D-Brain son inválidas**, así como el condicionamiento FiLM en D-Brain. Los MD "en miles" vienen de aquí; la nota "a.u." del paper es falsa. Con gtab correcta y ROI del paper: noisy FA-MAE 0.0464, DRCNet 0.0348, MP-PCA 0.0252.
2. **ROI del DTI ≠ `Ω_ROI^eval`** (cubre ~92% del volumen). Con el protocolo actual el input ruidoso le gana en FA a todos los métodos.
3. **MD-S2S evaluado en layout equivocado** (`(Z,V,X,Y)` en utilidades `(X,Y,Z,V)`). Sus 15.28 dB son artefacto (confianza ~95%). Re-inferencia sin re-entrenar.
4. **MP-PCA con ruta DTI desalineada**; su FA 0.0898 no es comparable (con el protocolo de los demás: 0.2525 bajo la gtab rota).
5. **Filas "supervised" no supervisadas:** DRCNet (`fit.py:163`) y Restormer (`fit.py:131`) entrenan contra el target ruidoso con pérdida en todo el volumen.
6. **Evaluación secuencial contaminada:** 15 de 60 volúmenes vuelven como input ruidoso. La brecha real RGS vs secuencial es ~0.9 dB, no 3.33; "Spatial-Only supera a Sequential" se invierte.
7. **Post-proceso no declarado:** rescale min–max por volumen antes de las métricas (+4.06 dB PSNR full, +0.75 dB PSNR-ROI en DRCNet).
8. **2D con `N_p=5` y sin schedule progresivo:** tiempos y speedup 4.7× inflados (~2× real); la comparación Restormer-2D vs 3D no está controlada.

**Hallazgos mayores:** inferencia sin semilla (FA-MAE varía 0.219–0.259 entre corridas idénticas); jobs de inferencia que cargan una red aleatoria sin aviso; ablación por objetivo con distinto número de pases de inferencia (192 vs 12–16); Restormer-large con batch 24/24/64 en una L4 (no T4); overlap de tiles = 1 deja inerte el peso gaussiano; Patch2Self corre DIPY `version=3` (no el método 2020 citado); FiLM overhead 3.9% (no 3.4%); Plain-CNN-2D no es reproducible con el código actual.

**Tesis, ideas y enfoque:**
- Sigue alcanzando para la tesis, con la condición de incluir la auditoría tensorial y una declaración honesta sobre FA.
- La reducción de cómputo **no está demostrada**: `K=5→30` cambia poco el costo. El costo real es el ensamble de inferencia (11,520 pases por dataset) y el entrenamiento por sujeto. El candidato de eficiencia real es el backbone 2D ligero con inferencia recortada.
- Novedad estrecha frente a prior art no citado (DDM2, SSDLFT, Patch2Self2). Lo defendible: contexto angular aleatorio re-muestreado como augmentation más blind spot solo en el target.
- Venue hoy: MICCAI CDMRI workshop, ISBI, MCPR o revista aplicada. Tras Tier 2: MRM, NeuroImage o NMR in Biomedicine.

**Propuesta geométrica (ranking por reducción de cómputo):**
1. **S²-Hybrid:** blind spot sobre pares (vóxel, dirección) en \(\mathbb{R}^3\times S^2\), con codificación de q-space SO(3)-equivariante e invariante a permutaciones. Un solo modelo para cualquier `K`/`G`/protocolo, inferencia estrictamente J-invariante con particiones complementarias. Estimado: de 11,520 a ~8 pases por dataset (~230–500× menos FLOPs en D-Brain). Plan de 6 semanas, MVP de 2, ~25 GPU-h en T4.
2. **SH-LOO:** armónicos esféricos leave-one-out como canales para los backbones diminutos (16–48× menos pases; fallback de bajo riesgo).
3. **Cabeza/pérdida SPD** (Log-Euclídea / afín-invariante): cómputo neutro, ataca FA.
4. **Integradores en grupos de Lie / Magnus** (profundidad continua): ganancia de cómputo ≤1.5×; valor teórico (vínculo con Bloch–Torrey).
Prerrequisito: corregir la gtab (Tier 0b).

**Impacto en el manuscrito:** reescribir *Normalization* y *Evaluation Metrics* (post-proceso, ROI del DTI, política de b0); reportar MD en mm²/s; añadir la fila *noisy input*; actualizar `tab:main_comparison`, `tab:sigma_sweep`, `tab:objective_controlled_ablation`, `tab:sampling_ablations` y `tab:3d_vs_2d`; revisar la narrativa de FA, MD-S2S (+11.65 dB), secuencial y supervised; citar el prior art faltante.

### Evaluación 1 — 2026-11-26 — Revisión integral del manuscrito

**Contexto:** El asesor no estaba respondiendo; el usuario pidió una opinión sincera sobre si la tesis alcanza para graduarse de la maestría en Ciencias de la Computación del CIMAT, y qué falta (experimentos, correcciones, comparaciones, publicabilidad).

**Veredicto:** El alcance, el rigor técnico y la originalidad son **más que suficientes para la tesis de maestría**. El cuello de botella no es la cantidad de trabajo, sino (1) limpieza del documento, (2) un par de reruns de verificación y (3) debilidades científicas que lo separan de una publicación en revista fuerte.

**Fortalezas:**
- Contribución propia y defendible: **Hybrid RGS** (contexto angular tipo Patch2Self + enmascaramiento espacial tipo Self2Self sobre subconjuntos aleatorios de `K ≪ G` gradientes), con framing "architecture-agnostic" (DRCNet3D, Restormer3D/2D, CNNs 2D).
- Tratamiento teórico honesto de **J-invariancia**: distingue dónde es estricta (sitios enmascarados en entrenamiento) y dónde no (ensamble de inferencia por volumen completo); incluso deriva el estimador estricto `eq:strict-masked-inference`.
- Amplitud experimental: comparación principal, ablación controlada por objetivo, sampling secuencial vs RGS, barrido de `K`, capacidad/dimensionalidad 2D vs 3D, robustez a `σ`, FiLM, generalización real con Stanford (fixels CSD/DTI).
- Honestidad científica: reconoce que MP-PCA gana en FA, que FiLM degrada PSNR-ROI, y que Stanford no tiene ground truth.

**Diagnóstico (hallazgos):**
- **15 notas `\todo` visibles** en el `.tex` (líneas 50–77, 168, 698, 791, 814, 817); en modo `preprint` se imprimen en el PDF.
- **Degradación de FA** (debilidad científica central): FA-MAE 0.2575 (DRCNet) vs 0.0898 de MP-PCA en `tab:main_comparison`. Las ganancias en PSNR no se traducen al dominio tensorial, que es el valor clínico del denoising de DWI.
- **Baseline MD-S2S sospechosamente débil**: 15.28 dB PSNR-ROI, por debajo del ruido; un revisor sospechará mala configuración.
- **MP-PCA por verificar**: el checklist (§1.2) marca `mppca_dbrain_final` como "re-run required after DTI de-normalization fix"; su MD-MAE (4650) es anómalo vs ~3440 del resto.
- **n=1 / una semilla**: un phantom D-Brain + un sujeto Stanford, sin barras de error ni estadística.
- **Ablaciones planeadas no reportadas**: `mask_p`, `n_context`, `n_preds` (checklist §2.5–2.7); hoy `p=0.3`, `N_c=16`, `N_p=12` se afirman sin justificación.
- **"Cota superior supervisada" queda por debajo del self-supervised** (`tab:main_comparison`); explicado, pero cuestionable.
- Revisión [`review-2026-07-08-014147.tex`](../paper/review-2026-07-08-014147.tex): casi todo atendido (unidades a.u., b-value, tabla de notación, "scheduler"), pero **falta el pseudocódigo** de los modos RGS/secuencial.

**Respuestas a las preguntas del usuario:**
- *¿Falta algún experimento?* Sí: sensibilidad a `mask_p` / `n_context` / `n_preds` (planeados, no reportados) y, para journal, multi-sujeto + variabilidad por semilla.
- *¿Falta corregir algún experimento?* Sí: verificar MP-PCA (de-normalización), auditar MD-S2S, y reconsiderar la "cota superior supervisada".
- *¿Hay que comparar algo más?* Para journal fuerte: al menos un baseline neuronal reciente y evaluación real cuantitativa (test-retest).
- *¿Tenemos algo publicable?* Como **tesis**: sí, ya (con limpieza). Como paper en **MedIA**: todavía no (n=1, FA, MD-S2S, falta SOTA neuronal, falta estadística). Publicable con ajustes en venue más aplicado (ISBI, SPIE Medical Imaging, workshop MICCAI, MRM/Frontiers).

**Artefactos revisados:** manuscrito completo (840 líneas), `review-2026-07-08-014147.tex`, `checklist_pruebas_paper.md`, `pruebas_faltantes_todos_20260701.md`, `resultados_parciales_paper.md`, `tmp/paper_final_k16_out/writing/020_k16_rerun_results_update.md`, `cursor_architecture_figures_review.md`, directorio `paper/figures/`, historial git.

## Registro de planes

| Fecha | Plan | Enfoque | Estado |
| --- | --- | --- | --- |
| 2026-11-26 | `tesis_dwmri_evaluacion` (`.cursor/plans/tesis_dwmri_evaluacion_92bdfcbd.plan.md`) | Evaluación inicial + hoja de ruta por tiers | Evaluación entregada; Tier 0 ejecutado (MP-PCA reabierto en Evaluación 2) |
| 2026-11-29 | `revision_paralela_y_propuesta` (`.cursor/plans/revision_paralela_y_propuesta_80cbd4ea.plan.md`) | 7 subagentes: tesis, código por modelo, propuesta geométrica | Completado; generó Tier 0b |
| 2026-11-29 | `tier0b_recalculo_dti_filas` (`.cursor/plans/tier0b_recalculo_dti_filas_a7c41e2b.plan.md`) | Inventario de filas DTI, herramienta de recálculo, guardas, re-runs CPU de MP-PCA/P2S | Parte local completada; 29 filas esperan GPU |
| 2026-11-29 | `tier0b_noisy_row_clip` | Fila *noisy input* (4 σ) y protocolo de imagen v2 (clip principal, rescale en el apéndice) | Completado en CPU; el `.tex` espera el resto de filas v2 |
| 2026-11-30 | `tier0b_mds2s_layout` | Layout de evaluación de MD-S2S, export nativo/físico, `--checkpoint` y `--mc-dropout` | Parte A en CPU; la re-inferencia queda en Lightning |
| 2026-12-01 | `tier0b_sequential_eval` | Evaluación secuencial con ventana clamped, arreglo 1/Z en 2D y pases redundantes de Restormer, guarda de filas viejas | Parte A en CPU. En Lightning: re-inferir tras la semilla, igualar `N_p=192`, y re-entrenar el borde solo si el PSNR por subconjunto lo pide |
| 2026-12-01 | `tier0b_checkpoints_seeds_paths` | Carga estricta, inferencia sembrada, `noise_seed`, rutas con guarda y Plain-CNN-2D | Parte A en CPU (251 passed, 6 omitidos; el ruido real es idéntico bit a bit). La tanda GPU es el paso siguiente |
| 2026-12-06 | `tier_0b_lightning_readiness` | Target limpio, 192 pases, export de Plain-CNN-2D y generador de la tanda | Código y tests en local. La ejecución queda en Lightning |
| 2026-12-07 | `tier_0b_run_cuidadoso` (`.cursor/plans/tier_0b_run_cuidadoso_c6eb0642.plan.md`) | Compuertas `paper_eval.tier0b_gates` y arranque de la tanda en este studio | Sesión CPU hecha (pytest 342, dry-run 29+4). Bloqueado el NIfTI b2500 (errno 5) y el push (GitHub no conectado). GPU sin encender |
| 2026-12-23 | `tier_0b_cierre_local` (`.cursor/plans/tier_0b_cierre_local_447b3e19.plan.md`) | Cerrar Tier 0b en la laptop: tabla v2, Patch2Self 4 σ, borde secuencial, lista de claims | Completado. Sin jobs nuevos en Lightning |
| 2026-12-28 | `tier_0c_entregable_tesis` ([`.cursor/plans/tier_0c_entregable_tesis_e9349e0c.plan.md`](../.cursor/plans/tier_0c_entregable_tesis_e9349e0c.plan.md)) | Entregable sin nada incorrecto: Patch2Self exacto, revisión por dirección, figuras, texto, citas y réplicas de semilla | Completado |
| 2026-12-30 | `tier_1_en_batches` | Partir Tier 1 en los batches 1a a 1o y registrar que las semillas contradicen otras frases del PDF | Bitácora actualizada; cada batch tendrá su propio plan |
| 2026-12-30 | `tier_1a_frases_semillas` ([`.cursor/plans/tier_1a_frases_semillas_1aa0210c.plan.md`](../.cursor/plans/tier_1a_frases_semillas_1aa0210c.plan.md)) | Corregir las frases que las tres semillas no sostienen y regenerar el PDF | Completado |
| 2026-12-31 | `tier_1b_sesgo_intensidad` ([`.cursor/plans/tier_1b_sesgo_intensidad_92d331a2.plan.md`](../.cursor/plans/tier_1b_sesgo_intensidad_92d331a2.plan.md)) | Medir y versionar el sesgo de intensidad de las 12 corridas con semilla, separando el piso Rician del exceso de cada modelo | Completado |
| 2026-12-31 | `tier_1c_sesgo_al_paper` ([`.cursor/plans/tier_1c_sesgo_al_paper_3fb41582.plan.md`](../.cursor/plans/tier_1c_sesgo_al_paper_3fb41582.plan.md)) | Llevar el sesgo de intensidad al manuscrito y reportar SSIM-ROI en el recorte y dentro de la máscara | Completado |
| 2026-12-31 | `tier_1p_ssim_2d_3d` ([`.cursor/plans/tier_1p_ssim_2d_3d_10b5f79d.plan.md`](../.cursor/plans/tier_1p_ssim_2d_3d_10b5f79d.plan.md)) | SSIM dentro de la máscara en las 6 filas de `tab:3d_vs_2d` y ajuste de las frases de Restormer-2D y Restormer-large | Completado |
| 2027-01-01 | `tier_1d_manifest_seguro` ([`.cursor/plans/tier_1d_manifest_seguro_767c9720.plan.md`](../.cursor/plans/tier_1d_manifest_seguro_767c9720.plan.md)) | Retirar del manifest los jobs que solo varían la inferencia y añadir la regla que impide que vuelvan | Completado |

## Changelog

| Fecha | Cambio |
| --- | --- |
| 2026-11-26 | Creación de la bitácora central. Sembrada con Evaluación 1 (revisión integral del manuscrito) y la hoja de ruta por tiers. |
| 2026-11-26 | Enfoque fijado en **cerrar el paper publicable**. Añadidos flujo de GPU (Lightning AI) y mecanismos de continuidad: skill `dwmri-tesis-progreso` y regla always-applied `tesis-cierre-continuity.mdc`, ambos creados. |
| 2026-11-26 | **Tier 0 ejecutado (local, sin GPU):** 15 `\todo` resueltos + `todonotes` quitado (3 convertidos a prosa; 2 figuras Stanford ahora citadas); pseudocódigo RGS/secuencial (`alg:sampling`); consistencia numérica K16 confirmada; MP-PCA verificado (sin re-run). PDF recompila limpio (52 págs). **Pendiente:** re-run/re-eval de MD-S2S en Lightning AI. |
| 2026-11-27 | Cierre de sesión: añadido bloque "Para retomar mañana" y estado de git (cambios Tier 0 sin commitear en `main`). Próximo paso: commit+push → re-run MD-S2S en Lightning. |
| 2026-11-29 | Commit+push de Tier 0 a `main` (manuscrito limpio, bitácora, regla de continuidad, skill). Siguiente: re-run MD-S2S en Lightning AI. |
| 2026-11-29 | **Evaluación 2** (7 subagentes en paralelo; 7 reportes en `src/discussion/threads/2026-11-29_*`). Bugs críticos de medición: gtab de D-Brain corrupta (FA/MD inválidos en todo el paper), ROI DTI incorrecto, layout de MD-S2S, ruta DTI de MP-PCA, "supervised" con target ruidoso, evaluación secuencial contaminada, rescale no declarado, 2D con `N_p=5`. Reabierto MP-PCA; corregido el diagnóstico de MD-S2S; nuevo **Tier 0b** (bloqueante). Propuesta S²-Hybrid registrada en Tier 2. |
| 2026-11-29 | **gtab D-Brain corregida.** Decodificador ExploreDTI + tests + compuerta de MD físico. GT real: cond 1.58, FA mediana 0.368, MD mediana 6.68e-4 mm²/s. Métricas DTI ya publicadas siguen inválidas hasta el recálculo; FiLM de D-Brain hay que re-entrenarlo. |
| 2026-11-29 | **Stack DTI único y ROI = Ω_ROI^eval.** `evaluate_dti_canonical` en los 7 brazos (b0 GT limpios, DWI nativos, gtab completa). Input ruidoso real: ROI 506452, FA-MAE 0.0464, MD-MAE 5.94e-5 mm²/s. Las métricas ya guardadas siguen inválidas hasta el recálculo. MP-PCA hay que re-correrlo en CPU: el `denoised.npy` viejo es post-protocolo; ahora también se guarda `denoised_native.npy` y el manifest pasa `--gt-full`. Skill `dwmri-plan-con-tests` + regla `planes-con-tests.mdc`. |
| 2026-11-29 | **Recálculo DTI por fila (parte local).** Inventario `experiments/dbrain_dti_rows.yaml` (35 filas) + `paper_eval/dbrain_dti_rows.py` + chequeo empírico de realización de ruido. Colectores descartan DTI sin protocolo v2. Export de pares con `--seed 91021` explícito; el script de export cualitativo usaba 91022 (corregido a 91021), así que los exports híbridos locales no sirven para las tablas. MP-PCA (4 σ) y P2S re-corridos en CPU: 6 filas listas en `tmp/dti_v2/`. 29 filas neuronales esperan re-inferencia en Lightning. Tests: `test_dbrain_dti_rows.py`, `test_noise_provenance.py` (112 passed + 2 opt-in reales). |
| 2026-11-29 | **Protocolo de imagen v2 y fila noisy.** Clip es el número principal; el rescale por volumen queda en el apéndice (`evaluate_image_canonical` en los 6 productores D-Brain). Noisy σ=0.10: PSNR 17.83, PSNR-ROI 20.01, FA 0.0464, MD 5.95e-5 (las 4 σ en `tmp/image_v2/`). Con clip, el PSNR-ROI de MP-PCA a σ=0.10 baja de 28.44 a 27.27 y P2S pasa de estar por debajo del input (17.66) a superarlo (19.36). El `.tex` no se tocó. Stanford y los flags inertes del manifest quedan diferidos. Tests: `test_image_protocol.py`, `test_dbrain_image_rows.py` (139 passed, 3 opt-in omitidos; el de la fila noisy real pasó). |
| 2026-11-30 | **Layout de MD-S2S.** La evaluación y el DTI usan `(X,Y,Z,V)` en el crop 96; el export guarda el nativo y el brazo físico, y ya no el `_raw` reescalado por plano Y. `--checkpoint` no evalúa una red aleatoria; `--mc-dropout` queda opt-in. Test real de la ruta con el ruidoso σ=0.10: ROI 506452, clip PSNR 17.829, PSNR-ROI 20.006. Tests: `test_mds2s_eval_layout.py` (155 passed, 4 opt-in omitidos; el real pasó). La re-inferencia sigue en Lightning. |
| 2026-12-01 | **Evaluación secuencial.** Ventana clamped compartida (`utils/sequential_windows.py`): los G volúmenes se reconstruyen y el target sigue en el canal K-1. El 2D ya no divide por Z; Restormer ya no evalúa los K canales de la ventana. Colectores en blanco / `run_metrics_stale_sequential` si falta `window_policy=sliding_target_clamped_edges`. `consolidate_results.py` no alimenta las tablas. Tests: `test_sequential_reconstruction.py` (183 passed, 4 opt-in omitidos; las 3 regresiones fallan en el código anterior). El `.tex` espera Lightning. |
| 2026-12-01 | **Re-runs secuenciales.** Si un job en GPU deja el número más exacto, se corre: re-inferir ambas filas secuenciales solo después de sembrar las máscaras de Restormer; igualar la comparación con `N_p=192` sobre el mismo checkpoint; re-entrenar el borde 0..K-2 con la ventana clamped únicamente si su PSNR-ROI mueve la conclusión. |
| 2026-12-01 | **Checkpoints, semilla y rutas.** La reconstrucción ya no sigue con pesos aleatorios si falta el checkpoint o no coincide. La inferencia usa `reconstruct.seed` (default `train.seed`) y el ruido de D-Brain puede fijarse con `data.noise_seed`. Los ajustes del paper conservan su ruta; el resto gana un segmento `_var_`, y entrenar sobre pesos ajenos falla salvo `--resume`. Plain-CNN-2D entrena otra vez. Inventario con `output_root` por fila. 251 passed, 6 omitidos; el ruido real con `noise_seed=91021` es idéntico al flujo global. |
| 2026-12-06 | **Tanda de Lightning lista, sin correr.** Supervised usa el target limpio y deja el canal visible (`mask_p=0`, 192×1). Plain-CNN-2D exporta su array. El manifest iguala 192 pases (`pred_chunk_size=12` si `n_preds` pasa de 12) e incluye Restormer-large. `paper_eval.tier0b_batch` emite las olas; `experiments/tier0b_lightning.sh` las corre. Dry-run local: 24 filas híbridas. 326 passed, 7 skipped. Los números v2 siguen pendientes del studio. |
| 2026-12-07 | **Compuertas de la tanda, sesión CPU.** `paper_eval.tier0b_gates` revisa protocolo v2, ROI 506452, 192 pases, semilla 91021, checkpoint del inventario, ventana secuencial, arrays de MD-S2S y el tgz. 342 passed, 9 skipped. Dry-run en el studio: infer 29, retrain 4; los checkpoints MD-S2S σ=0.15 y 0.20 sí están. El NIfTI b2500 no se puede abrir (errno 5), así que no hay `dbrain` ni L4. El push falla porque GitHub no está conectado en el studio. |
| 2026-12-07 | **Probe desde la laptop, pausado.** `lightning-sdk` quedó en el extra `lightning`. Tres jobs CPU en `scratch-studio` (`tier0b-probe-cpu`, `-retry`, `-remount`) abrieron el NIfTI b2500 y fallaron con errno 5; la L4 no se envió. Plataforma en mantenimiento. `scratch-studio` quedó Stopped y esos jobs en Failed. |
| 2026-12-13 | **Probe d13 y smoke en L4.** El NIfTI b2500 abrió con forma `(128, 128, 97, 66)`. Smoke del job `tier0b-l4-d13d`: PASS=8 WARN=1 FAIL=0 (WARN `plain_cnn_2d_k16__smoke`, 0.20 h). Infer sigue en esa L4. La compuerta ya no exige `objective_mode` cuando el registry no lo trae (Restormer y 2D). |
| 2026-12-20 | **Infer y retrain cerrados; post detenido.** Infer 29/29, 24.38 h, 0 FAIL. Retrain 4/4, 11.71 h; la compuerta supervised ahora mira `regime` y `reconstruct.mask_p`, no `train.mask_p`. Post falló en `drcnet_angular_only_k16`: la correlación del residuo no distingue la semilla 91021 (0.0902) de 91022 (0.0897), y el PSNR-ROI 18.26 queda bajo el ruidoso 20.01. Los artefactos están en los jobs, no en el disco del studio. Nada quedó encendido. |
| 2026-12-23 | **Tier 0b cerrado en local.** Registries y JSON de MD-S2S versionados en `experiments/tier0b_results/`. `paper_eval.tier0b_table` escribe `dbrain_v2_table.csv` (45 filas). Patch2Self σ=0.10 reprodujo 25.05 dB; σ=0.05/0.15/0.20 corridos en CPU. `edge_report.json`: 2 pares, `retrain_edge=false`. Lista de claims del `.tex` añadida. El manuscrito no se reescribió. |
| 2026-12-28 | **Manuscrito D-Brain v2.** Seis tablas generadas y seis figuras regeneradas; protocolo, resultados y narrativa corregidos. Ver [cierre del manuscrito v2](#cierre-del-manuscrito-v2) para fuentes y pendientes. |
| 2026-12-28 | **Tier 0c iniciado.** Evaluación 3: DIPY Patch2Self copia un volumen y dos versiones fallan en este entorno; figuras con contenido incorrecto o ilegibles. Plan copiado a [`.cursor/plans/tier_0c_entregable_tesis_e9349e0c.plan.md`](../.cursor/plans/tier_0c_entregable_tesis_e9349e0c.plan.md). Cerrados los pendientes obsoletos de MP-PCA y de las notas "el `.tex` todavía...". |
| 2026-12-28 | **Tier 0c, parte local.** Patch2Self exacto en 4 σ y Stanford; tablas y frases actualizadas; diagramas regenerados; FA/MD y Pareto corregidos; texto y citas nuevas. Lightning no autentica (`whoami` 403), así que faltan 28 arrays, Restormer supervised, Stanford 2D/large y las 8 réplicas. |
| 2026-12-28 | **Tier 0c, pasos 3, 4 y 7.** Auditoría por dirección: 45 filas, 0 FAIL. MD de Restormer supervised explicado con 28,250 vóxeles y 83.7 % del error. Figuras de resultados y Stanford consolidadas; PDF de 50 páginas revisado. Faltan las 8 réplicas de semilla en Lightning. |
| 2026-12-28 | **Tier 0c, paso 10 lanzado.** Job L4 `tier0c-seeds-l4` en marcha: 8 réplicas, primera `drcnet_seq_k16_seed91031` entrenando. El código de la ola se copió al disco del studio porque `main` local aún no está en el remoto. |
| 2026-12-29 | **Tier 0c, paso 10 cerrado.** Las 8 réplicas terminaron. Compuerta `seeds`: PASS=22, WARN=2 (banda legacy de Restormer secuencial), FAIL=0. Ganancias RGS−secuencial: DRCNet 0.43 / 0.51 / −0.12 dB; Restormer 0.49 / −0.12 / −2.82 dB. Restormer RGS semilla 91041 quedó en 22.05 dB tras completar el protocolo y la auditoría por dirección. El texto dice que la ventaja de RGS no es consistente entre semillas. Tabla: [`tier0b_results/seed_replicates.csv`](tier0b_results/seed_replicates.csv). |
| 2026-12-29 | **Tier 0c, paso 11 local.** Ruff limpio, pytest completo y PDF de 51 páginas revisado. El commit y el push esperan aprobación. |
| 2026-12-29 | **Tier 0c en `main`.** Commit y push del entregable: Patch2Self exacto, auditoría por dirección, figuras y texto corregidos, y réplicas de semilla. |
| 2026-12-30 | **Tier 1 en batches.** Tier 1 queda en 1a a 1o. Evaluación 4: las semillas contradicen la ventaja sobre Patch2Self y las comparaciones de una semilla. El PDF no se envía hasta cerrar Tier 1a. |
| 2026-12-30 | **Tier 1a cerrado.** Abstract, `K`, comparación principal, discusión y conclusión ya no generalizan la ventaja sobre Patch2Self. `K=16` queda como punto de operación común. Las comparaciones de una semilla lo declaran. El PDF versionado estaba atrasado (28 de diciembre, 46 páginas); el recompilado tiene 52 páginas, sin referencias indefinidas. pytest: 473 passed, 9 skipped. Siguiente: enviar el PDF al asesor y Tier 1b. |
| 2026-12-31 | **Tier 1b cerrado.** Sesgo de intensidad versionado en [`tier0b_results/intensity_bias.json`](tier0b_results/intensity_bias.json): 12 corridas y 5 referencias, compuerta `bias` PASS=17 FAIL=0. El piso Rician de la entrada ruidosa es +0.0233. DRCNet en 91021 coincide con ese piso; las réplicas y Restormer añaden exceso. pytest: 482 passed, 10 skipped. Siguiente: enviar el PDF al asesor y Tier 1c. |
| 2026-12-31 | **Tier 1c cerrado.** El manuscrito separa el piso Rician (+0.0233) del exceso de cada modelo y reporta, como exploratorio, SSIM-ROI de RGS en 6 de 6 pares del recorte y 5 de 6 dentro de la máscara. Medición: [`tier0b_results/ssim_mask_split.json`](tier0b_results/ssim_mask_split.json), compuerta `ssimsplit` PASS=12 FAIL=0. PDF de 52 páginas, sin referencias indefinidas. pytest: 500 passed, 10 skipped. Siguiente: enviar el PDF al asesor y Tier 1d. |
| 2026-12-31 | **Tier 1p añadido.** El SSIM dentro de la máscara de los modelos 2D y Restormer-large pasa de pendiente de 1c a batch propio: el abstract afirma una ventaja de Restormer-2D en SSIM-ROI con un margen de 0.0010. Solo CPU. No cambia el orden de los demás. |
| 2026-12-31 | **Tier 1p cerrado.** SSIM dentro de la máscara versionado para las 6 filas de `tab:3d_vs_2d` en [`tier0b_results/ssim_mask_split.json`](tier0b_results/ssim_mask_split.json), compuerta `ssimsplit` PASS=16 FAIL=0. Restormer-2D no gana dentro de la máscara (0.9237 contra 0.9239); su ventaja de SSIM-ROI salió del abstract y de la Discusión. El modelo grande lidera dentro de la máscara (0.9287). PDF de 53 páginas, sin referencias indefinidas. pytest: 512 passed, 10 skipped. Siguiente: enviar el PDF al asesor y Tier 1d. |
| 2027-01-01 | **Tier 1d cerrado.** Retirados 54 jobs de 6 recetas del manifest (quedan 94). La regla `inference_variants` y el validador rechazan un barrido de inferencia que entrene o pise las métricas de otra fila. `benchmark_inference_grid.py` aplica el prefijo del dataset y da a cada punto su propia carpeta. pytest: 524 passed, 10 skipped. Siguiente: enviar el PDF al asesor y Tier 1e. |
