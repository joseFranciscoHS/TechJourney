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
| Última actualización | 2026-11-29 (commit+push Tier 0 → main) |
| Modalidad | Tesis por artículo (el paper es la tesis) |
| Meta inmediata | **Cerrar el paper publicable** (destino Tier 2; Tier 0/1 son prerrequisitos) |
| Manuscrito | `paper/Sepulveda_dwmri_restormer.tex` (elsarticle, target `Medical Image Analysis`) |
| Autores | Francisco Hernandez-Sepulveda, Mariano Rivera (asesor) |
| Figuras | Generadas (arquitecturas Paper Banana, paneles cualitativos D-Brain, fixels Stanford) |
| Veredicto global | **Suficiente para graduarse**; falta limpieza + verificación. No listo aún para journal fuerte. |

## Próximo paso

Al iniciar, invoca el skill `dwmri-tesis-progreso` (modo `resume`) o lee este documento completo.

- **Tier 0 cerrado en local** salvo MD-S2S (ver "Hallazgos de verificación Tier 0"). El PDF recompila limpio (52 págs, sin `\todo`, sin refs indefinidas).
- **Cambios Tier 0 en `main`** (commit+push 2026-11-29): manuscrito + PDF, regla `tesis-cierre-continuity`, skill `dwmri-tesis-progreso`, esta bitácora.
- **Próxima acción sugerida:**
  1. En Lightning AI: `pull` de `main` y re-evaluar/re-entrenar **MD-S2S** (diff de la normalización de métricas de imagen vs pipeline híbrido); actualizar la fila del paper solo si cambia.
  2. Tier 1 (`mask_p`, variabilidad por semilla) también requiere GPU → Lightning.
  3. En local sin GPU: redacción/figuras/consistencia del `.tex`.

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

## Hoja de ruta (estado)

Referencia detallada: plan `tesis_dwmri_evaluacion` (ver "Registro de planes").

### Tier 0 — Mínimo para defender (barato, sin GPU pesada)
- [x] 15 `\todo` eliminados/resueltos y `todonotes` quitado; PDF recompila limpio (52 págs, sin refs indefinidas). Los 3 `\todo` de figuras Stanford se convirtieron en prosa; se añadieron referencias en el cuerpo a `fig:stanford_2d3d` y `fig:stanford_fixels` (antes colgaban sin citar).
- [x] MP-PCA verificado: la fila de `tab:main_comparison` coincide con `baselines/mppca/dbrain/metrics.json` (PSNR-ROI 28.44, FA-MAE 0.0898, MD-MAE 4650). El MD-MAE alto es coherente (preserva FA, sesga la magnitud de difusividad), estable en el barrido σ (4443–4666) y del mismo orden que el resto; no es artefacto de de-normalización. **No requiere re-correr.**
- [~] MD-S2S auditado (ver "Hallazgos de verificación Tier 0"): la referencia y el layout del código son correctos, pero el PSNR-ROI (15.28 dB) está disociado de sus métricas tensoriales competitivas. **Requiere re-evaluación / re-run (GPU → Lightning AI); no se cierra con edición local.**
- [x] Consistencia numérica confirmada: sin valores viejos (23.82/26.90/23.39/0.2499/0.2577/26.88/23.22); canónicos K16 (26.93/23.43/0.2238/0.2575) uniformes en tablas y narrativa; seeds 91021/91022, sin "seed 42".
- [x] Pseudocódigo (`Algorithm~\ref{alg:sampling}`) de los modos RGS y secuencial añadido en Sampling Strategy Ablations.

### Hallazgos de verificación Tier 0

- **MD-S2S (pendiente de re-run).** En `paper_metrics_summary.csv`, MD-S2S D-Brain (`num_volumes_60`, σ=0.1) tiene FA-MAE 0.2298 y MD-MAE 3449 (a la par de las redes y mejor FA que Patch2Self), pero PSNR 15.14 / PSNR-ROI 15.28 dB (probablemente por debajo del input ruidoso). El código (`src/mds2s/run.py`) usa como referencia la GT limpia normalizada en layout DWI-only alineado, así que **no es un desajuste de referencia/layout**. Causa probable: (a) subentrenamiento/tuning de MD-S2S (lr 1e-4) o (b) interacción de la métrica de imagen con `rescale_mode=per_volume` sobre la salida. Señal extra: con `num_volumes_24` las métricas tensoriales cambian de escala drásticamente (FA 0.0627, MD 811), lo que sugiere sensibilidad de escala en el pipeline de MD-S2S. Acción: (1) diff de la normalización de métricas de imagen MD-S2S vs pipeline híbrido; (2) re-evaluar (y si hace falta re-entrenar) MD-S2S en Lightning AI. Hasta entonces, el manuscrito ya cubre el riesgo con un hedge ("cannot be attributed to slice-wise processing alone"); evaluar si se refuerza tras el re-run.

### Tier 1 — Recomendado antes de defender (costo medio)
- [ ] Sensibilidad a `mask_p` (justificar `p=0.3`) — checklist §2.5.
- [ ] Variabilidad por semilla de los números principales — jobs `*_ncontext24_seed_91031/91041_infer` (§2.8).
- [ ] (Opcional) Sensibilidad a `n_context` / `n_preds` — §2.6–2.7.

### Tier 2 — Para publicar en journal fuerte (costo alto, GPU)
- [ ] Evaluación multi-sujeto (bloqueador #1 para MedIA).
- [ ] Baseline neuronal reciente (Patch2Self2 / denoiser por difusión / supervisado DnCNN).
- [ ] Atacar la degradación de FA (pérdida tensor-aware o estimador estricto `eq:strict-masked-inference`).
- [ ] Evaluación real cuantitativa (test-retest / adquisiciones repetidas).
- [ ] Estadística formal (tests, intervalos de confianza).

## Registro de evaluaciones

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
| 2026-11-26 | `tesis_dwmri_evaluacion` (`.cursor/plans/tesis_dwmri_evaluacion_92bdfcbd.plan.md`) | Evaluación inicial + hoja de ruta por tiers | Evaluación entregada; Tier 0 ejecutado (salvo MD-S2S) |

## Changelog

| Fecha | Cambio |
| --- | --- |
| 2026-11-26 | Creación de la bitácora central. Sembrada con Evaluación 1 (revisión integral del manuscrito) y la hoja de ruta por tiers. |
| 2026-11-26 | Enfoque fijado en **cerrar el paper publicable**. Añadidos flujo de GPU (Lightning AI) y mecanismos de continuidad: skill `dwmri-tesis-progreso` y regla always-applied `tesis-cierre-continuity.mdc`, ambos creados. |
| 2026-11-26 | **Tier 0 ejecutado (local, sin GPU):** 15 `\todo` resueltos + `todonotes` quitado (3 convertidos a prosa; 2 figuras Stanford ahora citadas); pseudocódigo RGS/secuencial (`alg:sampling`); consistencia numérica K16 confirmada; MP-PCA verificado (sin re-run). PDF recompila limpio (52 págs). **Pendiente:** re-run/re-eval de MD-S2S en Lightning AI. |
| 2026-11-27 | Cierre de sesión: añadido bloque "Para retomar mañana" y estado de git (cambios Tier 0 sin commitear en `main`). Próximo paso: commit+push → re-run MD-S2S en Lightning. |
| 2026-11-29 | Commit+push de Tier 0 a `main` (manuscrito limpio, bitácora, regla de continuidad, skill). Siguiente: re-run MD-S2S en Lightning AI. |
