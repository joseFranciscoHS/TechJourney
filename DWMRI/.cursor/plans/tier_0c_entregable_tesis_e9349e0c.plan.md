---
name: Tier 0c entregable tesis
overview: "Dejar un PDF de tesis entregable sin nada incorrecto: Patch2Self con implementación propia y exacta, todas las filas revisadas por dirección, figuras corregidas o eliminadas, texto y trabajo previo al día, y tres semillas para la afirmación central. Lo que necesite Lightning, se corre."
todos:
  - id: t0c-ledger
    content: "Paso 1: copiar el plan al repo, escribir Tier 0c, la regla de calidad y la Evaluación 3 en la bitácora, y cerrar los pendientes obsoletos. Test: test_ledger_tracks_t0c."
    status: in_progress
  - id: t0c-p2s-exact
    content: "Paso 2: Patch2Self propio (OLS exacto) en D-Brain (4 sigmas) y Stanford. Tests: test_exact_matches_sklearn, test_own_volume_is_never_used, test_mean_is_preserved, test_last_direction_is_not_a_copy, test_ill_conditioned_raises, test_no_dipy_patch2self, test_real_sigma_010."
    status: pending
  - id: t0c-direction-audit
    content: "Paso 3: revisar por dirección las 45 filas (las que no están en local, en Lightning CPU) y corregir o re-correr lo que falle. Tests: test_good_arm_passes, test_copied_direction_fails, test_audit_report_covers_every_row."
    status: pending
  - id: t0c-supervised-md
    content: "Paso 4: explicar el MD de Restormer supervised; si es falla del entrenamiento, re-entrenar en Lightning o quitar la fila. Test: test_nonpositive_share."
    status: pending
  - id: t0c-p2s-paper
    content: "Paso 5: regenerar CSV y tablas con Patch2Self propio y actualizar las frases. Tests: test_only_expected_rows_change, test_every_claim_is_in_tex, test_tex_tables_match_sources, test_rankings_against_patch2self, test_md_scale_and_tie."
    status: pending
  - id: t0c-diagrams
    content: "Paso 6: rehacer desde código los diagramas incorrectos y verificar los demás contra los modelos. Tests: test_pipeline_labels_match_method, test_sequential_marks_match_sampler, test_diagrams_match_models."
    status: pending
  - id: t0c-result-figures
    content: "Paso 7: corregir FA/MD, cualitativa, Pareto y Stanford; consolidar 7 figuras de Stanford en 2. Tests: test_maps_ignore_background, test_fonts_are_readable, test_every_float_is_referenced."
    status: pending
  - id: t0c-text
    content: "Paso 8: corregir recorte del ruido, Angular-Only, medidas de Stanford, memoria y mancha de MD-S2S. Tests: test_noise_clipping_is_stated, test_unsupported_statements_are_gone."
    status: pending
  - id: t0c-related-work
    content: "Paso 9: verificar y citar DDM2, Patch2Self2, SSDLFT y el sesgo Rician; precisar la novedad. Test: test_required_citations."
    status: pending
  - id: t0c-seeds
    content: "Paso 10: dos semillas más de RGS y secuencial en Lightning (8 corridas; se lanzan tras el paso 1 y corren en paralelo) y tabla de réplicas. Tests: test_seed_jobs_change_only_training_seed, test_replicates_match_registry, test_sampling_claim_follows_rule."
    status: pending
  - id: t0c-close
    content: "Paso 11: ruff, pytest completo, compilar, revisar el PDF página por página, checkpoint de la bitácora, commit y push con aprobación, y mensaje para el asesor. Test: test_t0c_is_closed."
    status: pending
isProject: false
---

# Tier 0c: un entregable sin nada incorrecto

## 1. Objetivo y alcance

Hoja de ruta: sigue a Tier 0b en [experiments/tesis_cierre_progreso.md](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/experiments/tesis_cierre_progreso.md). T0-A y T0-B corrigieron el documento y la medición. T0-C deja un PDF que se pueda entregar al asesor.

**Regla de calidad:** nada incorrecto ni ilegible entra al documento. Se corrige, aunque haya que correr en Lightning (CPU o GPU). Si no se puede corregir, se elimina. "No hay GPU en local" no es motivo para dejarlo.

**Entra:**

- Patch2Self con implementación propia, en D-Brain y Stanford.
- Revisión por dirección de las 45 filas de D-Brain.
- Explicación o corrección de Restormer supervised.
- Las 22 figuras: cada una correcta y legible, o fuera.
- Texto, citas y revisión visual del PDF completo.
- Dos semillas más para RGS contra secuencial, la afirmación central del método.

**Queda fuera, con razón:**

- `mask_p`, inferencia estricta y Pareto de `N_c`/`N_p` (Tier 1): son evidencia adicional, no errores. Los barridos guardados de `N_c`/`N_p` usan el protocolo viejo y habría que volver a inferir.
- Multi-sujeto, baseline neuronal y estadística formal (Tier 2): hacen falta para revista, no para el entregable.

**Depende de ti:** el formato oficial del CIMAT (portada, resumen en español, trámites). No hay plantilla ni requisitos en el repo.

## 2. Diagnóstico

### Patch2Self

- **DIPY `version=3` (la que usamos) repite un volumen.** `dipy/denoise/patch2self.py:272-274` lee mal los últimos `V % 5` volúmenes. Con `V = 66`, el volumen 65 es idéntico al 64 en las 4 σ, y esa dirección queda en unos 16.5 dB. Stanford tiene 160 volúmenes y no se afecta.
- **DIPY `version=1` tampoco sirve** con scikit-learn 1.8. Usa `Ridge(copy_X=False)`, que centra los datos en su lugar, y luego predice sobre los datos ya centrados. Pierde la media de cada volumen: 0.002 en vez de 0.622 en la prueba sintética.
- **La regresión exacta propia** coincide con `LinearRegression` a 1e-14 y tarda alrededor de un minuto por σ en la laptop. Medido en los datos reales:
  - σ=0.05: PSNR-ROI 31.110 (paper 29.42), FA 0.0309, MD 3.97.
  - σ=0.10: PSNR-ROI 25.511 (paper 25.05), FA 0.0602, MD 7.60.
  - σ=0.15: PSNR-ROI 21.609 (paper 21.43), FA 0.0897, MD 11.23.
  - σ=0.20: PSNR-ROI 18.567 (paper 18.44), FA 0.1183, MD 14.96.
- **Frases que cambian.** DRCNet queda debajo de Patch2Self en σ=0.05 y 0.15, arriba en 0.10 por 0.65 dB (no 1.11), y prácticamente empatado en 0.20 (0.02 dB). Restormer queda arriba en las 4, por 0.23, 0.16, 0.59 y 0.87 dB. Patch2Self pierde la negrita de MD.

### Figuras con contenido incorrecto

- **`hybrid_rgs_description.png`** (`.tex:154`): define la pérdida en `m_i = 0` ("observed pixels"), pero la pérdida va en los vóxeles enmascarados, `m_i = 1` según `.tex:138`. Llama "Ground Truth" al target ruidoso. En inferencia dibuja un target distinto por muestra, y es fijo.
- **`paperbanana-rgs_vs_sequential_schematic.png`** (`.tex:452`): marca `G-1` como "nunca target", y sí lo es. Los que nunca lo son van de 0 a `K-2`. Además `K` cambia entre renglones y hay erratas ("precerding").
- **`paperbanana-arch_restormer2d.png`** (`.tex:304`): dibuja tres bloques FiLM que `restormer_arch_2d.py` no tiene. El generador `render_arch_figures.py:208-215` repite el error, porque los dibuja también cuando `is_3d=False`.

### Figuras ilegibles o con mala escala

- **`plot_dbrain_qualitative.py:174` y `:194`, `plot_stanford_stage1.py:86-90`:** la escala se calcula con el fondo incluido.
- **`stanford_fixel_glyphs.png`** (`.tex:788`): no se lee a ancho de página, y `.tex:784` dice "whole-slice" cuando son recortes.
- **Fixels (3, `.tex:795-809`) y DWI por ROI (3, `.tex:818-832`):** repiten el mismo mensaje. Usan nombres internos (`mppca`, `restormer3d_large`), no explican los colores, y los recortes de 10 por 10 vóxeles casi no muestran nada.
- **`accuracy_cost_pareto.png`** (`.tex:523`): la leyenda tapa la línea de Patch2Self.

### Resto

- **Revisión incompleta:** solo se miró el PSNR por dirección en 6 de las 45 filas. `check_array` (`tier0b_gates.py:306`) revisa forma, valores finitos y b0, pero no compara direcciones entre sí.
- **MD-S2S:** la mancha de MD es salida real del modelo. Son 628 vóxeles (0.12 % de la ROI) con alguna DWI menor o igual a 0, y suman 3.6 % de su error de MD.
- **Restormer supervised:** MD-MAE de 26.26 sin explicar.
- **Errores de la actualización v2:** `.tex:334` ya no dice que el ruido se recorta a [0,1], y `noise.py:72` sí lo recorta. Quedaron sin citar `tab:objective_controlled_ablation`, `tab:film_ablation`, `tab:notation`, `fig:accuracy_cost_pareto` y `fig:rgs_vs_sequential`.
- **Texto que no se sostiene:** `.tex:389` no aclara que Angular-Only no sabe qué dirección predecir; `.tex:738` promete medidas en tejido homogéneo que no se reportan; `.tex:54` afirma menor memoria sin medirla.
- **Bibliografía:** faltan DDM2, Patch2Self2 y SSDLFT.

## 3. Decisiones

### Resueltas

- **Patch2Self propio:** es el método de 2020, OLS con intercepto y cada dirección a partir de las otras `G-1`, sin aproximación ni azar. No se parcha DIPY porque sus dos versiones fallan en este entorno. En Métodos se dice por qué. La fila se llama "Patch2Self (exact OLS)".
- **Su costo se reporta en el texto** como tiempo de CPU. No va en la columna de tiempos, que es de una L4.
- **Mensaje frente a Patch2Self:** Restormer lo supera en PSNR-ROI en las 4 σ y ambos modelos tienen mejor FA en las 4. DRCNet no lo supera de forma consistente. Todo con una semilla, y así se dice.
- **Reusar antes de crear:** la revisión por dirección va en `tier0b_gates.py`, con su tipo `Check`; las marcas del diagrama salen de `sequential_edge_targets` (`sequential_windows.py:42`); la máscara de Stanford, de `load_shared_brain_mask` (`wm_mask.py:180`).
- **Diagramas generados desde código**, para poder probar su contenido.
- **De 22 figuras a 17.** Los fixels pasan de 4 a 1 y las DWI por ROI de 3 a 1, con recorte más amplio, nombres legibles y colores explicados.
- **Restormer supervised:** si la causa es una falla del entrenamiento, se re-entrena en Lightning (la corrida anterior tomó 5.5 h de L4). Si vuelve a fallar, sale la fila.
- **Semillas de entrenamiento 91031 y 91041**, con ambos modelos y ambos muestreos: 8 corridas y unas 19 h de L4, según los tiempos ya medidos. El ruido y la inferencia quedan fijos en 91021. Hay que ponerlo explícito, porque `resolve_noise_seed` (`repro_seed.py:76`) toma la de entrenamiento si `data.noise_seed` va vacío.
- **Regla fijada antes de ver los resultados:** el texto dice que la ventaja de RGS se repite solo si es positiva en las 6 comparaciones. Si no, dice que no es consistente y se ajustan abstract y conclusión. Se reportan las tres diferencias, su media y su rango, sin valor p.
- **Las tablas principales siguen con la semilla 91021.** Las réplicas van en una tabla aparte.
- **El entregable es el PDF del artículo**, porque la modalidad registrada es tesis por artículo.

### Diferidas

- **Título y "architecture-agnostic":** se discuten con el asesor, porque cambian cómo se presenta la contribución.
- **Formato CIMAT:** hasta tener los requisitos.

## 4. Pasos

1. **Bitácora.** Copiar este plan a `.cursor/plans/` del repo, como los anteriores. En la bitácora:
   - Snapshot: fecha, meta inmediata y veredicto.
   - Sección "Tier 0c" con una casilla por paso y la regla de calidad.
   - "Evaluación 3": los dos fallos de DIPY y la revisión de figuras, enlazando por ruta y sin copiar tablas.
   - Fila en "Registro de planes" y línea en el Changelog.
   - Cerrar lo obsoleto: casilla de MP-PCA, notas de "el `.tex` todavía...", y aclarar que el Pareto de `N_c`/`N_p` necesita volver a inferir.
   - Hecho: `test_ledger_tracks_t0c` pasa. Al terminar cada paso siguiente se marca su casilla.
2. **Patch2Self propio.** Nuevo `src/p2s/exact_ols.py`. Backend `exact_ols` por defecto y `dipy` retirado en [src/p2s/run.py](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/src/p2s/run.py) (líneas 28, 83-104, 118, 360-373 y 616-622) y `src/p2s/config.yaml` (11 y 43). Actualizar los demás sitios que usan la ruta o el nombre:
   - `experiments/dbrain_image_rows.yaml:48-70` y `experiments/dbrain_dti_rows.yaml:48-55`.
   - `src/paper_eval/tier0b_table.py:257` y `:287`.
   - `src/paper_eval/stage_dbrain_baseline_arrays.py:39` y `export_stanford_baseline_arms.py:116`.
   - `experiments/validate_protocol_final.py:224` y `:327`, los 6 jobs de `paper_manifest_final.yaml`, `smoke_baselines_protocol.py:8` y `run_paper_pilot.py:285`.
   - Las salidas viejas se conservan en su carpeta `backend_dipy_model_ols`; las nuevas van a `backend_exact_ols`.
   - Hecho: las 4 σ reproducen la sección 2 con tolerancia de 0.001 dB y 0.0001 en FA, y Stanford queda corrido.
3. **Revisión por dirección.** `check_directions` en [src/paper_eval/tier0b_gates.py](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/src/paper_eval/tier0b_gates.py), llamada desde `check_array`, y etapa `directions` que escribe `experiments/tier0b_results/direction_audit.json`. Las filas sin array local se revisan en un job CPU de Lightning sobre `tier0b-l4-d13d`. Hecho: 45 filas en el reporte y 0 FAIL. Lo que falle se corrige y se vuelve a correr antes de seguir.
4. **Restormer supervised.** Medir los vóxeles con DWI menor o igual a 0 y su parte del error de MD, junto a la de MD-S2S, en el mismo reporte. Hecho: causa escrita con su número, corrida nueva, o fila eliminada.
5. **Tablas y frases.** Regenerar `dbrain_v2_table.csv` y las tablas; actualizar [experiments/paper_claims_v2.yaml](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/experiments/paper_claims_v2.yaml), abstract, resultados, discusión y conclusión. Hecho: solo cambian las 4 filas de Patch2Self y las que salgan de los pasos 3 y 4.
6. **Diagramas** en [src/paper_eval/render_arch_figures.py](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/src/paper_eval/render_arch_figures.py). Rehacer los tres incorrectos y comparar DRCNet, Restormer3D, Plain-CNN y Res-CNN con su código. Hecho: los siete salen de código y sus tests pasan.
7. **Figuras de resultados.** FA/MD, cualitativa y Stanford con máscara de cerebro y escala tomada solo de adentro. Pareto con la leyenda fuera. Fixels y DWI consolidados. Los arrays de Stanford que faltan (Restormer-2D, Res-CNN-2D y Restormer3D-large) se bajan de Lightning; si no están, se vuelven a inferir en GPU. Hecho: cada figura se lee al tamaño impreso y se cita en el texto.
8. **Texto** en [paper/Sepulveda_dwmri_restormer.tex](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/paper/Sepulveda_dwmri_restormer.tex), líneas 54, 334, 389 y 738, más la mancha de MD-S2S en el pie de su figura. Hecho: ninguna frase afirma algo que no se midió.
9. **Trabajo previo.** Citar DDM2, Patch2Self2, SSDLFT y el sesgo Rician en FA (Jones y Basser, 2004), cada una verificada en la página de la editorial. Precisar qué es nuevo: re-muestreo aleatorio del contexto y máscara solo en el target. Hecho: 4 referencias nuevas, con su DOI o enlace en el `.bib`.
10. **Semillas.** Ola `seeds` en [src/paper_eval/tier0b_batch.py](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/src/paper_eval/tier0b_batch.py) con las compuertas de Tier 0b. Flujo de GPU: commit y push a `main` con tu aprobación, pull en Lightning, correr, traer el registry y registrar en la bitácora. Se lanza después del paso 1. Hecho: 8 de 8 corridas pasan las compuertas y la revisión por dirección, y el texto sigue la regla.
11. **Cierre.** Secciones 8 y 9.

## 5. Código crítico

Todo lo que sigue se ejecutó en memoria contra el repo actual, excepto `nonpositive_share` y `sampling_gain_repeats`.

```python
# src/p2s/exact_ols.py
def patch2self_exact(dwi, *, max_cond=1e8):
    """Patch2Self (2020) with exact OLS: predict each direction from the other G-1.

    ``dwi`` is (X, Y, Z, G) without b0s. Deterministic; no sketching.
    """
    n_dirs = dwi.shape[-1]
    x = dwi.reshape(-1, n_dirs).astype(np.float64)
    if n_dirs < 3 or x.shape[0] <= n_dirs or not np.isfinite(x).all():
        raise ValueError(f"p2s_bad_input {dwi.shape}")
    mean = x.mean(axis=0)
    centered = x - mean
    gram = centered.T @ centered
    out = np.empty_like(x)
    for g in range(n_dirs):
        keep = np.arange(n_dirs) != g
        block = gram[np.ix_(keep, keep)]
        if np.linalg.cond(block) > max_cond:
            raise ValueError(f"p2s_ill_conditioned direction={g}")
        weights = np.linalg.solve(block, gram[keep, g])
        out[:, g] = centered[:, keep] @ weights + mean[g]
    return out.reshape(dwi.shape)


# src/paper_eval/tier0b_gates.py
def check_directions(dwi01, gt01, roi, *, row, max_drop_db=3.0):
    """Compare directions with each other; the DIPY copy scored 16.66 against 25.5 dB."""
    checks = [
        Check(row, "duplicate_volume", "FAIL", f"{g - 1}=={g}")
        for g in range(1, dwi01.shape[-1])
        if np.array_equal(dwi01[..., g], dwi01[..., g - 1])
    ]
    mse = [
        np.mean((np.clip(dwi01[..., g][roi], 0, 1) - gt01[..., g][roi]) ** 2, dtype=np.float64)
        for g in range(dwi01.shape[-1])
    ]
    psnr = -10 * np.log10(mse)
    checks += [
        Check(row, "direction_outlier", "FAIL", f"{g}: {psnr[g]:.2f} dB")
        for g in np.flatnonzero(psnr < np.median(psnr) - max_drop_db)
    ]
    detail = f"{psnr.min():.2f}..{psnr.max():.2f} dB"
    return checks or [Check(row, "directions", "PASS", detail)]


def nonpositive_share(dwi01, md_error, roi):
    """Voxels whose tensor fit saw a DWI <= 0, and their share of the MD error."""
    bad = (dwi01.min(axis=-1) <= 0) & roi
    return int(bad.sum()), float(md_error[bad].sum() / md_error[roi].sum())


# src/paper_eval/plot_dbrain_qualitative.py and plot_stanford_stage1.py
def map_limits(ref, mask, *, error_of=None):
    """Display range from inside the brain only."""
    if error_of is None:
        return tuple(np.percentile(ref[mask], (1, 99)))
    return 0.0, float(np.percentile(np.abs(error_of - ref)[mask], 98))


# src/paper_eval/tier0b_batch.py
REPLICATE_SEEDS = (91031, 91041)
SEED_SETS = (  # only the training seed moves
    "dbrain.train.seed={seed}",
    f"dbrain.data.noise_seed={NOISE_SEED}",
    f"dbrain.reconstruct.seed={NOISE_SEED}",
)


def sampling_gain_repeats(gains_by_backbone):
    """Rule fixed before the runs: positive in every seed of every backbone."""
    if any(len(gains) != 3 for gains in gains_by_backbone.values()):
        raise ValueError("replicates_need_three_seeds")
    return all(gain > 0 for gains in gains_by_backbone.values() for gain in gains)
```

Puntos delicados:

- **Ejes y ventana:** la regresión recibe solo las DWI, `noisy[..., nb0:]` con `nb0 = 6`. Los b0 se copian sin cambio.
- **Recorte:** el ajuste usa el volumen completo (Z = 97); el recorte a 96 es posterior, igual que antes.
- **Semilla del ruido:** 91021 en todas las filas y réplicas.
- **Unidades:** FA y MD se calculan con la salida nativa sin recortar; solo la imagen se recorta a [0,1].
- **Mapas:** fuera de la máscara se dibuja NaN, no cero.

## 6. Unit tests

Todos sintéticos y en CPU, salvo los que dicen "datos reales", que solo corren con `DWMRI_REAL_DATA=1` y se omiten si falta el archivo.

**Paso 1, `tests/test_thesis_ledger.py`**

- `test_ledger_tracks_t0c` (falla hoy): existe la sección Tier 0c con 11 casillas, la fila del plan, la Evaluación 3 y la línea del Changelog, y sus enlaces apuntan a archivos que existen.

**Paso 2, `tests/test_p2s_exact.py`**

- `test_exact_matches_sklearn`: tolerancia 1e-8.
- `test_own_volume_is_never_used`: sumar 1.0 a un vóxel cambia su propia predicción menos de 0.05.
- `test_mean_is_preserved`: tolerancia 1e-10. DIPY `version=1` falla esto.
- `test_last_direction_is_not_a_copy` (regresión, falla hoy a través de `p2s.run`, con 2 b0 y 14 DWI).
- `test_ill_conditioned_raises`: dos direcciones iguales dan error, no un resultado silencioso.
- `test_no_dipy_patch2self`: guarda AST en `src/` y `experiments/`.
- `test_real_sigma_010` (datos reales): 25.511 dB con tolerancia 0.001 y FA 0.0602 con tolerancia 0.0001.

**Paso 3, `tests/test_tier0b_gates.py`**

- `test_good_arm_passes` y `test_copied_direction_fails`.
- `test_audit_report_covers_every_row` (falla hoy): el JSON versionado tiene las 45 filas del CSV y 0 FAIL.

**Paso 4, `tests/test_tier0b_gates.py`**

- `test_nonpositive_share`: 1 vóxel malo de 4 con error 3 de un total de 6 da (1, 0.5).

**Paso 5, `tests/test_paper_claims.py`, `test_paper_tables.py` y `test_tier0b_table.py`**

- `test_only_expected_rows_change`: contra el CSV de `00b6da7`, las filas ajenas a Patch2Self son idénticas, salvo las listadas por los pasos 3 y 4.
- `test_every_claim_is_in_tex` y `test_tex_tables_match_sources`, con los números nuevos.
- `test_rankings_against_patch2self`: Restormer arriba en las 4 σ, DRCNet abajo en 0.05 y 0.15, y FA de ambos menor en las 4.
- `test_md_scale_and_tie`: negrita solo en DRCNet (7.59 contra 7.60); el empate se prueba con datos sintéticos.

**Paso 6, `tests/test_paper_figures.py`**

- `test_pipeline_labels_match_method`: la pérdida usa `m_i = 1`, el target se llama ruidoso y no aparece "Ground Truth".
- `test_sequential_marks_match_sampler`: con `G = 16` y `K = 5` las marcas son `[0, 1, 2, 3]`, 15 no está marcada, y todos los renglones tienen 5 canales.
- `test_diagrams_match_models`: canales, bloques y capas FiLM coinciden con cada modelo; Restormer-2D tiene 0 FiLM.

**Paso 7, `tests/test_paper_figures.py` y `test_paper_claims.py`**

- `test_maps_ignore_background` (regresión, falla hoy): cambiar el fondo no cambia la escala.
- `test_fonts_are_readable`: ningún texto queda por debajo de 7 pt al ancho impreso.
- `test_every_float_is_referenced` (regresión, falla hoy): toda tabla y figura se cita, incluidas las citadas por rango.

**Paso 8, `tests/test_paper_claims.py`**

- `test_noise_clipping_is_stated` (regresión, falla hoy): el texto lo dice y `add_noise` no pasa de 1.
- `test_unsupported_statements_are_gone` (falla hoy): no quedan "memory demand" sin medir ni las medidas de tejido homogéneo.

**Paso 9, `tests/test_paper_claims.py`**

- `test_required_citations` (falla hoy): las 4 claves nuevas existen en el `.bib`, tienen DOI o URL y se citan.

**Paso 10, `tests/test_seed_replicates.py`**

- `test_seed_jobs_change_only_training_seed`: ver código.
- `test_replicates_match_registry`: cada número de la tabla de réplicas sale del registry, con tolerancia 1e-12 antes de redondear.
- `test_sampling_claim_follows_rule`: la frase del texto coincide con `sampling_gain_repeats`.

**Paso 11, `tests/test_thesis_ledger.py`**

- `test_t0c_is_closed`: las 11 casillas están marcadas y el reporte por dirección tiene 0 FAIL.

Código de los más delicados:

```python
def phantom(n_dirs=14, sigma=0.03):
    rng = np.random.default_rng(0)
    shape = (16, 16, 12)
    v = rng.standard_normal((n_dirs, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    decay = np.exp(-3 * rng.uniform(0, 0.25, shape + (3,)) @ (v.T**2))
    clean = rng.uniform(0.3, 0.7, shape)[..., None] * decay
    return clean, clean + sigma * rng.standard_normal(clean.shape)


def test_exact_matches_sklearn():
    _, noisy = phantom()
    x = noisy.reshape(-1, 14)
    want = [LinearRegression().fit(np.delete(x, g, 1), x[:, g]).predict(np.delete(x, g, 1))
            for g in range(14)]
    np.testing.assert_allclose(patch2self_exact(noisy).reshape(-1, 14), np.stack(want, 1), atol=1e-8)


def test_own_volume_is_never_used():
    _, noisy = phantom()
    bumped = noisy.copy()
    bumped[3, 4, 5, 7] += 1.0
    change = patch2self_exact(bumped)[3, 4, 5, 7] - patch2self_exact(noisy)[3, 4, 5, 7]
    assert abs(change) < 0.05  # only through the fitted weights; an identity map gives 1.0


def test_last_direction_is_not_a_copy():
    clean, noisy = phantom()
    last = patch2self_exact(noisy)[..., 13]
    assert np.argmin([np.mean((last - clean[..., g]) ** 2) for g in range(14)]) == 13


def test_copied_direction_fails():
    rng = np.random.default_rng(0)
    gt = rng.uniform(0.2, 0.8, (12, 12, 8, 10))
    roi = np.ones(gt.shape[:3], bool)
    arm = gt + 0.05 * rng.standard_normal(gt.shape)
    assert [c.level for c in check_directions(arm, gt, roi, row="x")] == ["PASS"]
    arm[..., 9] = arm[..., 8]
    names = {c.name for c in check_directions(arm, gt, roi, row="x")}
    assert names == {"duplicate_volume", "direction_outlier"}


def test_maps_ignore_background():
    rng = np.random.default_rng(0)
    ref = rng.random((20, 20))
    arm = ref + 0.01 * rng.standard_normal(ref.shape)
    mask = np.zeros(ref.shape, bool)
    mask[5:15, 5:15] = True
    before = map_limits(ref, mask), map_limits(ref, mask, error_of=arm)
    ref[~mask], arm[~mask] = 99.0, -99.0
    assert before == (map_limits(ref, mask), map_limits(ref, mask, error_of=arm))


def test_seed_jobs_change_only_training_seed():
    inv, jobs = load_inventory(ROOT / INVENTORY), load_manifest_jobs(ROOT / MANIFEST)
    rows = {row["id"]: row for row in inv["rows"]}
    folders = set()
    for row_id in ("drcnet_seq_k16", "drcnet_rgs_k16_s010", "restormer_seq_k16", "restormer_rgs_k16_s010"):
        base = [str(token) for token in jobs[rows[row_id]["job"]]["command"]]
        for seed in REPLICATE_SEEDS:
            cmd = base + [t for item in SEED_SETS for t in ("--set", item.format(seed=seed))]
            settings = effective_settings(cmd, ROOT / "src")
            assert settings.train.seed == seed
            assert resolve_noise_seed(settings) == resolve_inference_seed(settings) == 91021
            assert passes_per_volume(settings) == 192
            segment = train_variant_segment(settings, "dbrain", progressive_applies=True)
            assert segment == f"_var_seed{seed}"
            folders.add((row_id, segment))
    assert len(folders) == 8
```

## 7. Riesgos y tech debt

- **La revisión por dirección puede encontrar más fallas.** Es justo para eso; cada una se corrige antes de tocar el texto.
- **Las semillas pueden contradecir la afirmación central.** Se reporta lo que salga; la regla ya está fijada.
- **Hardware distinto:** la semilla 91021 se entrenó en una T4 y las nuevas irán en una L4. Cada comparación RGS menos secuencial queda dentro del mismo hardware. Se dice en el texto.
- **Umbral de 3 dB:** es una elección. `# TODO: tech debt — 3 dB direction threshold is empirical (known arms spread about 1 dB)`. Si una fila lo pasa por poco, se mira a mano y se anota.
- **Límite de condición 1e8:** `# TODO: tech debt — max_cond checked on D-Brain only (30 to 1001); confirm on Stanford G=150`.
- **Arrays de Stanford:** en local solo están ruidoso, MP-PCA, DRCNet y Restormer. No se ha confirmado que los otros sigan en Lightning.
- **Referencias nuevas:** vienen de una revisión previa; ninguna entra sin verificarse.

## 8. Validación

```bash
cd /Users/francisco/Documents/TechJourney/TechJourney/DWMRI
uv run python -m paper_eval.tier0b_gates --stage directions --root . --out experiments/tier0b_results
uv run python -m paper_eval.tier0b_table --results experiments/tier0b_results
uv run python -m paper_eval.paper_tables --check
uv run --extra dev ruff check src tests experiments
uv run --extra dev python -m pytest -q
DWMRI_REAL_DATA=1 uv run --extra dev python -m pytest -q tests/test_p2s_exact.py
cd paper && latexmk -pdf -outdir=/tmp/dwmri-t0c Sepulveda_dwmri_restormer.tex
```

La etapa `directions` se agrega en el paso 3; hoy ese comando todavía no existe.

Criterios de aceptación:

- 45 filas y 8 réplicas con 0 FAIL por dirección.
- Patch2Self: 31.110, 25.511, 21.609 y 18.567 dB, con tolerancia de 0.001.
- Tablas del `.tex` idénticas al generador, y suite sin fallos.
- PDF sin referencias indefinidas, con 17 figuras, y cada página y figura revisada a la vista al tamaño impreso.

## 9. Cierre

- **Checkpoint con `dwmri-tesis-progreso`:** snapshot, casillas de T0-C, Changelog, estado del plan en el registro y Evaluación 3 al día. Enlaces por ruta, sin copiar tablas.
- **Commit y push** a `main` con tu aprobación.
- **Mensaje para tu asesor** en el chat: cambios, límites y las decisiones que necesitamos de él.
- **Meta siguiente:** su revisión.
