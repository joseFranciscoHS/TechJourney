---
name: Tier 1b sesgo intensidad
overview: Medir y versionar el sesgo de intensidad en la ROI de las 12 corridas con semilla, separando lo que ya trae el ruido Rician de lo que añade cada modelo. Todo en CPU local; solo hay que bajar 6 arrays de Lightning.
todos:
  - id: seed-arrays
    content: "Paso 1: bajar los 6 arrays de tier0c-seeds-l4 y añadir seeds/arrays a _hybrid_array_candidates. Test: test_seed_replicate_arrays_are_found"
    status: completed
  - id: bias-functions
    content: "Paso 2: intensity_bias y published_metrics en tier0b_gates.py. Tests: test_intensity_bias_splits_mse, test_intensity_bias_uses_clip_and_roi, test_intensity_bias_rejects_other_layouts, test_published_metrics_reads_clip"
    status: completed
  - id: bias-stage
    content: "Paso 3: etapa bias (build_bias, run_gate y --stage). Test: test_bias_stage_flags_a_wrong_array"
    status: completed
  - id: versioned-report
    content: "Paso 4: correr la etapa y versionar intensity_bias.json y gates/bias.json. Tests: test_versioned_bias_report, test_noise_floor_is_rician (opt-in)"
    status: completed
  - id: validate-ledger
    content: "Paso 5: ruff, pytest completo y checkpoint de la bitácora (1b, Evaluación 4, alcance de 1c, plan y Changelog). Test: test_1b_links_its_report"
    status: in_progress
isProject: false
---

# Tier 1b: medir el sesgo de intensidad

## 1. Objetivo y alcance

Cierra **Tier 1b** de la [bitácora](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/experiments/tesis_cierre_progreso.md): un JSON versionado con sesgo, PSNR-ROI, SSIM-ROI y FA-MAE de cada corrida.

Entra:

- 12 corridas a K=16 y σ=0.10: DRCNet y Restormer, RGS y secuencial, semillas 91021, 91031 y 91041.
- 5 filas de referencia, ya en local: entrada ruidosa, Patch2Self, MP-PCA, MD-S2S y DRCNet supervisado. Sin ellas no se sabe si el sesgo viene del modelo o del ruido.

Queda fuera:

- Texto del manuscrito: es 1c.
- Corregir el sesgo o cambiar la pérdida: sería un método nuevo (Tier 2).
- Otros niveles de ruido y valores de `K`: no tienen réplicas de semilla.

## 2. Diagnóstico

Medición de hoy en modo solo lectura, con los 6 arrays locales y las 5 referencias. Sesgo = media de `clip(predicción) - limpio` en la ROI. Fracción = `sesgo² / MSE`.

- **Entrada ruidosa:** +0.0233, 5 % de su error. La media Rician teórica a σ=0.10 da +0.0235.
- **Patch2Self / MP-PCA / MD-S2S:** +0.0223 / +0.0233 / +0.0282.
- **DRCNet supervisado:** +0.0007. Es el único que entrena con el volumen limpio.
- **DRCNet 91021, RGS / secuencial:** +0.0233 / +0.0231, 22 % / 20 % del error.
- **Restormer 91021, RGS / secuencial:** +0.0326 / +0.0332, 39 % / 36 %.
- **Restormer RGS 91031 / 91041:** +0.0272 / +0.0653, 26 % / 68 %.

**Lectura provisional:** en DRCNet 91021 el sesgo es el del ruido Rician, que el modelo no quita. Restormer añade un exceso propio: +0.009 en 91021, +0.004 en 91031 y +0.042 en 91041. La bitácora hoy presenta todo el sesgo como si fuera de los modelos. Faltan 6 corridas para confirmarlo.

Estado del código y los datos:

- El PSNR-ROI recalculado coincide a 4 decimales con el publicado en las 11 filas.
- Los 6 `.npy` que faltan siguen en el job `tier0c-seeds-l4` (verificado hoy): DRCNet RGS y secuencial, y Restormer secuencial, semillas 91031 y 91041.
- `_hybrid_array_candidates` en [tier0b_gates.py](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/src/paper_eval/tier0b_gates.py) (L846-854) no busca en `seeds/arrays`, así que `load_audit_dwi01` no encuentra ninguna réplica.

## 3. Decisiones

Resueltas:

- **Etapa nueva `bias` en `tier0b_gates.py`**, igual que `mdshare`. Reutiliza referencia, ROI, carga de arrays y reporte.
- **Salida con clip**, que es la del número principal del paper.
- **SSIM-ROI y FA-MAE se leen de las fuentes versionadas.** Recalcularlas toma unos 155 s por corrida y no aporta. El PSNR-ROI sí se recalcula y debe coincidir: así se comprueba que cada array es el de su registro.
- **El piso de ruido es el sesgo medido en la entrada ruidosa** (misma realización, ROI y clip). `excess_bias = bias - piso`.
- **No se guarda un "PSNR sin sesgo".** Usa el volumen limpio como oráculo y podría citarse como resultado.

Diferidas:

- Por qué Restormer 91041 añade +0.042. Su error crece en intensidades altas (+0.096 donde el valor limpio pasa de 0.6), lo que no parece piso Rician. Basta con reportarlo.

## 4. Pasos

1. **Bajar los 6 arrays** a `tmp/tier0b/seeds/arrays/<id>/` (unos 2.5 GB; hay 28 GB libres) y añadir esa ruta a `_hybrid_array_candidates`. Hecho: 6 archivos de 415,236,224 bytes y las 12 corridas se resuelven.
2. **`intensity_bias` y `published_metrics`** en `tier0b_gates.py`. Hecho: pasan los tests sintéticos.
3. **Etapa `bias`:** `build_bias`, su entrada en `run_gate` y en `--stage`. Hecho: un array que no corresponde a su registro da FAIL y código de salida 1.
4. **Correr y versionar** `intensity_bias.json` y `gates/bias.json` en `experiments/tier0b_results/`. Hecho: 17 filas, 0 FAIL.
5. **Validación y bitácora.** Ver secciones 8 y 9.

## 5. Código crítico

Descarga (requiere red completa):

```bash
BASE=lit://josesepulveda-org/personal/jobs/tier0c-seeds-l4/TechJourney/DWMRI/tmp/tier0b/seeds/arrays
for id in {drcnet_rgs_k16_s010,drcnet_seq_k16,restormer_seq_k16}_seed{91031,91041}; do
  mkdir -p "tmp/tier0b/seeds/arrays/$id"
  uv run --extra lightning lightning cp "$BASE/$id/denoised_$id.npy" "tmp/tier0b/seeds/arrays/$id/denoised_$id.npy"
done
```

En `tier0b_gates.py`. El test `test_no_duplicated_constants` prohíbe escribir `91021` ahí: se usa `NOISE_SEED`.

```python
BIAS_ARMS = (
    ("DRCNet", "rgs", "drcnet_rgs_k16_s010"),
    ("DRCNet", "sequential", "drcnet_seq_k16"),
    ("Restormer", "rgs", "restormer_rgs_k16_s010"),
    ("Restormer", "sequential", "restormer_seq_k16"),
)
BIAS_REFERENCES = (  # the noisy input goes first: its bias is the noise floor
    "noisy_s010", "p2s_s010", "mppca_s010", "mds2s_s010", "drcnet_supervised_s010",
)
BIAS_SIGMA = 0.10
PSNR_MATCH_DB = 1e-3


def intensity_bias(dwi01, gt01, roi):
    """Signed mean ROI error after clip. MSE = bias**2 + variance of the error."""
    if dwi01.shape != gt01.shape or roi.shape != gt01.shape[:3]:
        raise ValueError(f"bias_shape_mismatch {dwi01.shape} {gt01.shape} {roi.shape}")
    clean = gt01[roi].astype(np.float64)  # (n_roi, n_directions)
    error = np.clip(dwi01[roi].astype(np.float64), 0.0, 1.0) - clean  # > 0: too bright
    mse, bias = float(np.mean(error**2)), float(error.mean())
    by_direction = error.mean(axis=0)
    return {
        "bias": bias,
        "bias_share": bias**2 / mse,
        "bias_direction_min": float(by_direction.min()),
        "bias_direction_max": float(by_direction.max()),
        "mse_roi": mse,
        "psnr_roi": float(10 * np.log10(clean.max() ** 2 / mse)),
    }


def published_metrics(row_id, table, registry):
    """Metrics already in the paper sources: main CSV, or registry for replicates."""
    if row_id in table:
        return {k: float(table[row_id][k]) for k in ("psnr_roi", "ssim_roi", "fa_mae")}
    entry = registry[row_id]
    roi = entry["image_metrics"]["variants"]["clip"]["roi"]  # never rescale_per_volume
    return {
        "psnr_roi": float(roi["psnr"]),
        "ssim_roi": float(roi["ssim"]),
        "fa_mae": float(entry["dti_metrics"]["fa_mae"]),
    }
```

Núcleo de `build_bias`. Si falta un array, `load_audit_dwi01` lanza `FileNotFoundError` y no se escribe un reporte parcial.

```python
def measure(row_id):
    dwi01 = load_audit_dwi01(row_id, BIAS_SIGMA, root, ref, inv["reference"])
    got = intensity_bias(dwi01, gt01, roi)
    want = published_metrics(row_id, table, registry)
    gap = abs(got["psnr_roi"] - want["psnr_roi"])
    level = "PASS" if gap <= PSNR_MATCH_DB else "FAIL"
    checks.append(Check(row_id, "psnr_roi_matches", level, f"{gap:.2e} dB"))
    return {"id": row_id, **got, **want}  # published values win

references = [measure(row_id) for row_id in BIAS_REFERENCES]
floor = references[0]["bias"]
runs = [
    {"backbone": backbone, "sampling": sampling, "seed": seed, **measure(row_id)}
    for backbone, sampling, base in BIAS_ARMS
    for seed, row_id in [
        (NOISE_SEED, base),  # the primary training seed equals the noise seed
        *((s, f"{base}_seed{s}") for s in REPLICATE_SEEDS),
    ]
]
for row in references + runs:
    row["excess_bias"] = row["bias"] - floor
```

El JSON lleva además `definition`, `sigma`, `noise_seed`, `roi_voxels` y `noise_floor_bias`.

## 6. Unit tests

En `tests/test_tier0b_gates.py`, salvo donde se indica.

- **Paso 1, `test_seed_replicate_arrays_are_found`** (regresión, falla hoy): crea un `.npy` en `tmp_path/tmp/tier0b/seeds/arrays/drcnet_seq_k16_seed91031/` y espera que sea un candidato.
- **Paso 2, `test_intensity_bias_splits_mse`:** sesgo ±0.05, fracción 0.2 y MSE 0.0125, tolerancia 1e-9. Comprueba el signo.
- **Paso 2, `test_intensity_bias_uses_clip_and_roi`:** un valor de 9.0 fuera de la ROI y otro de 1.5 donde el limpio es 1.0 no cambian el error.
- **Paso 2, `test_intensity_bias_rejects_other_layouts`:** `ValueError` con ejes `(Z, V, X, Y)` o con ROI 4D.
- **Paso 2, `test_published_metrics_reads_clip`:** registro sintético con `rescale_per_volume` distinto; espera los valores de `clip`.
- **Paso 3, `test_bias_stage_flags_a_wrong_array`:** referencia y cargador sintéticos; un PSNR publicado movido 0.01 dB da un FAIL solo en esa fila.
- **Paso 4, `test_versioned_bias_report`** (regresión, falla hoy porque no existe el JSON): 12 corridas únicas (2 × 2 × 3), 5 referencias, ROI 506452, métricas iguales a las fuentes y `excess_bias = bias - piso`. Sesgos ya medidos con tolerancia 1e-4.
- **Paso 4, `test_noise_floor_is_rician`** (opt-in, `DWMRI_REAL_DATA=1`): la media Rician teórica menos el valor limpio en la ROI queda a menos de 5e-4 del piso del JSON.
- **Paso 5, `test_1b_links_its_report`** en `tests/test_thesis_ledger.py`: si 1b está en `[x]`, su línea enlaza `intensity_bias.json` y el archivo existe.

```python
def _checkerboard(shape):
    return np.where(np.indices(shape).sum(axis=0) % 2, 0.1, -0.1)  # zero mean, even axes


@pytest.mark.parametrize("offset", [0.05, -0.05])
def test_intensity_bias_splits_mse(offset):
    gt = np.full((4, 4, 2, 6), 0.5)
    got = intensity_bias(gt + offset + _checkerboard(gt.shape), gt, np.ones((4, 4, 2), bool))
    assert got["bias"] == pytest.approx(offset, abs=1e-9)
    assert got["mse_roi"] == pytest.approx(0.05**2 + 0.1**2, abs=1e-9)
    assert got["bias_share"] == pytest.approx(0.2, abs=1e-9)


def test_intensity_bias_uses_clip_and_roi():
    gt = np.full((4, 4, 2, 6), 0.5)
    gt[0, 0, 0, 0] = 1.0
    roi = np.ones((4, 4, 2), bool)
    roi[3, 3, 1] = False
    arm = gt + 0.05
    arm[0, 0, 0, 0] = 1.5  # clips to 1.0: no error there
    arm[3, 3, 1] = 9.0  # outside the ROI
    n = int(roi.sum()) * 6
    assert intensity_bias(arm, gt, roi)["bias"] == pytest.approx(0.05 * (n - 1) / n)


MEASURED_BIAS = {  # read-only run of 2026-12-30
    "noisy_s010": 0.0233, "drcnet_rgs_k16_s010": 0.0233, "drcnet_seq_k16": 0.0231,
    "restormer_rgs_k16_s010": 0.0326, "restormer_seq_k16": 0.0332,
    "restormer_rgs_k16_s010_seed91031": 0.0272,
    "restormer_rgs_k16_s010_seed91041": 0.0653,
}
```

## 7. Riesgos y tech debt

- **Descarga cortada o equivocada:** la detectan el tamaño en bytes y la comparación de PSNR-ROI.
- **Las 6 corridas nuevas pueden no seguir el patrón.** La conclusión se escribe después de medir. Ningún test fija el resultado esperado de esas 6.
- **El piso vale para esta ROI, σ=0.10 y el ruido 91021.** En el código: `# TODO: tech debt — noise floor measured on one noise draw and one sigma`.
- **No es una descomposición causal.** El JSON muestra que el sesgo de un modelo coincide con el del ruido; no prueba por qué Restormer añade más.

## 8. Validación

Desde `DWMRI/`:

```bash
uv run python -m paper_eval.tier0b_gates --stage bias --root . --out tmp/tier0b
cp tmp/tier0b/intensity_bias.json experiments/tier0b_results/intensity_bias.json
cp tmp/tier0b/gates/bias.json experiments/tier0b_results/gates/bias.json
uv run ruff check src tests && uv run ruff format --check src tests
DWMRI_REAL_DATA=1 uv run pytest tests/test_tier0b_gates.py -k "bias or rician"
uv run pytest
```

La medición de las 17 filas debe tardar unos 3 minutos en CPU; la de hoy tardó cerca de 100 s con 11.

Criterios de aceptación:

- `bias: PASS=17 WARN=0 FAIL=0`.
- PSNR-ROI recalculado a menos de 0.001 dB del publicado en las 17 filas.
- `ruff` y `pytest` sin fallos.

## 9. Cierre

En la bitácora:

- Marcar 1b con `[x]`, enlazar el JSON y poner 1c como siguiente batch.
- Corregir el punto del sesgo en Evaluación 4: separar el piso de ruido del exceso de cada modelo, con los números de las 12 corridas.
- Ajustar el "Qué" de 1c para que el texto del paper haga esa misma separación.
- Añadir la fila del plan, copiar el plan a `.cursor/plans/` y añadir la línea del Changelog.

No se lanza ningún job en Lightning. El envío del PDF al asesor no depende de este batch. El commit y el push esperan tu aprobación.
