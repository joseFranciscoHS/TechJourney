---
name: Tier 1c sesgo al paper
overview: "Llevar al manuscrito el sesgo de intensidad de Tier 1b, separando el piso Rician del exceso de cada modelo, y reportar como exploratoria la ventaja de RGS en SSIM-ROI con sus dos cifras: 6 de 6 en el recorte y 5 de 6 dentro de la máscara. Todo en CPU local."
todos:
  - id: ssim-stage
    content: "Paso 1: ssim_mask_split, seed_run_ids y etapa ssimsplit en tier0b_gates.py. Tests: test_ssim_split_matches_published_crop, test_ssim_split_locates_the_error, test_ssim_split_rejects_other_layouts, test_ssimsplit_stage_flags_a_wrong_array"
    status: completed
  - id: ssim-report
    content: "Paso 2: correr la etapa y versionar ssim_mask_split.json y gates/ssimsplit.json. Test: test_versioned_ssim_split"
    status: completed
  - id: run-ops
    content: "Paso 3: load_run_report, run_pairs y _resolve_run en paper_claims.py. Tests: test_run_operations, test_run_report_rejects_bad_input, test_run_facts"
    status: completed
  - id: text-guards
    content: "Paso 4: escribir las guardas y confirmar que fallan con el .tex actual. Tests: test_ssim_wins_state_both_scopes, test_bias_text_separates_floor_and_excess, test_seed_table_matches_reports"
    status: completed
  - id: manuscript
    content: "Paso 5: frases en YAML y .tex (Métodos, Resultados, Discusión) y 4 columnas en tab:seed_replicates. Tests: test_every_claim_is_in_tex, test_seed_table_matches_reports"
    status: completed
  - id: pdf
    content: "Paso 6: recompilar el PDF y revisar como imagen las páginas cambiadas. Test: test_pdf_is_current"
    status: completed
  - id: validate-ledger
    content: "Paso 7: ruff, paper_tables --check, pytest completo y checkpoint de la bitácora. Test: test_1c_links_its_reports"
    status: in_progress
isProject: false
---

# Tier 1c: llevar el sesgo de intensidad al paper

## 1. Objetivo y alcance

Cierra **Tier 1c** de la [bitácora](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/experiments/tesis_cierre_progreso.md): cada número de sesgo y de SSIM-ROI entre semillas que aparezca en el PDF sale de un JSON versionado.

Entra:

- Medición versionada de SSIM dentro y fuera de la máscara en las 12 corridas con semilla.
- Frases auditables, 4 columnas nuevas en `tab:seed_replicates`, definición en Métodos y un ajuste en Discusión.
- PDF recompilado y bitácora.

Queda fuera:

- **Abstract y conclusión.** El resultado de SSIM es exploratorio y el sesgo es diagnóstico. Tier 1h los revisará con la inferencia estricta.
- **Corregir el sesgo.** Sería un método nuevo (Tier 2).
- **SSIM dentro de la máscara para los modelos 2D y Restormer-large.** No tienen réplicas de semilla. Se cubre con una advertencia general en Métodos y queda anotado en la bitácora.

## 2. Diagnóstico

**Sesgo**, de [intensity_bias.json](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/experiments/tier0b_results/intensity_bias.json):

- Entrada ruidosa: +0.0233, 5 % de su error. Es el piso Rician.
- Patch2Self +0.0223, MP-PCA +0.0233, MD-S2S +0.0282, DRCNet supervisado +0.0007.
- DRCNet 91021 queda en el piso con los dos muestreos. Sus 4 réplicas añaden entre 0.0082 y 0.0170.
- Restormer añade exceso en 5 de 6 corridas, entre 0.0038 y 0.0419. El máximo es RGS 91041: +0.0653, 68 % del error.
- En las 12 corridas, el sesgo explica entre 15 % y 68 % del MSE-ROI.
- En los 3 pares donde RGS pierde PSNR-ROI, la diferencia de sesgo² es al menos el 93.7 % de la diferencia de MSE. RGS tiene menor varianza del error en 5 de 6 pares.

**SSIM-ROI**, medido hoy en modo solo lectura:

- `ssim_cropped` ([metrics.py](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/src/utils/metrics.py), L105) promedia el recorte rectangular. El 61 % de sus vóxeles queda fuera de la máscara.
- Las 12 corridas tienen SSIM de 0.90 a 0.92 dentro y de 0.12 a 0.13 fuera.
- Ganancia RGS menos secuencial, recorte / máscara:
  - DRCNet: +0.0038 / +0.0080, +0.0051 / +0.0095, +0.0018 / +0.0030.
  - Restormer: +0.0068 / +0.0103, +0.0021 / +0.0100, +0.0033 / **−0.0017**.
- La hoja de ruta pide decir que RGS gana en las 6. En Restormer 91041 esa ventaja viene del fondo.

**Manuscrito:** [el .tex](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/paper/Sepulveda_dwmri_restormer.tex) solo menciona el sesgo sin números (L334 y L848) y no avisa cuánto fondo entra en SSIM-ROI (L341).

## 3. Decisiones

Resueltas:

- **SSIM-ROI con las dos cifras** y la palabra "exploratory" (tu elección).
- **"Citar el JSON" significa resolver los números desde él** con `paper_claims_v2.yaml`. El PDF no imprime rutas del repo.
- **Columnas nuevas en `tab:seed_replicates`**, no otra tabla: son las mismas 6 comparaciones.
- **Lenguaje no causal.** Que el piso aparezca en modelos entrenados con objetivos ruidosos es "consistent with" la media Rician. El exceso no tiene causa identificada.
- **La cota de 93.7 % se redondea hacia abajo** ("at least 93\%"), porque es un mínimo.
- **No se reporta un PSNR sin sesgo.** Se mantiene la decisión de 1b: usa el volumen limpio como oráculo.

Diferida:

- Causa del exceso en Restormer 91041. 1g y 1h pueden aportar datos.

## 4. Pasos

1. **Etapa `ssimsplit`** en [tier0b_gates.py](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/src/paper_eval/tier0b_gates.py): `ssim_mask_split`, `seed_run_ids` (compartida con `build_bias`), `build_ssimsplit`, y su entrada en `run_gate` y `--stage`. Hecho: un SSIM publicado que no coincide da FAIL.
2. **Correr y versionar** `ssim_mask_split.json` y `gates/ssimsplit.json` en `experiments/tier0b_results/`. Hecho: 12 PASS, 0 FAIL.
3. **Operaciones por corrida** en [paper_claims.py](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/src/paper_eval/paper_claims.py): `load_run_report` y `_resolve_run`. Hecho: reproducen los números de la sección 2.
4. **Guardas de texto y tabla.** Escribirlas antes de tocar el `.tex`. Hecho: fallan con el texto actual.
5. **Manuscrito:**
   - Métodos (tras L341): definición de sesgo, piso y exceso, y aviso del 61 %.
   - Resultados (tras L452): un párrafo de sesgo y uno de SSIM-ROI.
   - `tab:seed_replicates`: sesgo RGS, sesgo secuencial, ganancia de SSIM en el recorte y en la máscara.
   - Discusión (L848): reemplazar "does not explicitly correct Rician magnitude bias" por la versión con números.
6. **PDF.** Recompilar y revisar como imagen las páginas cambiadas.
7. **Validación y bitácora.** Secciones 8 y 9.

## 5. Código crítico

### `tier0b_gates.py`

```python
SSIM_BORDER = (SSIM_WINDOW - 1) // 2  # skimage drops this border before averaging
SSIM_MATCH = 5e-5  # the smallest published gain is 1.8e-3


def seed_run_ids():
    """(backbone, sampling, seed, row_id) for the 12 K=16 runs."""
    for backbone, sampling, base in BIAS_ARMS:
        yield backbone, sampling, NOISE_SEED, base  # primary training seed
        for seed in REPLICATE_SEEDS:
            yield backbone, sampling, seed, f"{base}_seed{seed}"


def ssim_mask_split(dwi01, gt01, roi):
    """Published SSIM-ROI, split by voxels centered inside or outside the mask."""
    if dwi01.shape != gt01.shape or roi.shape != gt01.shape[:3]:
        raise ValueError(f"ssim_shape_mismatch {dwi01.shape} {gt01.shape} {roi.shape}")
    x0, x1, y0, y1, z0, z1 = _bbox_3d(roi)  # same crop as ssim_cropped
    crop = np.s_[x0:x1, y0:y1, z0:z1]
    clean = gt01[crop]
    arm = np.clip(dwi01[crop], 0.0, 1.0).astype(clean.dtype)
    _, smap = structural_similarity(
        clean,
        arm,
        data_range=float(clean.max() - clean.min()),
        channel_axis=3,
        full=True,
    )
    inner = (slice(SSIM_BORDER, -SSIM_BORDER),) * 3
    smap, mask = smap[inner], roi[crop][inner]
    return {
        "ssim_crop": float(smap.mean()),
        "ssim_in_mask": float(smap[mask].mean()),
        "ssim_out_mask": float(smap[~mask].mean()),
        "n_in_mask": int(mask.sum()),
        "n_out_mask": int((~mask).sum()),
    }
```

`build_ssimsplit` sigue a `build_bias`: compara `ssim_crop` con `published_metrics(...)["ssim_roi"]` y guarda el valor publicado como `ssim_roi`. El JSON lleva `definition`, `sigma`, `noise_seed`, `roi_voxels`, `outside_mask_pct` (del recorte completo) y `runs`. No escribir `91021` como literal: lo prohíbe `test_no_duplicated_constants`.

### `paper_claims.py`

`_resolve` busca `FORMATS[metric]` al inicio y fallaría con `bias`. Por eso las operaciones nuevas van en una función aparte y `render_claims` elige según `RUN_OPS`.

```python
COUNT_WORDS = ("zero", "one", "two", "three", "four", "five", "six")
RUN_FORMATS = {
    "bias": (4, 1), "excess_bias": (4, 1), "bias_share": (0, 100),
    "ssim_roi": (4, 1), "ssim_in_mask": (4, 1),
}
LOWER_IS_BETTER = {"mse_roi", "error_variance"}


def load_run_report(table, bias=BIAS_REPORT, ssim=SSIM_REPORT):
    """The 12 seed runs and 5 references, with bias and split SSIM per id."""
    docs = [
        json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
        for path in (bias, ssim)
    ]
    protocol = [(d["sigma"], d["noise_seed"], d["roi_voxels"]) for d in docs]
    if protocol[0] != protocol[1]:
        raise ValueError(f"run_protocol_mismatch {protocol}")
    split = {row["id"]: row for row in docs[1]["runs"]}
    if len(split) != 12 or split.keys() != {row["id"] for row in docs[0]["runs"]}:
        raise ValueError("run_ids_mismatch")
    rows = {row["id"]: dict(row) for row in docs[0]["references"] + docs[0]["runs"]}
    for row_id, row in rows.items():
        if row_id in table and int(table[row_id]["roi_voxels"]) != protocol[0][2]:
            raise ValueError(f"run_roi_mismatch {row_id}")
        row["error_variance"] = row["mse_roi"] - row["bias"] ** 2
    for row_id, row in split.items():
        if row["ssim_roi"] != rows[row_id]["ssim_roi"]:
            raise ValueError(f"run_ssim_mismatch {row_id}")
        rows[row_id]["ssim_in_mask"] = row["ssim_in_mask"]
    return {"rows": rows, "outside_pct": docs[1]["outside_mask_pct"]}


def run_pairs(rows):
    """(rgs, sequential) per backbone and training seed. Gains are rgs - sequential."""
    by_key = {
        (r["backbone"], r["seed"], r["sampling"]): r
        for r in rows.values() if "sampling" in r
    }
    pairs = [
        (row, by_key[name, seed, "sequential"])
        for (name, seed, mode), row in by_key.items() if mode == "rgs"
    ]
    if len(pairs) != 6:
        raise ValueError(f"run_pairs {len(pairs)}")
    return pairs
```

Operaciones de `_resolve_run`:

- `run_value`, `run_min`, `run_max`: sin ids, usan las 12 corridas. `bias` se escribe con signo; `excess_bias`, sin signo.
- `run_above_floor`: cuántas corridas tienen `excess_bias > 0`.
- `pair_wins`: victorias de RGS sin redondear, con la dirección según `LOWER_IS_BETTER`.
- `pair_gain_min`, `pair_gain_max`.
- `lost_pairs`: pares donde RGS tiene mayor `mse_roi`.
- `lost_bias_pct`: mínimo de `100 * Δbias² / ΔMSE` en esos pares, con `ROUND_FLOOR`.
- `outside_mask_pct`.

### Frases nuevas en el YAML

```yaml
bias_floor:
  fragment: >-
    The noisy input has an intensity bias of \(${noisy}\), the Rician floor for this ROI, which accounts for ${noisy_pct}\% of its MSE-ROI. Patch2Self (\(${p2s}\)) and MP-PCA (\(${mp}\)) stay near that floor, MD-S2S lies above it (\(${mds}\)), and supervised DRCNet, trained on clean targets, is near zero (\(${sup}\)).
bias_runs:
  fragment: >-
    In the twelve runs of Table~\ref{tab:seed_replicates}, squared bias accounts for ${lo}--${hi}\% of MSE-ROI. DRCNet at training seed 91021 stays at the floor under both sampling modes, and its four replicates exceed it by ${d_lo}--${d_hi}. Restormer exceeds it in ${r_n} of six runs, most of all in the RGS run at seed 91041 (\(${worst}\), ${worst_pct}\% of its MSE-ROI).
bias_pairs:
  fragment: >-
    In the ${lost} pairs where RGS has the higher MSE-ROI, the difference in squared bias is at least ${pct}\% of the MSE-ROI difference; RGS has the lower error variance in ${var} of six pairs. This decomposition uses the clean phantom and is not a correction.
ssim_pairs:
  fragment: >-
    As an exploratory observation, RGS has higher SSIM-ROI than sequential sampling in ${crop} of six pairs, by ${lo}--${hi}. Averaged only over voxels inside the evaluation mask, it is higher in ${mask} of six pairs: for Restormer at seed 91041 the crop-level gain comes from background. This comparison was not planned in advance, and no \(p\)-value is reported.
ssim_crop_share:
  fragment: >-
    About ${out}\% of the voxels in that crop lie outside the mask, so small SSIM-ROI differences can reflect background.
discussion_bias:
  fragment: >-
    The approach does not correct Rician magnitude bias: all six Hybrid RGS seed runs keep a positive intensity bias (\(${lo}\) to \(${hi}\)). The floor is consistent with training against noisy targets, whose conditional mean contains it; the excess above the floor has no identified cause.
```

## 6. Unit tests

En `tests/test_tier0b_gates.py`:

- **Paso 1, `test_ssim_split_matches_published_crop`:** `ssim_crop` igual a `ssim_cropped` y a la media ponderada de las dos zonas, tolerancia 1e-9. Fija recorte, borde y clip.
- **Paso 1, `test_ssim_split_locates_the_error`:** con ruido solo en el fondo, dentro supera a fuera; con ruido solo dentro, al revés.
- **Paso 1, `test_ssim_split_rejects_other_layouts`:** `ValueError` con ejes `(Z, V, X, Y)`.
- **Paso 1, `test_ssimsplit_stage_flags_a_wrong_array`:** un SSIM publicado movido 1e-3 da FAIL solo en esa fila.
- **Paso 2, `test_versioned_ssim_split`** (regresión, hoy no existe el JSON): 12 corridas; victorias 6 en el recorte y 5 en la máscara; el único par perdido es Restormer 91041; ganancias de la sección 2 con tolerancia 1e-4.

En `tests/test_paper_claims.py`:

- **Paso 3, `test_run_operations`:** datos sintéticos; comprueba signo, dirección de cada métrica y redondeo hacia abajo (93.7 da 93).
- **Paso 3, `test_run_report_rejects_bad_input`:** `ValueError` si falta una corrida, cambia la ROI o difiere el SSIM.
- **Paso 3, `test_run_facts`:** 15, 68, 0.0082, 0.0170, `five`, `three`, 93 y 61 con los datos versionados.
- **Paso 4, `test_ssim_wins_state_both_scopes`** (regresión).
- **Paso 4, `test_bias_text_separates_floor_and_excess`** (regresión): Métodos define piso y exceso; la frase vieja de L848 ya no está.
- **Paso 5, `test_every_claim_is_in_tex`:** ya existe y cubre las 6 frases nuevas.
- **Paso 6, `test_pdf_is_current`:** añadir `0.0653` y `0.0233`.

En `tests/test_seed_replicates.py`:

- **Paso 4, `test_seed_table_matches_reports`** (regresión): las 6 filas completas coinciden con el CSV y los dos JSON.

En `tests/test_thesis_ledger.py`:

- **Paso 7, `test_1c_links_its_reports`:** si 1c está en `[x]`, enlaza los dos JSON y su "Qué" menciona la máscara.

```python
def _two_slabs():
    """The ROI bounding box is the full volume; the middle slab is background."""
    rng = np.random.default_rng(0)
    roi = np.ones((30, 16, 16), bool)
    roi[10:20] = False
    gt = rng.uniform(0.3, 1.0, (30, 16, 16, 6)) * roi[..., None]
    return gt, roi, rng.uniform(0.0, 0.2, gt.shape)


def test_ssim_split_matches_published_crop():
    gt, roi, noise = _two_slabs()
    arm = gt + noise  # some values exceed 1.0, so clip matters
    got = ssim_mask_split(arm, gt, roi)
    want = ssim_cropped(gt, np.clip(arm, 0.0, 1.0), roi)
    n_in, n_out = got["n_in_mask"], got["n_out_mask"]
    mixed = (n_in * got["ssim_in_mask"] + n_out * got["ssim_out_mask"]) / (n_in + n_out)
    assert got["ssim_crop"] == pytest.approx(want, abs=1e-9)
    assert mixed == pytest.approx(want, abs=1e-9)


def test_ssim_wins_state_both_scopes():
    hits = [
        p for p in TEX.read_text().split("\n\n")
        if "SSIM-ROI" in p and "of six pairs, by" in p
    ]
    assert len(hits) == 1
    for phrase in ("exploratory", "inside the evaluation mask", "five of six pairs"):
        assert phrase in hits[0]
```

## 7. Riesgos y tech debt

- **Ventana de SSIM en el borde.** Un vóxel dentro de la máscara a menos de 3 vóxeles del borde incluye fondo. En el código: `# TODO: tech debt — in-mask SSIM keeps windows that straddle the mask edge`.
- **Piso medido con un solo ruido y un solo σ.** El TODO ya existe; el texto lo limita a "this ROI".
- **GPU de entrenamiento.** La semilla 91021 usó T4 y las réplicas L4. El exceso de las réplicas de DRCNet puede deberse a eso; la Discusión ya declara el cambio.
- **Tabla más ancha:** usar `\resizebox` como las demás y revisarla como imagen.
- **Guardas léxicas:** no detectan una generalización escrita de otra forma. Se relee el texto completo de las secciones cambiadas.

## 8. Validación

Desde `DWMRI/`:

```bash
uv run python -m paper_eval.tier0b_gates --stage ssimsplit --root . --out tmp/tier0b
cp tmp/tier0b/ssim_mask_split.json experiments/tier0b_results/ssim_mask_split.json
cp tmp/tier0b/gates/ssimsplit.json experiments/tier0b_results/gates/ssimsplit.json
uv run ruff check src tests && uv run ruff format --check src tests
uv run python -m paper_eval.paper_tables --check
(cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error Sepulveda_dwmri_restormer.tex)
rg -n "undefined|multiply defined" paper/Sepulveda_dwmri_restormer.log
uv run pytest
```

La medición de hoy tardó unos 4 minutos en CPU con 14 arrays; la etapa usa 12.

Criterios de aceptación:

- `ssimsplit: PASS=12 WARN=0 FAIL=0`, con SSIM recalculado a menos de 5e-5 del publicado.
- `ruff`, `paper_tables --check` y `pytest` sin fallos.
- El `rg` sobre el log no devuelve líneas.
- Páginas de Métodos, réplicas de semilla y Discusión revisadas como imagen.

## 9. Cierre

En la bitácora:

- Marcar 1c con `[x]`, corregir su "Qué" (6 de 6 en el recorte, 5 de 6 en la máscara) y enlazar los dos JSON y este plan.
- Evaluación 4: añadir el hallazgo de SSIM-ROI y el papel del sesgo en los 3 pares perdidos.
- Anotar como pendiente el SSIM dentro de la máscara de Restormer-2D y Restormer-large: su margen sobre Restormer3D es de 0.001 o menos.
- Actualizar snapshot, páginas del PDF, siguiente batch (1d), fila del plan y Changelog. Copiar el plan a `.cursor/plans/`.

No requiere Lightning. El commit y el push esperan tu aprobación.
