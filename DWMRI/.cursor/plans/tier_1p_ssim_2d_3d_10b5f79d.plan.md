---
name: Tier 1p SSIM 2D/3D
overview: "Versionar el SSIM dentro de la máscara de las 6 filas de tab:3d_vs_2d y aplicar la regla fijada en la bitácora: Restormer-2D no gana dentro de la máscara, así que su ventaja en SSIM-ROI sale del abstract y de la Discusión, y Resultados reporta las dos cifras. Todo en CPU local."
todos:
  - id: ssim-stage
    content: "Paso 1: añadir architectures (DIMENSIONS) a build_ssimsplit sin medir dos veces las filas compartidas. Test: test_ssimsplit_stage_flags_a_wrong_array (ampliado)"
    status: completed
  - id: ssim-report
    content: "Paso 2: correr la etapa y versionar ssim_mask_split.json y gates/ssimsplit.json; runs no cambia. Test: test_versioned_architecture_split"
    status: completed
  - id: readers
    content: "Paso 3: with_in_mask y columna en paper_tables.py; filas nuevas y run_gap en paper_claims.py. Tests: test_with_in_mask_rejects_bad_input, test_in_mask_bold, test_run_gap"
    status: completed
  - id: text-guards
    content: "Paso 4: escribir las guardas y confirmar que fallan con el .tex actual. Tests: test_ssim_text_follows_the_rule, test_architecture_ssim_states_both_scopes"
    status: completed
  - id: manuscript
    content: "Paso 5: frases en YAML y .tex, encabezado y caption de tab:3d_vs_2d, paper_tables --write. Tests: test_every_claim_is_in_tex, test_tex_tables_match_sources, test_printed_cells"
    status: completed
  - id: pdf
    content: "Paso 6: recompilar el PDF y revisar como imagen las páginas cambiadas. Test: test_pdf_is_current"
    status: completed
  - id: validate-ledger
    content: "Paso 7: ruff, paper_tables --check, pytest completo y checkpoint de la bitácora. Test: test_1p_links_its_report"
    status: in_progress
isProject: false
---

# Tier 1p: SSIM dentro de la máscara, 2D contra 3D

## 1. Objetivo y alcance

Cierra **Tier 1p** de la [bitácora](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/experiments/tesis_cierre_progreso.md).

Entra:

- Las 6 filas de `tab:3d_vs_2d` en `ssim_mask_split.json`.
- Una columna de SSIM dentro de la máscara en esa tabla.
- Frases de SSIM-ROI de Restormer-2D y Restormer-large en abstract, Métodos, Resultados, Discusión y Conclusión.
- PDF recompilado y bitácora.

Queda fuera:

- **Réplicas de semilla de los modelos 2D y large.** Requieren GPU. El texto ya dice que esas filas son de una semilla.
- **SSIM dentro de la máscara en `tab:objective_controlled_ablation`.** Hybrid contra secuencial ya está medido (gana en los dos recortes con la semilla 91021). Contra Spatial-Only el margen es 0.0324, unas diez veces la ganancia que se invirtió en 1c.

## 2. Diagnóstico

Medido hoy en modo solo lectura, con la regla ya escrita en la bitácora. El recorte reproduce el valor publicado con diferencia de 3e-8 o menos en las 6 filas.

SSIM-ROI, recorte / dentro de la máscara / fuera:

- DRCNet3D: 0.4861 / 0.9180 / 0.1179
- Plain-CNN-2D: 0.4762 / 0.8913 / 0.1223
- Res-CNN-2D: 0.4834 / 0.9092 / 0.1203
- Restormer-2D: **0.4914** / 0.9237 / 0.1228
- Restormer3D: 0.4904 / 0.9239 / 0.1207
- Restormer3D (large): 0.4908 / **0.9287** / 0.1174

Qué implica:

- **Restormer-2D no gana dentro de la máscara** (diferencia de -0.0002, prácticamente un empate). Su margen de +0.0010 en el recorte viene del fondo. Se activa la regla.
- **El modelo grande es el mejor de los seis dentro de la máscara.** Su margen sobre Restormer3D es 0.0048, menor que el rango de 0.0080 de ese baseline entre sus 3 semillas. Es descriptivo.

Frases afectadas en [el .tex](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/paper/Sepulveda_dwmri_restormer.tex):

- L35, abstract: "Restormer-2D improves PSNR-ROI and SSIM-ROI" y "without the best SSIM-ROI or MD-MAE".
- L545, Resultados: "0.4914 SSIM-ROI" sin la segunda cifra y "best image-domain scores".
- L547, Resultados: "without achieving the best SSIM-ROI or MD-MAE".
- L851, Discusión: "leads in PSNR-ROI and SSIM-ROI" y "neither SSIM-ROI nor MD-MAE is best".
- L858, Conclusión: "improves ROI image fidelity".

## 3. Decisiones

Resueltas:

- **Se aplica la regla a Restormer-2D** tal como está escrita.
- **El modelo grande recibe el mismo trato.** La regla no lo cubría, así que esta decisión es posterior a la medición: SSIM-ROI sale de sus frases del abstract y la Discusión, y Resultados da las dos cifras. No se convierte en una ventaja nueva en el abstract.
- **La Conclusión también cambia.** "ROI image fidelity" incluye SSIM; pasa a "PSNR-ROI".
- **Mismo JSON, clave nueva `architectures`.** `runs` conserva sus 12 corridas, porque `load_run_report` y `test_versioned_ssim_split` exigen ese número.
- **Columna en la tabla, no solo prosa.** Sin ella, la negrita de 0.4914 seguiría sugiriendo la ventaja.
- **No se dice que Restormer3D gana.** Una diferencia de 0.0002 con una semilla no lo sostiene.

Diferida:

- Réplicas de semilla para 2D y large (Tier 2, con la estadística formal).

## 4. Pasos

1. **Etapa `ssimsplit`** en `src/paper_eval/tier0b_gates.py`: añadir `architectures` desde `DIMENSIONS` y no medir dos veces las 2 filas compartidas. Hecho: 16 checks, uno por fila.
2. **Correr y versionar** el JSON y su compuerta. Hecho: PASS=16, FAIL=0, y las 12 corridas de `runs` no cambian en el diff.
3. **Lectores** en `paper_tables.py` (`with_in_mask`, columna nueva) y `paper_claims.py` (filas nuevas y `run_gap`). Hecho: reproducen la sección 2.
4. **Guardas de texto**, escritas antes de tocar el `.tex`. Hecho: fallan con el texto actual.
5. **Manuscrito:** YAML, frases, encabezado y caption de `tab:3d_vs_2d`; luego `paper_tables --write`. Hecho: pasan las guardas del paso 4.
6. **PDF:** recompilar y revisar como imagen el abstract, Métodos, la tabla, Discusión y Conclusión.
7. **Validación y bitácora:** secciones 8 y 9.

## 5. Código crítico

### `tier0b_gates.py`

```python
from paper_eval.paper_tables import DIMENSIONS  # rows of tab:3d_vs_2d

# inside build_ssimsplit
measured: Dict[str, dict] = {}

def measure(row_id: str) -> dict:
    if row_id in measured:  # two architecture rows are also seed runs
        return measured[row_id]
    ...  # current body, unchanged
    measured[row_id] = {"id": row_id, "ssim_roi": want["ssim_roi"], ...}
    return measured[row_id]

runs = [...]  # unchanged, 12 rows
architectures = [{"model": name, **measure(row_id)} for row_id, name, _ in DIMENSIONS]
report = {..., "runs": runs, "architectures": architectures}
```

`_table_rows` ya contiene las 6 filas con sigma 0.10, así que `published_metrics` no cambia. No escribir `91021` como literal (`test_no_duplicated_constants`).

### `paper_tables.py`

`SSIM_REPORT` se mueve aquí y `paper_claims.py` lo importa; al revés habría un import circular.

```python
FORMATS["ssim_in_mask"] = (4, 1)   # add inside the literal
MAXIMIZE = {"psnr", "psnr_roi", "ssim", "ssim_roi", "ssim_in_mask"}


def with_in_mask(table, path=SSIM_REPORT):
    """Copy of the table with in-mask SSIM on the rows of tab:3d_vs_2d."""
    doc = json.loads(path.read_text(encoding="utf-8"), parse_float=str)
    split = {row["id"]: row for row in doc["architectures"]}
    if split.keys() != {key for key, *_ in DIMENSIONS}:
        raise ValueError(f"architecture_ids_mismatch {sorted(split)}")
    merged = dict(table)
    for row_id, row in split.items():
        source = table[row_id]
        if float(row["ssim_roi"]) != float(source["ssim_roi"]):
            raise ValueError(f"architecture_ssim_mismatch {row_id}")
        if doc["roi_voxels"] != int(source["roi_voxels"]):
            raise ValueError(f"architecture_roi_mismatch {row_id}")
        merged[row_id] = {**source, "ssim_in_mask": row["ssim_in_mask"]}
    return merged
```

`dimensionality_rows` empieza con `table = with_in_mask(table)` y pone `"ssim_in_mask"` justo después de `"ssim_roi"`. `load_table` no cambia.

### `paper_claims.py`

```python
# end of load_run_report, after the 12 runs are validated
arms = with_in_mask(table, ssim)
for row_id, *_ in DIMENSIONS:
    inside = Decimal(arms[row_id]["ssim_in_mask"])
    row = rows.setdefault(row_id, {"id": row_id, "ssim_in_mask": inside})
    if row["ssim_in_mask"] != inside:
        raise ValueError(f"architecture_run_mismatch {row_id}")
```

Las 4 filas nuevas no llevan `sampling`, así que `_seed_runs` y `run_pairs` las ignoran y siguen viendo 12 corridas y 6 pares.

```python
# in _resolve_run; add "run_gap" to RUN_OPS
if operation == "run_gap":  # unsigned: the prose states the direction
    if len(ids) < 2:
        raise ValueError("run_gap_needs_two_rows")
    values = [rows[row_id][metric] for row_id in ids]
    return _format_run(metric, max(values) - min(values))
```

### Frases (`experiments/paper_claims_v2.yaml` y `.tex`)

- **Abstract, 2D:** "At the primary seed, Restormer-2D improves PSNR-ROI over baseline Restormer3D, but does not improve FA-MAE."
- **Abstract, large:** "...at about \(4.6\times\) the inference cost, without the best MD-MAE in the architecture comparison."
- **Métodos, tras el aviso del 61 %:** "Where stated, we also average the same SSIM map only over voxels inside the mask."
- **Resultados, 2D:** "Restormer-2D reaches 27.00~dB PSNR-ROI, compared with 25.67~dB for baseline Restormer3D." El resto sigue igual, y el cierre pasa a "has the highest PSNR-ROI in this table".
- **Resultados, SSIM (nueva):** "SSIM-ROI does not separate these two models. On the published crop Restormer-2D is higher (0.4914 versus 0.4904), but averaged only over voxels inside the evaluation mask it is not (0.9237 versus 0.9239), so the crop-level margin comes from background."
- **Resultados, large:** quitar "SSIM-ROI or" y añadir: "Inside the mask it has the highest SSIM in this table (0.9287), but its 0.0048 margin over baseline Restormer3D is smaller than that baseline's 0.0080 range across three seeds."
- **Discusión, 2D:** "Restormer-2D leads in PSNR-ROI at \(K=16\), whereas baseline Restormer3D has lower FA-MAE."
- **Discusión, large:** "Large Restormer3D recovers part of the baseline's PSNR-ROI deficit at \(4.6\times\) the inference time, but its MD-MAE is not the best in the dimensionality table."
- **Conclusión:** "At the primary seed, Restormer-2D improves PSNR-ROI at \(K=16\) without improving FA-MAE".

Las frases sin números entran al YAML con `values: {}`, como `discussion_p2s`.

En `tab:3d_vs_2d`, el encabezado y las columnas (`llcccccc` a `llccccccc`) están fuera del bloque AUTO y se editan a mano. El caption añade: "SSIM in mask averages the SSIM map only over voxels inside the evaluation mask."

## 6. Unit tests

En `tests/test_tier0b_gates.py`:

- **Paso 1, `test_ssimsplit_stage_flags_a_wrong_array`** (se amplía): añadir al fixture las filas de `DIMENSIONS`. Espera 1 FAIL, 15 PASS, 12 `runs`, 6 `architectures` y ningún id repetido en los checks.
- **Paso 2, `test_versioned_architecture_split`** (regresión, hoy falta la clave): 6 filas iguales al CSV y los valores de la sección 2, tolerancia 1e-4.

En `tests/test_paper_tables.py`:

- **Paso 3, `test_with_in_mask_rejects_bad_input`:** `ValueError` si falta una fila, difiere el SSIM o cambia la ROI. Comprueba que la tabla original no se modifica.
- **Paso 3, `test_in_mask_bold`:** la negrita del recorte es de Restormer-2D y la de la máscara, del modelo grande.
- **Paso 5, `test_printed_cells`** (se actualiza): `\textbf{27.00} & \textbf{0.4914} & 0.9237 & 0.0351`.
- **Paso 5, `test_tex_tables_match_sources`:** ya existe y cubre la columna.

En `tests/test_paper_claims.py`:

- **Paso 3, `test_run_gap`:** 0.0002, 0.0048 y 0.0080 con datos versionados; `ValueError` con un solo id; siguen siendo 12 corridas y 6 pares.
- **Paso 4, `test_ssim_text_follows_the_rule`** (regresión).
- **Paso 4, `test_architecture_ssim_states_both_scopes`** (regresión).
- **Paso 5, `test_every_claim_is_in_tex`:** ya existe y cubre las frases nuevas.
- **Paso 6, `test_pdf_is_current`:** añadir `0.9237` y `0.9287`.

En `tests/test_thesis_ledger.py`:

- **Paso 7, `test_1p_links_its_report`:** si 1p está en `[x]`, enlaza el JSON y su plan, y los dos existen.

```python
MEASURED_IN_MASK = {  # read-only run of 2026-12-31
    "drcnet_rgs_k16_s010": 0.9180,
    "plain_cnn_2d_k16": 0.8913,
    "res_cnn_2d_k16": 0.9092,
    "restormer_2d_k16": 0.9237,
    "restormer_rgs_k16_s010": 0.9239,
    "restormer3d_large_k16": 0.9287,
}


def test_ssim_text_follows_the_rule():
    """Rule fixed before measuring: no in-mask win, no SSIM-ROI claim up front."""
    rows = with_in_mask(load_table())
    slice_wise, volumetric = (
        Decimal(rows[key]["ssim_in_mask"])
        for key in ("restormer_2d_k16", "restormer_rgs_k16_s010")
    )
    assert slice_wise <= volumetric
    tex = TEX.read_text()
    abstract = tex.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
    closing = tex.split(r"\section{Discussion}", 1)[1]
    assert "SSIM-ROI" not in abstract
    assert "SSIM-ROI" not in closing
    assert "ROI image fidelity" not in closing


def test_architecture_ssim_states_both_scopes():
    body = _section_body(
        TEX.read_text(),
        r"\subsection{Backbone Capacity and Spatial Dimensionality}",
    )
    assert "best image-domain scores" not in body
    hits = [p for p in body.split("\n\n") if "0.4914 versus 0.4904" in p]
    assert len(hits) == 1
    for phrase in ("0.9237 versus 0.9239", "inside the evaluation mask", "background"):
        assert phrase in hits[0]
```

## 7. Riesgos y tech debt

- **Ventana de SSIM en el borde de la máscara.** Incluye algo de fondo, y la diferencia de 0.0002 es menor que lo que ese borde podría mover. Por eso el texto dice que SSIM no separa a los modelos. El `# TODO: tech debt` ya existe en `SSIM_SPLIT_DEFINITION`.
- **Una sola semilla en 2D y large.** Ya declarado en la sección y en el caption.
- **La guarda es estricta.** Prohíbe cualquier "SSIM-ROI" en abstract, Discusión y Conclusión. Si 1h lo necesita, tendrá que cambiarla de forma explícita.
- **Tabla más ancha.** Ya usa `\resizebox`; se revisa la legibilidad como imagen.

## 8. Validación

Desde `DWMRI/`:

```bash
uv run python -m paper_eval.tier0b_gates --stage ssimsplit --root . --out tmp/tier0b
cp tmp/tier0b/ssim_mask_split.json experiments/tier0b_results/ssim_mask_split.json
cp tmp/tier0b/gates/ssimsplit.json experiments/tier0b_results/gates/ssimsplit.json
git diff --stat experiments/tier0b_results
uv run python -m paper_eval.paper_tables --write
uv run python -m paper_eval.paper_tables --check
uv run ruff check src tests && uv run ruff format --check src tests
(cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error Sepulveda_dwmri_restormer.tex)
rg -n "undefined|multiply defined" paper/Sepulveda_dwmri_restormer.log
uv run pytest
```

La etapa mide 16 arrays. Hoy 6 arrays tardaron 110 s en esta máquina, así que serán unos 5 minutos de CPU.

Criterios de aceptación:

- `ssimsplit: PASS=16 WARN=0 FAIL=0`.
- Las 12 filas de `runs` quedan iguales.
- `ruff`, `paper_tables --check` y `pytest` sin fallos; el `rg` sobre el log no devuelve líneas.

## 9. Cierre

En la bitácora:

- Marcar 1p con `[x]`, con el resultado, el JSON y este plan (copiado a `.cursor/plans/`).
- Evaluación 4: añadir que el margen de Restormer-2D viene del fondo y que el modelo grande lidera dentro de la máscara. Anotar que el trato del modelo grande se decidió después de medir.
- Actualizar snapshot, páginas del PDF, Registro de planes y Changelog. Siguiente batch: 1d.

No requiere Lightning. El commit y el push esperan tu aprobación; incluirían los cambios sin commitear que ya hay en la bitácora y en `tests/test_thesis_ledger.py`, de cuando se añadió 1p.
