---
name: Tier 1a frases semillas
overview: Corregir en el manuscrito las frases que las tres semillas de entrenamiento no sostienen (ventaja sobre Patch2Self, elección de K y comparaciones de una sola semilla), atarlas a los datos con tests y regenerar el PDF para el asesor. Todo en local, sin GPU.
todos:
  - id: seed-ops
    content: "Paso 1: load_seed_runs y operaciones por semilla en paper_claims.py. Tests: test_seed_operations, test_seed_runs_reject_bad_input, test_seed_facts"
    status: completed
  - id: text-guards
    content: "Paso 2: escribir las guardas de texto y confirmar que fallan con el .tex actual. Tests: test_patch2self_wins_name_the_seeds, test_general_claims_are_gone, test_single_seed_captions, test_single_seed_sections_say_so"
    status: completed
  - id: p2s-claims
    content: "Paso 3: reescribir las frases sobre Patch2Self en abstract, resultados, discusión y conclusión (YAML y .tex). Tests: test_seed_rankings, test_patch2self_wins_name_the_seeds, test_every_claim_is_in_tex"
    status: completed
  - id: k-claims
    content: "Paso 4: quitar las afirmaciones de K óptimo y conservar K=16 como punto de operación común. Tests: test_general_claims_are_gone, test_every_claim_is_in_tex"
    status: completed
  - id: single-seed
    content: "Paso 5: advertencias de una semilla en 2D/3D, ruido, FiLM, supervisados y 9 captions. Tests: test_single_seed_captions, test_single_seed_sections_say_so, test_seed_table_matches_csv"
    status: completed
  - id: pdf
    content: "Paso 6: recompilar el PDF en paper/ y revisar las páginas cambiadas. Test: test_pdf_is_current"
    status: completed
  - id: validate-ledger
    content: "Paso 7: ruff, paper_tables --check, pytest completo y checkpoint de la bitácora. Test: test_pdf_waits_for_1a"
    status: in_progress
isProject: false
---

# Tier 1a: frases que las semillas no sostienen

## 1. Objetivo y alcance

Cierra **Tier 1a** de la [bitácora](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/experiments/tesis_cierre_progreso.md): ninguna frase generaliza la ventaja sobre Patch2Self, las comparaciones de una semilla lo dicen y el PDF compila.

Entra:

- Texto y captions del [manuscrito](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/paper/Sepulveda_dwmri_restormer.tex).
- Frases auditables en [paper_claims_v2.yaml](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/experiments/paper_claims_v2.yaml) y su generador, [paper_claims.py](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/src/paper_eval/paper_claims.py).
- PDF regenerado y bitácora.

Queda fuera:

- Sesgo de intensidad y SSIM-ROI exploratorio: son 1b y 1c.
- Corridas nuevas de `K` o `mask_p`: son 1j a 1o.
- Valores de tablas y figuras: no cambian.

## 2. Diagnóstico

Datos: `seed_replicates.csv`, `seed_registry.jsonl` y `dbrain_v2_table.csv`, en `experiments/tier0b_results/`. Todo a K=16 y σ=0.10.

- **DRCNet RGS:** 26.16 / 25.15 / 24.69 dB. Supera a Patch2Self (25.51) en 1 de 3 semillas. Rango entre semillas: 1.47 dB.
- **Restormer RGS:** 25.67 / 25.54 / 22.05 dB. Lo supera en 2 de 3, una de ellas por 0.03 dB. Rango: 3.62 dB.
- **MD-S2S (26.34 dB):** ningún brazo lo alcanza en ninguna semilla.
- **FA-MAE:** ambos brazos quedan por debajo de Patch2Self (0.0602) en las 3 semillas. Esta ventaja sí se sostiene.
- **Barrido de `K`:** abarca 1.57 dB en DRCNet y 0.67 dB en Restormer, con una semilla por valor. No permite elegir un `K` óptimo.

Frases afectadas en el `.tex`:

- **Ventaja sobre Patch2Self sin mencionar semillas:** L35 (abstract), L584, L707, L839 y L844.
- **`K` óptimo:** L35, L464, L466, L527, L703, L709, L835 y L837.
- **Una sola semilla sin advertencia:** secciones 2D/3D, ruido y FiLM, filas supervisadas (L711) y 9 captions.

**Hallazgo adicional:** `paper/Sepulveda_dwmri_restormer.pdf` es del 28 de diciembre, tiene 46 páginas y no contiene las réplicas de semilla. El PDF de 51 páginas que cita la bitácora no está en el repo. El archivo actual no se debe enviar.

## 3. Decisiones

Resueltas:

- **Resultado principal como rango y conteo de semillas**, no como media. Con n=3 y un valor de 22.05 dB, la media oculta lo que pasa.
- **Incluir la ventaja en FA-MAE sobre Patch2Self**, también en el abstract. Ya se comparaba en el paper y se sostiene 3 de 3. El texto aclara que el FA-MAE de Patch2Self es peor que el del input ruidoso.
- **K=16 se conserva como punto de operación común**, sin llamarlo óptimo.
- **Las tablas siguen con la semilla 91021.** Las otras dos están en `tab:seed_replicates`.
- **Declarar que el rango entre semillas incluye un cambio de GPU de entrenamiento:** T4 en 91021, L4 en las réplicas.

Diferidas:

- Elección final de `K`: 1o, con la regla de ganar en las 3 semillas.
- Variación por realización de ruido: todas las corridas usan el ruido 91021. Se declara como límite.

## 4. Pasos

1. **Operaciones por semilla en `paper_claims.py`.** Añadir `load_seed_runs` y las operaciones `seed_min`, `seed_max`, `seed_spread`, `seed_wins` y `sweep_spread`. Hecho: reproducen los números de la sección 2.
2. **Guardas de texto en `tests/test_paper_claims.py`.** Escribirlas antes de editar el `.tex`. Hecho: fallan con el texto actual.
3. **Patch2Self.** Reescribir `abstract_primary`, `objective_intro`, `noise_low`, `main_drcnet` y `conclusion_primary`; añadir `seed_main` y `discussion_p2s`. Hecho: pasa la guarda de Patch2Self.
4. **Elección de `K`.** Reescribir `k_tradeoff` y `main_k`; eliminar `abstract_rest`; corregir L464, L527, L709, L835 y L837. Hecho: ninguna frase afirma un `K` óptimo.
5. **Comparaciones de una semilla.** Añadir `dimensionality_seeds`, `noise_seeds` y `film_seeds`; matizar L711, L841 y `conclusion_noise`; añadir la semilla a 9 captions. Hecho: pasan las guardas de secciones y captions.
6. **PDF.** Recompilar en `paper/` y revisar las páginas cambiadas. Hecho: sin referencias indefinidas y con el texto nuevo.
7. **Validación y bitácora.** Ver secciones 8 y 9.

## 5. Código crítico

### `paper_claims.py`

No importar `tier0b_table` ni `tier0b_gates`: cargan torch, y este módulo se importa al recolectar los tests.

```python
PRIMARY_SEED = "91021"  # training seed of every row in dbrain_v2_table.csv
COUNT_WORDS = ("zero", "one", "two", "three")


def load_seed_runs(table, seeds_csv=SEED_CSV, registry=SEED_REGISTRY):
    """K=16 RGS metrics per backbone, one value per training seed."""
    entries = {}
    for line in registry.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            entries[entry["job_id"]] = entry  # last line wins
    runs = {name: {"psnr_roi": [], "fa_mae": []} for name in BACKBONES}
    with seeds_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            name, seed = row["backbone"], row["seed"]
            row_id = rgs_id(name, 16)
            ref = table[row_id]
            if seed == PRIMARY_SEED:
                fa = ref["fa_mae"]
            else:
                entry = entries[f"{row_id}_seed{seed}"]
                dti = entry["dti_metrics"]
                if (
                    entry["status"] != "success"
                    or dti["dti_protocol_version"] != int(ref["dti_protocol_version"])
                    or dti["dti_roi_voxels"] != int(ref["roi_voxels"])
                    or entry["train_config"]["noise_seed"] != int(ref["noise_seed"])
                ):
                    raise ValueError(f"seed_run_invalid {row_id} {seed}")
                fa = dti["fa_mae"]
            runs[name]["psnr_roi"].append(Decimal(row["rgs_psnr_roi"]))
            runs[name]["fa_mae"].append(Decimal(str(fa)))
    if any(len(v) != 3 for metrics in runs.values() for v in metrics.values()):
        raise ValueError("replicates_need_three_seeds")
    return runs
```

Ramas nuevas en `_resolve`, que recibe `seeds`:

```python
elif operation in {"seed_min", "seed_max", "seed_spread"}:
    (name,) = ids
    lo, hi = min(seeds[name][metric]), max(seeds[name][metric])
    value = {"seed_min": lo, "seed_max": hi, "seed_spread": hi - lo}[operation]
elif operation == "seed_wins":  # unrounded; direction depends on the metric
    name, baseline = ids
    ref = Decimal(table[baseline][metric])
    wins = sum(
        run > ref if metric in MAXIMIZE else run < ref for run in seeds[name][metric]
    )
    return COUNT_WORDS[wins]
elif operation == "sweep_spread":
    (name,) = ids
    sweep = [Decimal(table[rgs_id(name, k)][metric]) for k in KS]
    value = max(sweep) - min(sweep)
```

### Frases clave en el YAML

Cada fragmento va en una sola línea del `.tex` y aparece una sola vez. Un `$` literal de LaTeX se escribe `$$`.

```yaml
abstract_primary:
  fragment: >-
    At \(\sigma=0.10\), DRCNet-Hybrid-RGS spans ${d_lo}--${d_hi}~dB PSNR-ROI over three training seeds and exceeds Patch2Self (${p2s}~dB) in ${d_win} of them; Restormer-Hybrid-RGS spans ${r_lo}--${r_hi}~dB and exceeds it in ${r_win}. Neither reaches MD-S2S (${mds}~dB) in any seed.
seed_main:
  fragment: >-
    Across three training seeds, DRCNet exceeds Patch2Self in PSNR-ROI in ${d_win} and Restormer in ${r_win}, so these runs do not support a general PSNR-ROI advantage. FA-MAE is lower than Patch2Self's in ${d_fa} of three DRCNet seeds and ${r_fa} of three Restormer seeds.
k_tradeoff: # keeps the current timing sentence first
  fragment: >-
    We keep \(K=16\) as the shared operating point. At the primary seed it gives the lowest FA-MAE for both backbones and the highest DRCNet PSNR-ROI, whereas Restormer peaks at \(K=${r_k}\), ${r_gain}~dB higher. The sweep has one training seed per \(K\). At \(K=16\), PSNR-ROI varies by ${d_seed}~dB across DRCNet seeds, against ${d_sweep}~dB over its whole sweep; for Restormer the values are ${r_seed} and ${r_sweep}~dB. The sweep therefore does not establish an optimal \(K\).
dimensionality_seeds:
  fragment: >-
    Each row of Table~\ref{tab:3d_vs_2d} is one training seed. The Restormer-2D and large Restormer3D margins over baseline Restormer3D (${g2} and ${gl}~dB) are smaller than that baseline's ${spread}~dB range across three seeds, so they are descriptive.
```

- `noise_seeds`: solo hay réplicas en σ=0.10, y el margen de 0.23 dB de Restormer sobre Patch2Self en σ=0.05 es menor que ese rango.
- `film_seeds`: la caída de 1.10 dB de DRCNet es menor que su rango de 1.47 dB.
- Captions con líneas base: "Hybrid RGS and supervised rows use training seed 91021". No atribuye esa semilla de entrenamiento a MD-S2S, que no está verificada.

## 6. Unit tests

En `tests/test_paper_claims.py`, salvo donde se indica.

- **Paso 1, `test_seed_operations`:** datos sintéticos `[3, 1, 2]`; espera mínimo 1, máximo 3, rango 2, y victorias con dirección correcta en PSNR-ROI y FA-MAE.
- **Paso 1, `test_seed_runs_reject_bad_input`:** `ValueError` con dos semillas o con una ROI distinta.
- **Paso 1, `test_seed_facts`:** datos versionados; rangos 1.47 y 3.62, barridos 1.57 y 0.67, a 2 decimales exactos.
- **Paso 3, `test_seed_rankings`:** PSNR-ROI contra Patch2Self 1 y 2 victorias; contra MD-S2S 0 y 0; FA-MAE contra Patch2Self 3 y 3; margen mínimo de Restormer 0.03 dB.
- **Paso 3, `test_patch2self_wins_name_the_seeds`:** regresión, hoy falla en 5 frases.
- **Paso 4, `test_general_claims_are_gone`:** regresión, hoy falla.
- **Paso 5, `test_single_seed_captions`:** 9 labels, hoy fallan los 9.
- **Paso 5, `test_single_seed_sections_say_so`:** secciones 2D/3D, ruido y FiLM; hoy fallan.
- **Paso 5, `test_seed_table_matches_csv`** en `tests/test_seed_replicates.py`: las 6 filas de `tab:seed_replicates` coinciden con el CSV.
- **Paso 6, `test_pdf_is_current`:** extrae el texto con `gs` y busca `91041`, `1.47` y `3.62`. Se omite si no hay `gs`. Hoy falla.
- **Paso 7, `test_pdf_waits_for_1a`:** ya existe en `tests/test_thesis_ledger.py`; al marcar 1a exige quitar el aviso del snapshot.

Los tests existentes `test_every_claim_is_in_tex` y `test_tex_tables_match_sources` cubren frases y tablas.

```python
WIN = re.compile(r"\b(above|exceed\w*|outperform\w*|higher|improv\w*|better)\b", re.I)
SINGLE_SEED_FLOATS = (
    "tab:main_comparison", "tab:objective_controlled_ablation",
    "tab:sampling_ablations", "tab:3d_vs_2d", "tab:sigma_sweep",
    "tab:film_ablation", "fig:k_sweep", "fig:accuracy_cost_pareto",
    "fig:sigma_robustness",
)
GENERAL_CLAIMS = (
    "above Patch2Self (",
    "both Hybrid RGS backbones outperform Patch2Self",
    "the DRCNet instance exceeds Patch2Self and approaches MD-S2S",
    "because it minimizes FA-MAE for both backbones",
    "the optimal subset size remains backbone dependent",
    "Subset size still matters and the best choice depends",
    "Restormer reaches its best PSNR-ROI at",
)


def sentences(tex):
    return re.split(r"(?<=\.)\s+(?=[A-Z\\])", re.sub(r"\s+", " ", tex))


def test_patch2self_wins_name_the_seeds():
    bare = [
        s for s in sentences(TEX.read_text())
        if "Patch2Self" in s and "PSNR-ROI" in s and WIN.search(s) and "seed" not in s
    ]
    assert bare == []


def test_general_claims_are_gone():
    tex = TEX.read_text()
    assert [claim for claim in GENERAL_CLAIMS if claim in tex] == []


@pytest.mark.parametrize("label", SINGLE_SEED_FLOATS)
def test_single_seed_captions(label):
    head = TEX.read_text().split(rf"\label{{{label}}}")[0]
    assert "training seed" in head[head.rindex(r"\caption{"):]
```

## 7. Riesgos y tech debt

- **La guarda de frases es léxica.** No detecta una generalización escrita con otras palabras. Se compensa releyendo abstract, resultados, discusión y conclusión. En el código: `# TODO: tech debt — lexical guard; paraphrased claims need a manual read`.
- **Texto de `gs`:** puede partir palabras, por eso el test busca números.
- **Abstract:** no debe quedar más largo que el actual. Los detalles van en resultados.
- **Cambios sin commit:** la bitácora y `test_thesis_ledger.py` ya tienen ediciones de la sesión anterior. Se conservan.

## 8. Validación

Desde `DWMRI/`:

```bash
uv run ruff check src tests && uv run ruff format --check src tests
uv run python -m paper_eval.paper_tables --check
(cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error Sepulveda_dwmri_restormer.tex)
rg -n "undefined|multiply defined" paper/Sepulveda_dwmri_restormer.log
uv run pytest
```

Criterios de aceptación:

- `ruff`, `paper_tables --check` y `pytest` pasan, con 0 fallos.
- El `rg` sobre el log no devuelve líneas.
- 0 frases con ventaja en PSNR-ROI sobre Patch2Self sin mencionar semillas.
- 9 de 9 captions declaran la semilla.
- Páginas cambiadas revisadas como imagen: abstract, tablas, discusión y conclusión.

## 9. Cierre

En la bitácora:

- Marcar 1a con `[x]` y quitar del snapshot "No se envía el PDF al asesor hasta cerrar Tier 1a".
- Meta inmediata: enviar el PDF al asesor; siguiente batch, 1b.
- Actualizar "Próximo paso" y el pendiente de revisión con el asesor.
- Registrar que el PDF versionado estaba atrasado y el número real de páginas.
- Añadir la fila del plan, copiar el plan a `.cursor/plans/` y añadir la línea del Changelog.

No requiere Lightning. El commit y el push esperan tu aprobación.
