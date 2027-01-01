---
name: Tier 1d manifest seguro
overview: Retirar de paper_manifest_final.yaml los 54 jobs que solo varían la inferencia (38 entrenarían, 16 escriben sobre las métricas de la fila principal), y añadir una regla en el validador y en pytest que impida que vuelvan. Todo local, sin GPU y sin tocar el manuscrito.
todos:
  - id: rule
    content: "Paso 1: crear paper_eval/manifest_rules.py y hacer que effective_settings lea el dataset del comando. Tests: test_rule_names_the_effect, test_rule_allows_training_differences, test_rule_reads_stanford; confirmar que test_final_manifest_has_no_inference_variants falla con 52"
    status: completed
  - id: prune-manifest
    content: "Paso 2: retirar los 54 jobs por bloques de texto, con comprobación de que los 94 restantes son idénticos. Tests: test_final_manifest_has_no_inference_variants, test_retired_recipes_are_gone"
    status: completed
  - id: protocol-validator
    content: "Paso 3: retired_recipes en el protocolo y las dos comprobaciones nuevas en validate_protocol_final.py. Tests: test_validator_accepts_manifest, test_validator_rejects_a_retired_job"
    status: completed
  - id: sweep-tools
    content: "Paso 4: borrar manifest_inference_sweeps.yaml y corregir benchmark_inference_grid.py (prefijo y carpeta por punto). Tests: test_grid_points_reach_the_profile, test_grid_rejects_unprefixed_override, test_paper_overrides_have_dataset_prefix"
    status: completed
  - id: checklist-tests
    content: "Paso 5: actualizar checklist, experiments/AGENTS.md y test_manifest_inference_jobs.py. Tests: test_checklist_jobs_exist, test_manifest_has_no_hybrid_inference_jobs"
    status: completed
  - id: validate-ledger
    content: "Paso 6: validador, ruff, pytest completo y checkpoint de la bitácora. Test: test_1d_links_its_plan"
    status: in_progress
isProject: false
---

# Tier 1d: retirar los jobs peligrosos del manifest

## 1. Objetivo y alcance

Cierra **Tier 1d** de la [bitácora](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/experiments/tesis_cierre_progreso.md). Hecho cuando un test impide que un barrido de inferencia entrene.

Entra:

- Retirar 54 jobs de `experiments/paper_manifest_final.yaml`: quedan 94 de 148.
- Una regla general en `src/paper_eval/manifest_rules.py`, usada por el validador y por pytest.
- Protocolo, validador y checklist coherentes con el retiro.
- Borrar `experiments/manifest_inference_sweeps.yaml` y corregir `src/paper_eval/benchmark_inference_grid.py`.
- Bitácora.

Queda fuera:

- **Promedios parciales de `N_c` y `N_p`.** Son 1e, 1f y 1g.
- **Duplicados exactos de la fila principal** (`k16`, `maskp_03`, `sigma_100`). Misma configuración de entrenamiento y de inferencia, y el validador los exige para sus barridos. No son variantes de inferencia.
- **`manifest_dual_regime.yaml`.** Sus 2 jobs supervisados usan `train.supervised=true` sin prefijo, así que entrenan sin supervisión. Corregir solo el prefijo no basta: `validate_supervised_settings` exige más ajustes. Se anota en la bitácora.
- **`build_pilot_vs_paper_params.py` y sus salidas.** Ya estaban desactualizados (21 jobs contra 148) y no alimentan el paper.
- **Manuscrito y PDF.** No cambian.

## 2. Diagnóstico

Medido hoy, en modo solo lectura:

- **36 barridos sin `--skip-train`:** 24 `n_context_sensitivity` y 12 `n_preds_sensitivity`. Ejemplo: `paper_manifest_final.yaml:2456-2493`.
- **2 jobs `architecture_parity`** (`:4388-4464`) tienen el mismo problema: entrenan la configuración principal y solo cambian a `N_p=10`.
- **Qué harían hoy.** En una carpeta nueva, el primero entrena desde cero. En la carpeta vieja, `ensure_training_dir` (`src/utils/run_paths.py:123`) los detiene con `CheckpointCollisionError`. En mayo retomaron pesos ya terminados (unos 0.05 s por época en D-Brain) y aun así ocuparon 40.1 h.
- **16 jobs con `--skip-train`** (`:4464-4944`) no entrenan, pero resuelven la misma carpeta de métricas que la fila principal. Ya pasó: `inference_time_ctx48_pred20` dejó un PSNR-ROI de 9.54 donde había 26.88 ([registro](/Users/francisco/Documents/TechJourney/TechJourney/DWMRI/experiments/pruebas_faltantes_todos_20260628.md), sección 3).
- **Nombres falsos:** los 4 `ncontext24_*` y los 2 `ctx24_pred12` corren con `N_c=16`.
- **El validador exige los 36 barridos** (`validate_protocol_final.py:125-156`).
- **Overrides sin efecto:** `reconstruct.n_preds=5` sin el prefijo `dbrain.` deja el perfil en 16×12. Afecta a `manifest_inference_sweeps.yaml` y a `benchmark_inference_grid.py`.

La regla propuesta, probada en memoria sobre el manifest actual:

- Marca 52 jobs en 1.4 s: 38 entrenan y 14 sobrescriben métricas.
- Los 2 retirados que no marca son los `ctx24_pred12`, copias exactas de la fila principal. Los cubre la lista de recetas retiradas.
- Después del recorte marca 0, y los 94 jobs restantes son idénticos a los de antes.

## 3. Decisiones

Resueltas:

- **Se retiran los 54 jobs** (elegido por ti). Coinciden exactamente con 6 recetas, así que se retira por receta y no por lista de ids.
- **La regla mira la configuración efectiva, no el nombre.** Dentro de un manifest, los jobs con el mismo entrenamiento y la misma carpeta de salida deben tener la misma inferencia. Así detecta también un barrido con otro nombre.
- **Una variante de inferencia sí es válida con su propio `--output-root`.** Es lo que ya hace `tier0b_batch` y lo que usará 1g.
- **La lista de recetas retiradas vive en el protocolo.** El validador y los tests la leen de ahí.
- **`driver.py` no cambia.** La regla corre en el validador, que es el paso previo documentado, y en pytest.

Consecuencia aceptada: el barrido de `N_c` en Stanford se queda sin reemplazo. No tiene referencia limpia, así que no daba una medida de calidad. Los números de mayo siguen en `tmp/paper_final_k16_out/registry.jsonl`, con el protocolo de evaluación viejo.

## 4. Pasos

**Paso 1. Regla.** Crear `src/paper_eval/manifest_rules.py`. En `tier0b_batch.py`, `effective_settings` pasa a leer el dataset del comando (default `dbrain`, igual que los runners). Hecho cuando: los tests de la regla pasan y `test_final_manifest_has_no_inference_variants` **falla** con 52 jobs.

**Paso 2. Recorte del manifest.** Ejecutar el script de un solo uso de la sección 5, que no se versiona. Hecho cuando: 94 jobs, 0 marcados y el diff solo tiene líneas borradas.

**Paso 3. Protocolo y validador.**

- `paper_protocol_final.yaml`: quitar las 6 recetas de `matrix.ablations`, quitar `n_context_sensitivity` y `n_preds_sensitivity` de `sweep_coverage`, y añadir `matrix.retired_recipes`.
- `validate_protocol_final.py`: borrar los dos bloques que exigen los barridos (`:125-156`) y la variable `nctx_values`; añadir las dos comprobaciones nuevas.
- Hecho cuando: el validador da `ok` con 94 jobs y `failed` si se reinserta uno retirado.

**Paso 4. Herramientas de barrido.**

- Borrar `experiments/manifest_inference_sweeps.yaml`.
- En `benchmark_inference_grid.py`, extraer `build_command`, poner el prefijo del dataset, dar a cada punto su propio `--output-root` y rechazar overrides sin prefijo.
- Hecho cuando: la configuración efectiva de cada punto coincide con el punto pedido.

**Paso 5. Checklist y tests existentes.**

- `checklist_pruebas_paper.md`: reemplazar 2.6, 2.7, 2.8 y 4.4 por una nota corta que apunte a 1e-1g.
- `tests/test_manifest_inference_jobs.py`: el manifest ya no tiene jobs híbridos con `--skip-train`. Borrar `test_seed_infer_jobs_vary_inference_seed_only` y cambiar `test_hybrid_skip_train_jobs_derive_checkpoints` por el test de la sección 6.
- `experiments/AGENTS.md`: una línea con la regla.

**Paso 6. Validación y bitácora.** Secciones 8 y 9.

## 5. Código crítico

`src/paper_eval/manifest_rules.py`:

```python
"""Rules a driver manifest must satisfy before anything is launched."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Mapping

from paper_eval.tier0b_batch import (
    HYBRID_MODULES,
    dataset_of,
    effective_settings,
    module_of,
)
from utils.run_paths import training_fingerprint

INFERENCE_KEYS = ("n_context_samples", "n_preds", "mask_p", "seed")


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1] if name in cmd else None


def inference_variants(jobs: Mapping[str, dict], src_root: Path) -> Dict[str, str]:
    """Jobs that repeat another job's training and change only the inference.

    Same training config and output root means same checkpoint and metrics
    directories: without --skip-train the job trains again, with it the job
    overwrites the metrics of the first one.
    """
    groups: Dict[str, list] = {}
    for job_id, job in jobs.items():
        cmd = [str(token) for token in job["command"]]
        if "-m" not in cmd or module_of(cmd) not in HYBRID_MODULES:
            continue
        settings, dataset = effective_settings(cmd, src_root), dataset_of(cmd)
        key = json.dumps(
            [
                training_fingerprint(
                    settings, runner=module_of(cmd), dataset=dataset
                ),
                settings.train.checkpoint_dir,
                settings.reconstruct.metrics_dir,
                _flag(cmd, "--output-root"),
            ],
            sort_keys=True,
        )
        inference = {k: settings.reconstruct.get(k) for k in INFERENCE_KEYS}
        groups.setdefault(key, []).append((job_id, inference, "--skip-train" in cmd))

    flagged: Dict[str, str] = {}
    for (base_id, base, _), *rest in groups.values():
        for job_id, inference, skips in rest:
            diff = [k for k in INFERENCE_KEYS if inference[k] != base[k]]
            if diff:
                effect = "overwrites_metrics" if skips else "trains"
                flagged[job_id] = f"{effect}:{base_id}:{','.join(diff)}"
    return flagged
```

En `tier0b_batch.py`:

```python
def dataset_of(cmd: Sequence[str]) -> str:
    cmd = [str(token) for token in cmd]
    return cmd[cmd.index("--dataset") + 1] if "--dataset" in cmd else "dbrain"

# effective_settings: la última línea pasa de `return cfg.dbrain` a
    return cfg[dataset_of(cmd)]
```

Script de un solo uso para el paso 2. Borra bloques de texto, no reescribe el YAML: un `safe_dump` cambiaría la sangría y el comentario de la línea 2.

```python
import re, yaml
from pathlib import Path

RETIRED = {
    "n_context_sensitivity", "n_preds_sensitivity", "architecture_parity",
    "n_context_stability", "training_inference_gap_proxy", "inference_time_grid",
}
path = Path("experiments/paper_manifest_final.yaml")
text = path.read_text(encoding="utf-8")
old = yaml.safe_load(text)["jobs"]
drop = {job["id"] for job in old if job["recipe"] in RETIRED}
head, *blocks = re.split(r"(?m)^(?=- id: )", text)
kept = [b for b in blocks if re.match(r"- id: (\S+)", b).group(1) not in drop]
new = head + "".join(kept)

assert len(blocks) == len(old) == 148 and len(drop) == 54
assert yaml.safe_load(new)["jobs"] == [j for j in old if j["id"] not in drop]
path.write_text(new, encoding="utf-8")
```

`paper_protocol_final.yaml`, dentro de `matrix`:

```yaml
# Inference-only variants of an already trained row. They share its checkpoint
# and metrics directories, so they never belong in the paper manifest.
retired_recipes:
  n_context_sensitivity: "D-Brain: partial averages (Tier 1e-1g). Stanford: dropped, no clean reference"
  n_preds_sensitivity: "partial averages (Tier 1e-1g)"
  architecture_parity: "main rows already use 192 passes"
  n_context_stability: "training-seed replicates (tier0b_results/seed_replicates.csv)"
  training_inference_gap_proxy: "strict inference (Tier 1e-1h)"
  inference_time_grid: "partial averages and Pareto figure (Tier 1g, 1i)"
```

`validate_protocol_final.py`, en lugar de los dos bloques borrados:

```python
    retired = set(protocol.get("matrix", {}).get("retired_recipes", {}))
    for jid, job in jobs.items():
        if job.get("recipe") in retired:
            errors.append(f"retired_recipe_present:{job['recipe']}:{jid}")
    for jid, reason in inference_variants(jobs, SRC_ROOT).items():
        errors.append(f"inference_variant_in_manifest:{jid}:{reason}")
```

Con `SRC_ROOT = Path(__file__).resolve().parents[1] / "src"`.

`benchmark_inference_grid.py`:

```python
def build_command(
    *, architecture, dataset, checkpoint, output_root, registry_path, point,
    config_path=None, extra_overrides=(),
):
    prefix = f"{dataset}."
    bad = [item for item in extra_overrides if not item.startswith(prefix)]
    if bad:
        raise ValueError(f"override_without_dataset_prefix {bad} expected={prefix}")
    point_root = os.path.join(output_root, f"ctx{point.n_context}_pred{point.n_preds}")
    cmd = [
        sys.executable, "-m", _python_module_for_arch(architecture),
        "--dataset", dataset, "--skip-train", "--no-images", "--no-wandb",
        "--checkpoint", checkpoint,
        "--output-root", point_root, "--registry-path", registry_path,
        "--set", f"{prefix}reconstruct.n_context_samples={point.n_context}",
        "--set", f"{prefix}reconstruct.n_preds={point.n_preds}",
    ]
    if config_path:
        cmd += ["--config", config_path]
    for item in extra_overrides:
        cmd += ["--set", item]
    return cmd
```

También cambia el `help` de `--set`, que hoy sugiere `reconstruct.mask_p=0.3`.

## 6. Unit tests

Nuevo `tests/test_manifest_rules.py`. Solo leen YAML, en CPU:

- `test_final_manifest_has_no_inference_variants` (pasos 1 y 2, **regresión**): resultado `{}`. Hoy falla con 52.
- `test_rule_names_the_effect` (paso 1): entrena, sobrescribe, o es válido con carpeta propia.
- `test_rule_allows_training_differences` (paso 1): otro `mask_p` de entrenamiento, otra semilla y una copia exacta dan `{}`. Protege las olas de 1j.
- `test_rule_reads_stanford` (paso 1): `stanford.reconstruct.n_preds=10` contra 23 se marca.
- `test_retired_recipes_are_gone` (pasos 2 y 3): 94 jobs, 6 recetas retiradas, ninguna en el manifest ni en `matrix.ablations`.
- `test_validator_accepts_manifest` (paso 3): `status == "ok"`, `num_jobs == 94`.
- `test_validator_rejects_a_retired_job` (paso 3): con un job reinsertado en `tmp_path`, aparecen los dos errores.
- `test_grid_points_reach_the_profile` (paso 4, **regresión**): la configuración efectiva es la pedida y cada punto tiene su carpeta. Con el prefijo viejo queda en 16×12.
- `test_grid_rejects_unprefixed_override` (paso 4): `ValueError`.
- `test_paper_overrides_have_dataset_prefix` (paso 4): todo `--set` del manifest del paper empieza con su dataset.
- `test_checklist_jobs_exist` (paso 5): cada `job_id:` del checklist está en el manifest.

En `tests/test_manifest_inference_jobs.py`: `test_manifest_has_no_hybrid_inference_jobs` (paso 5). En `tests/test_thesis_ledger.py`: `test_1d_links_its_plan` (paso 6).

Los más delicados:

```python
BASE = "drcnet_dbrain_rgs_final"


def _with(job, *sets, extra=()):
    cmd = [str(token) for token in job["command"]] + list(extra)
    for item in sets:
        cmd += ["--set", item]
    return {**job, "command": cmd}


def test_rule_names_the_effect():
    base = load_manifest_jobs(MANIFEST)[BASE]
    fewer = "dbrain.reconstruct.n_preds=1"

    trains = {"a": base, "b": _with(base, fewer)}
    assert inference_variants(trains, SRC) == {"b": "trains:a:n_preds"}

    skips = {"a": base, "b": _with(base, fewer, extra=["--skip-train"])}
    assert inference_variants(skips, SRC) == {"b": "overwrites_metrics:a:n_preds"}

    own_root = ["--skip-train", "--output-root", "out/b"]
    isolated = {"a": base, "b": _with(base, fewer, extra=own_root)}
    assert inference_variants(isolated, SRC) == {}


def test_rule_allows_training_differences():
    base = load_manifest_jobs(MANIFEST)[BASE]
    jobs = {
        "a": base,
        "copy": _with(base),
        "mask": _with(
            base, "dbrain.train.mask_p=0.1", "dbrain.reconstruct.mask_p=0.1"
        ),
        "seed": _with(
            base, "dbrain.train.seed=91031", "dbrain.reconstruct.seed=91021"
        ),
    }
    assert inference_variants(jobs, SRC) == {}


def test_validator_rejects_a_retired_job(tmp_path):
    manifest = yaml.safe_load(MANIFEST.read_text())
    base = next(job for job in manifest["jobs"] if job["id"] == BASE)
    bad = _with(base, "dbrain.reconstruct.n_context_samples=1")
    bad.update(id="sneaky", recipe="n_context_sensitivity")
    manifest["jobs"].append(bad)
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(manifest))

    result = _validator().validate(PROTOCOL, path)
    assert result["status"] == "failed"
    assert "retired_recipe_present:n_context_sensitivity:sneaky" in result["errors"]
    assert any(
        error.startswith("inference_variant_in_manifest:sneaky:trains:")
        for error in result["errors"]
    )


@pytest.mark.parametrize("arch", ["drcnet", "restormer"])
def test_grid_points_reach_the_profile(arch):
    roots = set()
    for n_context, n_preds in ((5, 3), (12, 10)):
        cmd = build_command(
            architecture=arch, dataset="dbrain", checkpoint="c.pth",
            output_root="out", registry_path="r.jsonl",
            point=GridPoint(n_context, n_preds),
        )
        settings = effective_settings(cmd, SRC)
        assert settings.reconstruct.n_context_samples == n_context
        assert settings.reconstruct.n_preds == n_preds
        assert "--skip-train" in cmd
        roots.add(cmd[cmd.index("--output-root") + 1])
    assert len(roots) == 2
```

`_validator()` carga el script con `importlib`, como ya hace `tests/test_tier0b_batch.py:251-256` con el driver.

## 7. Riesgos y tech debt

- **La huella de entrenamiento es una lista fija de claves** (`run_paths.py:20`, TODO ya existente). Si 1j añade un ajuste de entrenamiento fuera de esa lista, la regla podría marcar dos jobs legítimos. Falla de forma visible y se corrige añadiendo la clave.
- **La regla no ve copias exactas.** Un duplicado con la misma inferencia no cambia el número, solo gasta tiempo.
- **`driver_state.json` viejo.** Al reanudar, el driver registra los jobs retirados como `manifest_mismatch` y sigue. No los corre.
- **El validador ahora importa `paper_eval`.** Necesita el entorno de `uv sync`, el mismo que ya pide el checklist.

## 8. Validación

Desde `DWMRI/`:

```bash
uv run python experiments/validate_protocol_final.py \
  --protocol experiments/paper_protocol_final.yaml \
  --manifest experiments/paper_manifest_final.yaml \
  --out tmp/tier1d/validation.json
git diff --numstat experiments/paper_manifest_final.yaml
uv run pytest tests/test_manifest_rules.py tests/test_manifest_inference_jobs.py tests/test_tier0b_batch.py tests/test_run_paths.py tests/test_inference_passes.py
uv run ruff check src tests experiments/validate_protocol_final.py
uv run ruff format --check src tests experiments/validate_protocol_final.py
uv run pytest
```

Criterios de aceptación:

- Validador: `status: ok`, `num_jobs: 94`, sin errores ni avisos.
- `numstat` del manifest: 0 líneas añadidas y 1900 borradas (4968 a 3068).
- Las filas del paper no se mueven: `test_table_job_count` sigue en 28 y `test_batch_rows_derive_lightning_checkpoint` en 24.
- `ruff` y `pytest` completos sin fallos.

## 9. Cierre

En la bitácora:

- Marcar 1d con `[x]`, con lo retirado (54 jobs, 6 recetas), la regla y este plan, copiado a `.cursor/plans/`.
- Corregir la frase de Tier 1 sobre los jobs `*_ncontext24_seed_*_infer`: ya no están en el manifest.
- Anotar lo que queda abierto: `manifest_dual_regime.yaml` entrena sin supervisión los jobs que llama supervisados, y el barrido de `N_c` en Stanford no tiene reemplazo.
- Actualizar snapshot, Próximo paso, Registro de planes y Changelog. Siguiente batch: 1e.

No requiere Lightning. El commit y el push esperan tu aprobación; 1g necesita este cambio en `main` antes de correr.
