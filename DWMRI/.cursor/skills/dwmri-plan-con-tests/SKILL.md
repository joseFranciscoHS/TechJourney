---
name: dwmri-plan-con-tests
description: >-
  Estructura obligatoria para todo plan de implementacion o correccion en DWMRI:
  pasos ordenados, unit tests (pytest) que validan cada paso y codigo critico
  dentro del plan. Usar al crear o revisar cualquier plan (modo plan, CreatePlan),
  al planear un fix de Tier 0b/1/2, o cuando el usuario pida "plan con tests" o
  "plan estructurado".
---

# Plan estructurado con unit tests (DWMRI)

Requisito del usuario (textual): "necesito un plan estructurado con pasos para corregirlo y UNIT TESTS para validar que son correctos. incluye código crítico para reducir errores durante la implementación."

## Antes de escribir

1. Trabajo de tesis: lee `experiments/tesis_cierre_progreso.md` y el reporte de origen del hallazgo.
2. Lee el codigo real de cada call site (`archivo:lineas`); no planees solo sobre el reporte.
3. Busca helpers existentes antes de proponer funciones nuevas.

## Secciones obligatorias (en orden)

1. Objetivo y alcance: item de la hoja de ruta, que entra y que queda fuera (con razon).
2. Diagnostico: bug actual con `archivo:lineas` y evidencia numerica si existe.
3. Decisiones: resueltas (con razon) y diferidas (con razon).
4. Pasos de correccion: numerados; cada uno con archivos, cambio y criterio de "hecho".
5. Codigo critico: firmas, contratos y validaciones (ValueError/assert) de lo nuevo o cambiado, y los call sites delicados. Prioriza indices, ejes/layouts, unidades, ventanas de volumenes, semillas.
6. Unit tests (pytest, en `tests/`):
   - al menos un test por paso, con nombre, que verifica, valor esperado y tolerancia;
   - al menos un test de regresion que falla con el codigo actual y pasa tras el fix;
   - fixtures sinteticas pequenas (CPU, < 5 s); datos reales solo opt-in (`DWMRI_REAL_DATA=1` + skip si falta el archivo);
   - si el bug fue "cada call site tiene su version", una guarda AST/grep contra la regresion;
   - incluye el codigo de los tests mas delicados (fixtures y asserts clave).
7. Riesgos y tech debt: supuestos no verificados -> `# TODO: tech debt — ...`.
8. Validacion: comandos exactos desde `DWMRI/` (`ruff`, `pytest`) y criterios de aceptacion numericos.
9. Cierre: checkpoint de bitacora (`dwmri-tesis-progreso`); si requiere GPU, flujo Lightning (commit + push `main` -> pull -> correr -> registrar).

## Todos (CreatePlan)

- Un todo por paso; cada todo nombra los tests que lo validan.
- Un todo final de validacion (ruff + pytest) y bitacora.

## Checklist antes de entregar

- [ ] Cada paso tiene al menos un unit test.
- [ ] Hay al menos un test de regresion que falla hoy.
- [ ] El codigo critico cubre los puntos con riesgo de error de indice/eje/unidad.
- [ ] Los comandos de validacion se pueden copiar y correr desde `DWMRI/`.
- [ ] Sin tablas markdown dentro del plan (usar listas).
