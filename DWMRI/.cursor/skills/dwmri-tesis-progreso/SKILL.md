---
name: dwmri-tesis-progreso
description: Resume o registra el progreso del cierre de la tesis DWMRI (Hybrid RGS) en la bitacora viva experiments/tesis_cierre_progreso.md. Usar al retomar el trabajo del paper/tesis en una sesion nueva ("retomar", "en que iba", "continuar la tesis") o al cerrar una tarea con avance ("registrar progreso", "checkpoint").
argument-hint: "resume | checkpoint: <que se hizo>"
disable-model-invocation: true
---

# Progreso de cierre de tesis DWMRI

Bitacora viva (fuente de verdad del progreso): `DWMRI/experiments/tesis_cierre_progreso.md`.

## Modo "resume" (retomar)

1. Lee la bitacora viva completa: `snapshot`, hoja de ruta por tiers, ultima entrada de "Registro de evaluaciones" y `Changelog`.
2. Lee solo lo necesario de las referencias citadas (no dupliques): `paper/Sepulveda_dwmri_restormer.tex`, `experiments/checklist_pruebas_paper.md`, y el plan `tesis_dwmri_evaluacion`.
3. Resume en 3-5 bullets: donde quedo, cual es el siguiente item de la hoja de ruta, y bloqueos (en particular tareas que requieren GPU en Lightning AI).

## Modo "checkpoint" (registrar avance)

Actualiza la bitacora viva sin duplicar contenido:

- `snapshot`: fecha y "Meta inmediata" si cambio.
- Hoja de ruta: marca casillas `[x]` / `[~]` de los items tocados.
- `Changelog`: una linea nueva con fecha y cambio.
- Si fue una revision de fondo, agrega una entrada en "Registro de evaluaciones".

## Reglas

- La bitacora es la fuente de verdad del progreso; enlaza por ruta, no copies tablas enteras.
- Para GPU, sigue el flujo de [`.cursor/rules/tesis-cierre-continuity.mdc`](../../rules/tesis-cierre-continuity.mdc): commit + push `main` -> pull en Lightning AI -> correr -> registrar.
- Para un traspaso de sesion mas completo (handoff a otro agente), usa el skill `dwmri-handoff`.
