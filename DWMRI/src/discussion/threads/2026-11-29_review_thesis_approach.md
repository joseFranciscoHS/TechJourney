# Revisión de ideas y enfoque — Tesis Hybrid RGS (2026-11-29)

**Rol:** revisor par constructivo pero riguroso (tesis de maestría CIMAT, modalidad por artículo; el manuscrito es la tesis).
**Objeto:** ideas, enfoque y coherencia del manuscrito `paper/Sepulveda_dwmri_restormer.tex` (no es revisión de código).
**Leído:** manuscrito completo (850 líneas), `experiments/tesis_cierre_progreso.md` (Evaluación 1 + tiers), `src/J_invariance_DWMRI_denoising_report.md`, `src/discussion/threads/*.md`, skill `j-invariance-dwmri-reviewer` (+ `reference.md`).
**Verificación ligera de evidencia (solo lectura):** `tmp/paper_final_k16_out/paper_tables/{paper_metrics_summary,paper_runtime_summary}.csv`, `tmp/paper_final_k16_out/registry.jsonl`, `tmp/paper_final_k16_dl_mppca/paper_tables/cascade_summary.json`, y los caminos de evaluación en `src/drcnet_hybrid_rgs/run.py`, `src/p2s/run.py`, `src/paper_eval/{dti_metrics,cascade_mppca}.py`. No se ejecutó ningún entrenamiento ni diagnóstico nuevo; un diagnóstico propuesto (sección 4.1) queda como recomendación.
**Severidad:** **crítico** = puede invalidar o invertir una conclusión central; **mayor** = un revisor de journal lo exigiría; **menor** = pulido.

---

## 1. Resumen ejecutivo

1. **La idea es legítima y la tesis es defendible como MSc**, pero el relato actual sobre-vende tres cosas que la evidencia no sostiene: (a) "architecture-agnostic" como contribución (casi cualquier objetivo self-supervised enmascarado lo es), (b) "reducir contexto angular/cómputo" (no medido contra alternativas; los propios datos muestran que `K` casi no mueve el costo), y (c) la superioridad en dominio imagen (MP-PCA gana en PSNR-ROI en **todos** los σ, no solo en FA).
2. **Hallazgo más crítico (nuevo respecto a la Evaluación 1):** las métricas tensoriales todavía no son confiables y, bajo el único protocolo de evaluación consistente entre brazos que existe en el repo (cascade DL→MP-PCA), **DRCNet-Hybrid-RGS empeora FA respecto al input ruidoso** (FA-MAE 0.228 vs 0.212). La "debilidad central" no es solo "peor que MP-PCA": podría ser "peor que no denoisear". Además, varias señales indican artefacto de pipeline (reescalado min–max por volumen antes del ajuste DTI, b0 limpios, MD en miles de "a.u.", FA-MAE que oscila ±0.02–0.04 con el mismo checkpoint). Hay que resolver esto **antes** de cualquier reencuadre.
3. **Novedad estrecha pero rescatable.** DDM2 (ICLR 2023) ya mostró denoising self-supervised de dMRI con muy pocos volúmenes de entrada (n=1, n=10); MD-S2S y SSDLFT ya enmascaran voxeles sobre pilas multidimensionales; Patch2Self2 (CVPR 2024) ataca exactamente la reducción de cómputo de Patch2Self. Lo defendible es: *re-muestreo aleatorio del contexto angular como augmentation + blind spot solo en el canal target + entrada desacoplada de G*, sostenido por la ablación controlada por objetivo (la mejor evidencia del paper).
4. **Cómputo:** pasar de K=5 a K=30 cuesta +8 % de memoria pico y +14 % de inferencia (DRCNet). El costo real lo dominan el ensemble (G·N_c·N_p = 11 520 forward passes en D-Brain) y el entrenamiento por sujeto (~1.3 h GPU DRCNet; ~4.5 h Restormer). Los barridos ya corridos (registry) muestran que la inferencia se puede recortar ~7× sin pérdida (N_p=1: 26.85 vs 26.93 dB): evidencia útil **no reportada**. La mejor carta de "cómputo" del repo es Plain-CNN-2D (14k parámetros, ~20 min train+infer en T4, 27.11 dB), no la reducción de K.
5. **J-invariance:** el argumento de entrenamiento es correcto y honesto. Falta (i) decir explícitamente que bajo Rician el minimizador de la MSE enmascarada es la media con piso de ruido (sesgo positivo → compresión del contraste angular → FA subestimada a b=2500), y (ii) que el estimador estricto (`eq:strict-masked-inference`) es barato: ≈58 predicciones enmascaradas por voxel, y los barridos muestran que la varianza MC no es el cuello de botella.
6. **Venue:** hoy, workshop especializado (MICCAI CDMRI) o conferencia/revista aplicada; MedIA/TMI solo después de Tier 2 **y** con FA al menos no peor que el input ruidoso.

---

## 2. Fortalezas

- **Ablación controlada por objetivo** (`tab:objective_controlled_ablation`, L380–410): mismo backbone, mismo presupuesto; separa angular-only / spatial-only / sequential-hybrid / RGS. Es el experimento que realmente sostiene la contribución (Spatial-only 24.47 → RGS 26.93 dB).
- **Hallazgo interesante y subexplotado:** K=5 ya da 26.46 dB y K=30 26.36 dB (DRCNet). *Pocas direcciones aleatorias bastan*; la información angular útil satura rápido. Es coherente con DDM2 y es un mensaje limpio.
- **Tratamiento de J-invariance** (L155–247) más cuidadoso que el promedio del área: distingue J-invariance estructural vs identidad de riesgo, reconoce que Rician rompe el supuesto de media cero y que el ensemble de inferencia no es estrictamente J-invariante; propone el estimador estricto.
- **Honestidad en limitaciones:** MP-PCA gana en FA, FiLM degrada PSNR-ROI, Stanford sin GT, sequential con cobertura asimétrica, Restormer óptimo en K=10.
- **Amplitud experimental** muy por encima de lo usual en MSc: σ-sweep, K-sweep, 2D vs 3D (familia Restormer controlada), capacidad, FiLM, Stanford con fixels CSD.
- **Infraestructura de reproducibilidad** (manifest, registry, semillas, runtime/memoria por job): permite auditar como se hizo aquí.

---

## 3. Debilidades

### Críticas

**C1. Las métricas tensoriales no son confiables y, con protocolo consistente, Hybrid RGS empeora FA respecto al input ruidoso.**
- *Ubicación:* `tab:main_comparison` (L680–699), `tab:objective_controlled_ablation`, `tab:sampling_ablations`, `tab:3d_vs_2d`, `tab:film_ablation`; definición en L341–348; notas "a.u." L410, L543, L619, L699.
- *Evidencia:*
  - La fila "unprocessed noisy input" se lista como baseline (L357) pero **no aparece** en ninguna tabla. En `cascade_summary.json` (mismos arrays exportados, b0 compartidos entre brazos): noisy PSNR-ROI 19.89 / FA-MAE **0.212**; DRCNet3D 26.49 / **0.228**; Restormer3D 24.02 / 0.230; MP-PCA (solo DWI) 26.92 / 0.182; DRCNet→MP-PCA 26.50 / 0.228.
  - El FA-MAE de un **mismo checkpoint** DRCNet oscila entre 0.219 y 0.259 al cambiar solo parámetros de inferencia (barrido N_p 1→20: 0.259, 0.219, 0.244, 0.227, 0.259, 0.249), mientras el PSNR-ROI se mueve <0.1 dB. Diferencias de FA entre métodos del orden de ±0.03 (DRCNet vs Restormer, RGS vs secuencial, FiLM ±6.6 % / +16.3 %, Restormer-2D "mejor FA") están **dentro de ese ruido de medición**.
  - Patch2Self con backend `sklearn_reference` da el mismo PSNR-ROI que DIPY OLS (21.39 vs 21.31) pero FA-MAE 0.092 vs 0.239 y MD-MAE 1122 vs 3438. MD-S2S con 24 volúmenes da FA 0.063. Mismo nivel de denoising en imagen, FA radicalmente distinto ⇒ el FA está dominado por algo del pipeline, no por la calidad del denoising.
  - En el camino híbrido el DTI se ajusta sobre la salida **después** del reescalado min–max por volumen (`apply_reconstruction_eval_protocol`, `run.py` L878–889 → L950–966), aunque el propio código advierte (L873–875) que ese reescalado "distorsiona S(g)/S0". Además los b0 del ajuste son los del **GT limpio** (L950–953).
  - MD-MAE ≈ 3.4×10³ "a.u." no es físicamente posible: las difusividades DTI son invariantes a un factor de intensidad común (log-cociente); el cascade da ≈43–49 sobre los mismos arrays. Ambos valores son no físicos ⇒ probable problema de unidades/tabla de gradientes. La explicación "a.u. por la escala del phantom" (L348, L410) es incorrecta y un revisor de dMRI la detecta de inmediato.
  - Hay dos MP-PCA incompatibles: tabla principal 28.44 dB / FA 0.090 vs cascade (solo DWI, mismos b0) 26.92 dB / FA 0.182.
- *Impacto:* toda afirmación tensorial del paper (incluida la "debilidad central") está en el aire. Si el resultado consistente se confirma (FA peor que el input), el abstract y la discusión deben decirlo explícitamente.
- *Nota sobre la bitácora:* la verificación Tier 0 de MP-PCA confirmó consistencia tabla↔JSON, no validez física; conviene reabrirla.

**C2. El framing del abstract/conclusión no refleja la jerarquía real de resultados.**
- *Ubicación:* abstract L33 ("substantially improves upon Patch2Self and MD-S2S ..., whereas MP-PCA remains a strong baseline for FA preservation"); conclusión L840.
- *Evidencia:* MP-PCA gana PSNR-ROI en los 4 niveles de σ (`tab:sigma_sweep`, L565–568: 33.33/28.44/25.54/23.55 vs DRCNet 29.76/26.93/25.11/23.52) y gana FA. Las mejoras de Hybrid RGS son contra dos baselines débiles: MD-S2S queda **por debajo del input ruidoso** (15.28 vs ≈19.9 dB) y Patch2Self apenas +1.4 dB sobre el ruido.
- *Impacto:* un revisor lee "le ganamos a baselines mal configurados y perdemos contra el clásico". El abstract debe decir que MP-PCA domina en este setting sintético y posicionar el aporte en otro eje (ver §6).

**C3. La tesis "reducir contexto angular / cómputo" no está demostrada.**
- *Ubicación:* L50–52 ("reduces input dimensionality and memory demand"), L124, L452–458, Discussion L831, Conclusion L840; objetivo declarado del autor (reducir tiempo de aprendizaje/cómputo).
- *Evidencia:* no hay modelo neuronal con K=G medido; no hay tiempos de MP-PCA/Patch2Self/MD-S2S (`--` en `tab:main_comparison`); el efecto de K sobre costo es marginal (detalle en §4.2). Ver C3 en §4.2.

### Mayores

**M1. Posicionamiento frente a la literatura incompleto** (`references.bib` tiene 14 entradas). Faltan DDM2, Patch2Self2, Di-Fusion, SDnDTI, SSDLFT, Noise2Void, Noise2Noise, literatura de piso de ruido/Rician (ver §5). Sin DDM2 en particular, la frase "Patch2Self ... may require relatively large volume sets" (L48) y la motivación de K≪G parecen nuevas cuando no lo son.

**M2. Baselines y referencia supervisada.**
- MD-S2S por debajo del input ruidoso (L689) ⇒ casi seguro mal configurado/evaluado (la bitácora ya lo marca; el hedge de L670 no basta).
- La "referencia supervisada" queda 4 dB por debajo del self-supervised (L676, L692–693). Con targets limpios y los mismos datos, un supervisado debería igualar o superar en esperanza; que no lo haga apunta a un problema de protocolo (normalización del target limpio vs reescalado por volumen de la salida, piso Rician, selección por loss de entrenamiento). Mantenerla así **resta** credibilidad; arreglarla o quitarla.
- No hay baseline neuronal reciente (DDM2, Di-Fusion, P2S2).

**M3. Confounds en las ablaciones que sostienen la historia.**
- *Angular-only (L382–387) es estructuralmente desventajado:* el contexto se baraja y no hay metadatos, así que la red **no sabe qué dirección debe predecir**; solo puede devolver algo cercano a la media angular. Patch2Self ajusta un regresor por volumen (identidad del target implícita). El 10.87 dB (≈9 dB peor que el input ruidoso) mide eso, no "insuficiencia de la redundancia angular". Lo mismo explica parte del problema de FA (§4.1).
- *Secuencial vs RGS:* además de la cobertura asimétrica (ya reconocida, L417), el tiempo de inferencia es 3.7 s vs 34.1 s/vol con el mismo modelo y el mismo `n_context_samples=16` registrado (L403–404, L469–470) ⇒ el procedimiento de inferencia efectivo difiere (probablemente contextos deterministas repetidos). Tampoco se verifica que índices adyacentes sean direcciones angularmente cercanas (L444 lo asume).
- *Protocolos 2D:* el registry muestra `n_preds=5` para Res-CNN-2D y Restormer-2D vs 12 en 3D, mientras el texto dice "same core Hybrid RGS training protocol" (L502). Probablemente irrelevante (ver §4.2), pero debe declararse.
- *Restormer3D K=16 parece un outlier:* 26.60 (K=10) → 23.43 (K=16) → 25.83 (K=24). Un hueco de 3 dB no monotónico sugiere varianza de entrenamiento; las conclusiones "Restormer-2D > Restormer3D" y "la capacidad explica el déficit" se apoyan en esa corrida.

**M4. n=1, una semilla de entrenamiento, sin varianza Monte Carlo; los jobs Tier 1 existentes son en parte inválidos.**
- Diferencias de 0.1–0.6 dB entre backbones/K no son interpretables sin barras de error. La variabilidad MC de inferencia observada en reruns ya es ~0.05–0.25 dB.
- Jobs existentes en `registry.jsonl`: los `*_seed_910{31,41}_infer` y `*_gap_*_infer` dan PSNR-ROI 10–15 dB porque omiten los flags de protocolo (`rescale_*`, `clip_to_range`, `metrics_roi_threshold`) y además son solo de inferencia (no miden varianza de entrenamiento). Los `*_maskp_*` tienen `sec_per_epoch≈0.05 s` y duración ≈ inferencia sola (~2 095 s vs ~6 870 s de una corrida con entrenamiento) ⇒ probablemente **no reentrenaron** (la ruta del checkpoint no codifica `mask_p`). Lo que miden es sensibilidad del modelo p=0.3 a la máscara de inferencia, no una ablación de `mask_p` de entrenamiento. Conviene corregir la bitácora antes de lanzar Tier 1.

**M5. Modelo de ruido sintético no físico.** El ruido se agrega tras normalizar cada volumen a [0,1] (L90–93, L326–333), así que σ en unidades físicas escala con el rango de cada volumen: todas las DWI quedan con el mismo SNR pico que los b0, al revés de lo que pasa en un escáner (σ común; DWI a b=2500 con SNR mucho menor que b0). Además el ajuste DTI usa b0 limpios y los datos ruidosos se recortan a [0,1]. Esto favorece supuestos homocedásticos (MP-PCA) y cambia el régimen del piso de ruido. Recomendación: σ común en unidades físicas definido por SNR del b0 en WM, b0 ruidosos y manejo de b0 idéntico en todos los brazos.

**M6. Stanford es solo factibilidad.** "Noisy-input PSNR" (`tab:stanford_k_sweep`) no informa calidad; la desviación de FA respecto al ajuste ruidoso tampoco. La sección promete "reference-free stability measures such as variance within homogeneous tissue regions" (L727), que no se reportan. Faltan métricas sin referencia estándar: R² de validación cruzada del ajuste DTI/CSD (como Patch2Self y Di-Fusion), blancura/estructura de residuos, SNR en WM homogénea, bootstrap/repeatability.

### Menores

- **m1.** L660 dice que todo corrió en una T4, pero Restormer3D-large corrió en una **NVIDIA L4** (registry; pico 20.5 GB, que no cabe en una T4 de 15 GB). Las comparaciones de costo "2.9×/13.6×" (L508) cruzan hardware. L661 ("8–12 h por corrida D-Brain") no coincide con el registry: DRCNet ≈1.9 h train+infer y Restormer ≈4.5 h en T4.
- **m2.** Bullet de contribuciones L61: "a supervised light 2D-convolutional network as baseline", pero las referencias supervisadas son DRCNet/Restormer 3D. L65 lista "real-scanner generalization" como ablación. Typos en L48–50 ("correspondint", "thta", "volumens", "preserves ... while reduces").
- **m3.** El ROI (`max_g X > 0.02`) incluye CSF/GM: el FA-MAE queda dominado por tejido de FA bajo, donde el ruido infla FA. Reportar FA estratificado (WM FA>0.3, GM) y con signo. SSIM-ROI sobre bounding box incluye fondo.
- **m4.** El título pone "Architecture-Agnostic" como eje. Ver §6.
- **m5.** El `reference.md` del skill atribuye Noise2Void a Batson & Royer; es Krull, Buchholz & Jug (CVPR 2019). No copiarlo así al `.bib`.

---

## 4. Claims vs evidencia

| # | Claim (ubicación) | Evidencia disponible | Veredicto |
|---|---|---|---|
| 1 | Hybrid RGS mejora sustancialmente sobre Patch2Self y MD-S2S en ROI (abstract, L671–672) | n=1 phantom, 1 semilla; consistente en 4 σ; MD-S2S < input ruidoso; P2S +1.4 dB sobre ruido | **Parcial**: cierto en números, pero contra baselines débiles/mal configurados |
| 2 | MP-PCA "fuerte para FA" (abstract, L836) | MP-PCA también gana PSNR-ROI en todos los σ | **Engañoso por omisión** |
| 3 | RGS > secuencial en PSNR-ROI (abstract, L442) | 2 backbones, n=1; confounds de cobertura, inferencia (3.7 vs 34.1 s) y orden de índices | **Débil–parcial** |
| 4 | Architecture-agnostic (título, L59, L510) | 6 backbones entrenan y superan a P2S en PSNR-ROI | **Soportado pero trivial**: propiedad de casi todo objetivo enmascarado |
| 5 | K≪G reduce dimensionalidad, memoria y cómputo (L52, L124) | K 5→30: +8 % memoria, +14 % inferencia; sin control K=G; sin tiempos de baselines | **No demostrado** |
| 6 | No hay K óptimo único (abstract, L456) | Curva Restormer no monotónica con hueco de 3 dB en K=16 | **Soportado en forma**, probablemente confundido con varianza de semilla |
| 7 | Restormer-2D > Restormer3D a capacidad comparable (abstract, L506) | 1 semilla; Restormer3D-K16 posible outlier; N_p 5 vs 12 | **Débil** |
| 8 | La capacidad explica gran parte del déficit 3D (L508) | 1 semilla; corrida large en otro hardware | **Débil** |
| 9 | FiLM sube PSNR total y baja PSNR-ROI (L621–625) | Observación válida; efectos en FA dentro del ruido de medición | **Soportado (imagen)**; FA no interpretable |
| 10 | Robustez a σ (L550–555) | Degradación gradual, entrenamiento y prueba con el mismo σ | **Soportado** (con alcance acotado) |
| 11 | Supervisado como "reference" (L676) | Supervisado 4 dB peor que el self-supervised | **Contraproducente**: sugiere un problema de protocolo |
| 12 | Factibilidad real y escalabilidad a G=150 sin aumentar canales (abstract, L828) | Entrena y produce mapas; sin métricas sin referencia | **Factibilidad sí**; "escalabilidad" solo en el sentido de K fijo |
| 13 | Training J-invariante en sitios enmascarados; inferencia no estricta (L230–245) | Construcción correcta | **Soportado** (ver §4.3 para lo que falta) |

### 4.1 Por qué las ganancias en imagen no llegan a métricas tensoriales (pregunta 4)

**Primero, medición.** Antes de interpretar, hay que aislar cuánto del FA-MAE es pipeline (C1). Diagnóstico mínimo, sin GPU y con los arrays ya exportados en `tmp/paper_final_k16_dbrain_exports/arrays/`:
1. GT pasado por cada pipeline ⇒ FA-MAE debe ser 0.
2. Ajuste DTI sobre la salida nativa, sin reescalado min–max por volumen, con b0 idénticos (ruidosos) para todos los brazos y MD en unidades físicas.
3. Cociente por volumen media-ROI(denoised)/media-ROI(GT) a lo largo de las 60 direcciones: si varía por dirección, el S(g)/S0 está distorsionado y el FA cae por construcción.
4. FA con signo (sesgo) en WM (FA_GT>0.3) y en no-WM, más pendiente de regresión del contraste angular centrado (denoised vs GT). Pendiente <1 significa compresión angular.

**Si la degradación persiste, hay cuatro mecanismos plausibles (no excluyentes):**
- **(a) Piso Rician aprendido.** La MSE enmascarada contra magnitud ruidosa tiene como minimizador E[Y | contexto] ≈ media Rician ≥ señal verdadera; el sesgo es mayor justo en las señales más atenuadas (dirección paralela a la fibra, b=2500). Eso levanta los mínimos angulares, comprime el perfil y **subestima FA en WM** (Jones & Basser, MRM 2004; Manzano-Patrón et al., Imaging Neuroscience 2024; Parker et al., NMR Biomed 2025). Ojo: MP-PCA en magnitud también conserva el piso, así que (a) no explica por sí solo la brecha con MP-PCA; sí explica la brecha con el GT.
- **(b) Red ciega a la geometría.** Sin FiLM, la red no conoce la dirección del target ni la de los contextos (barajados). El contraste específico de la dirección solo puede venir del ~70 % de voxeles visibles del target; el contexto aporta anatomía agnóstica a la dirección. Resultado: el voxel enmascarado se predice con regresión hacia la media angular. El PSNR lo domina la componente anatómica común (casi toda la energía), mientras que FA depende de la modulación angular pequeña. Por eso se puede ganar PSNR y perder FA a la vez. El colapso de Angular-only (10.87 dB) es la versión extrema del mismo efecto.
- **(c) Estimación por dirección independiente.** Cada volumen target se reconstruye por separado, con contextos aleatorios distintos; los errores residuales son independientes entre direcciones y el ajuste tensorial los ve como "ruido angular". MP-PCA proyecta todas las direcciones juntas sobre un subespacio de bajo rango, lo que da **coherencia angular** por construcción; esa es probablemente la razón estructural de su ventaja en FA.
- **(d) Cross-talk de contraste desde el contexto.** El hilo `2026-03-28_subset_gradients_transfer_and_contrast.md` ya observó salidas que adoptan el contraste de los volúmenes vistos. Con contextos aleatorios y ensemble sobre contextos, la predicción puede mezclar contrastes de otras direcciones.

**Implicación para el framing.** PSNR/SSIM no pueden ser el endpoint primario de un denoiser de dMRI. Hay dos caminos honestos:
- **(A) Acotar:** presentar Hybrid RGS como denoiser en dominio imagen que, en su forma actual, no preserva microestructura, y hacer de eso un resultado (negativo-informativo) con el análisis de mecanismos de arriba.
- **(B) Convertirlo en objetivo de diseño (más fuerte):**
  - contexto consciente de la geometría: bvec del target y bvecs relativos de cada contexto vía FiLM o un encoding por canal, o contexto ordenado por distancia angular;
  - pérdida consciente de Rician: regresar M² y restar 2σ̂², o pérdida NLR;
  - salida multi-dirección con consistencia angular, por ejemplo un regularizador por residuo de ajuste SH/tensor;
  - criterio de éxito: FA-MAE < input ruidoso y competitivo con MP-PCA en WM.

### 4.2 ¿Está demostrada la reducción de contexto/cómputo? (pregunta 5)

**Qué muestran los datos del propio repo** (`paper_runtime_summary.csv`, T4):
- **K casi no cambia el costo.** DRCNet D-Brain K=5→30: s/época 11.6→16.0 (+38 %), memoria pico 7.75→8.35 GB (+8 %), inferencia 32.5→37.2 s/vol (+14 %), parámetros +20 %. Restormer: memoria +3 %, inferencia ~plana (129–132 s). Extrapolando linealmente (no medido) a K=G=60, DRCNet costaría ≈21 s/época (+58 % vs K=16), ≈9.1 GB (+14 %) y ≈43 s/vol (+26 %). En Stanford (G=150) la extrapolación de entrenamiento daría ~2.7× vs K=16: ahí K≪G empieza a importar, pero sigue sin medirse.
- **El costo lo dominan el ensemble y el entrenamiento por sujeto.** La inferencia es G·N_c·N_p = 60·16·12 = 11 520 forwards (≈34 min DRCNet, ≈2.1 h Restormer en D-Brain; ≈1 h y ≈3.5 h en Stanford). El entrenamiento cuesta ≈1.3 h (DRCNet) y ≈2.3 h (Restormer) por dataset, y **se repite para cada sujeto nuevo** porque no hay train/test split.
- **El ensemble se puede recortar casi gratis (resultado ya corrido, no reportado).** DRCNet con N_c=16: N_p=1 → 26.85 dB a 5.0 s/vol vs N_p=12 → 26.93 dB a 34 s/vol (~7× más barato, −0.08 dB). Con N_c=5 y N_p=12 → 26.75 dB; N_c=1 → 26.29 dB a 4.4 s/vol. En Restormer, N_p=1 cuesta ~0.5 dB.
- **La palanca real de cómputo es el backbone, no K.** Plain-CNN-2D (14k parámetros) obtuvo 27.11 dB con ≈20 min totales de train+infer en T4 (job `drcnet_dbrain_2d_rgs_k16_ablation`, 1 225 s).

**Contra alternativas:** Patch2Self/MP-PCA corren en CPU en minutos (no medido en este repo; hay que medirlo) y P2S2 está diseñado explícitamente para reducir tiempo y memoria de entrenamiento de Patch2Self. Frente a esos métodos, Hybrid RGS hoy es **órdenes de magnitud más caro**. El nicho donde podría ganar en cómputo es contra denoisers neuronales pesados (DDM2, Di-Fusion), y eso no está medido.

**Evidencia que falta para sostener una tesis de eficiencia:**
1. Benchmark de costo total (GPU/CPU-horas train+infer, memoria pico) para **todos** los métodos en el mismo hardware, incluidos P2S, P2S2, MP-PCA, MD-S2S y al menos un denoiser por difusión (tiempos publicados si no se puede correr).
2. Control neuronal **K=G medido** (DRCNet con 59 contextos + target), en calidad y costo, en D-Brain y en Stanford (G=150).
3. Pareto calidad–costo sobre N_c×N_p con los barridos existentes, más inferencia estricta con máscaras complementarias (≈⌈1/p⌉ pases por contexto en vez de 12).
4. Curvas tiempo-a-calidad (PSNR/FA vs GPU-horas o épocas): ¿converge RGS más rápido que K=G?
5. **Amortización:** como K fija desacopla la entrada de G, un modelo entrenado una vez podría aplicarse a otro sujeto o protocolo sin reentrenar (o con un fine-tune corto). Para "reducir el tiempo de aprendizaje" es la palanca de mayor impacto, y hoy no se ha probado (Stanford se entrenó desde cero).

### 4.3 Solidez del argumento de J-invariance (pregunta 6)

**Correcto:**
- Para máscara y contexto fijos, la salida en (t,i) con m_i=1 no depende de Y_{t,i} (reemplazo por cero, target excluido del contexto); Eq. `eq:hybrid-j-invariance` es válida.
- La MSE solo en sitios enmascarados es el objetivo blind-spot estándar.
- Distinguir la propiedad estructural (Eq. `eq:j-invariance-definition`) de la identidad de riesgo (Eq. `eq:j-invariant-risk`) es exactamente lo que hay que hacer.
- El ruido sintético es independiente entre voxeles y volúmenes. En D-Brain la normalización usa min/max del GT, así que no hay fuga.

**Qué falta o habría que precisar:**
1. **Qué minimiza el objetivo bajo Rician.** No basta con "debe establecerse empíricamente" (L173). Conviene escribirlo: el minimizador es E[Y_{t,i} | Y_{J^c}] = E[R(X_{t,i}) | Y_{J^c}], con R(s) la media Rician (≥ s). El estimador converge a la señal con piso de ruido, y eso conecta la teoría con el problema de FA (§4.1a). Remedio teórico simple: dado que E[M² | A] = A² + 2σ², se puede entrenar sobre M², restar 2σ̂² y recuperar un estimador insesgado de A². El recorte a [0,1] añade sesgo en altas intensidades.
2. **Régimen no entrenado en voxeles visibles.** La pérdida nunca supervisa la salida en voxeles visibles, y con reemplazo por cero la red puede distinguir los sitios enmascarados. En el ensemble completo, ~70 % de las contribuciones por voxel vienen de un régimen que el entrenamiento no restringe (la red podría acercarse a la identidad y re-inyectar ruido). El texto lo menciona (L318–319) pero lo subestima.
3. **El argumento de varianza contra el estimador estricto es débil.** Con N_c·N_p·p ≈ 58 predicciones enmascaradas por voxel, y con PSNR saturado ya en N_p≈1–3, la varianza MC no limita. Recomendación: adoptar `eq:strict-masked-inference` (o máscaras complementarias deterministas tipo Noise2Self), que es más limpio en teoría y más barato. Existe un job `gap_masked_proxy_infer` (mask_p=1.0) cuyas métricas son inválidas por los flags faltantes (M4); repetirlo.
4. **Partición vs máscara aleatoria.** El marco de Noise2Self se enuncia sobre una partición fija; aquí J es aleatorio por paso. El argumento sigue valiendo en esperanza sobre máscaras independientes de Y, pero conviene decirlo (ya lo nota el hilo de 2026-03-28).
5. **Datos reales.** Ruido espacialmente correlacionado (partial Fourier, aceleración paralela, interpolación de corrección de movimiento/eddy) rompe el blind spot **espacial** (modo de falla conocido de Noise2Void). El blind spot angular es más robusto. Probarlo con ruido sintético espacialmente correlacionado, o con blind spot más grande (donut, pixel-shuffle tipo AP-BSN).
6. **Fugas menores.** En Stanford, el min–max por volumen se calcula sobre datos ruidosos, que incluyen los valores enmascarados: es una fuga escalar despreciable, pero conviene mencionarla. MDTA/LayerNorm de Restormer no filtran Y_{t,i} porque la entrada en ese sitio es cero.

---

## 5. Novedad vs literatura (pregunta 2)

**Verificado en esta sesión (web):**
- **Patch2Self2** — Fadnavis, Chowdhury, Batson, Drineas, Garyfallidis, *CVPR 2024*, pp. 27641–27651. Coresets por matrix sketching; reduce tiempo de entrenamiento y memoria de P2S manteniendo calidad. **Competidor directo de una tesis de "menos cómputo"**; hoy no se cita.
- **DDM2** — Xiang, Yurt, Syed, Setsompop, Chaudhari, *ICLR 2023*. Etapa I: mapeo slice-a-slice tipo Patch2Self con **muy pocos volúmenes de entrada (n=1, n=10)**, explícitamente para no depender de muchas direcciones; luego difusión condicional. **Prior art directo para "reduced angular context"**; hoy no se cita.
- **MD-S2S** — Kang et al., *MRM* 2024, 92(5):1980–1994. Máscara Bernoulli p=0.3 sobre la pila multidimensional, ResNet, promedio de varias máscaras en test; se presenta como "fast". El paper la cita. *No verifiqué* si la máscara es compartida o independiente por canal; si es independiente, la diferencia con Hybrid RGS se reduce a "enmascarar solo el target + K aleatorio de G".
- **Di-Fusion** — Wu, Kong, Jiang, Zhou, *ICLR 2025*. Self-supervised por difusión (solo pasos tardíos), evalúa R² de ajuste DTI/CSD y tractografía. Ejemplo de evaluación sin referencia que falta en Stanford.
- **SDnDTI** — Tian et al., *NeuroImage* 2022, 253:119033. Subconjuntos de 6 direcciones, repeticiones vía modelo tensorial, CNN 3D. Precedente de "subconjuntos angulares" orientado a preservar métricas DTI.
- **SSDLFT** — *Scientific Reports* 2025 (s41598-025-96459-9). Máscara 4D aleatoria sobre k∈{6,9,12} DWI + b0, U-Net 3D, pérdida enmascarada y luego fine-tuning. Muy cercano en espíritu al masking multicanal.
- **Replace2Self** — *IEEE TMI* 2025 (10.1109/tmi.2025.3552611); solo leí el abstract. Reemplazo de voxeles por bloques similares en q-space, para ruido espacialmente correlacionado.
- **Enmascarado adaptativo guiado por b0** — AIBDF 2025; solo abstract. Masking espacial, robusto al número de direcciones.
- **CSSLF-BSDFNet** — ICCVDM 2024; solo abstract. Blind spot + redundancia DWI.
- **Sesgo Rician y denoising:** Jones & Basser, *MRM* 2004 ("Squashing peanuts...", FA subestimada a b alto por piso de ruido; verifiqué el snippet). Manzano-Patrón et al., *Imaging Neuroscience* 2024 (imag_a_00060). Parker et al., *NMR Biomed* 2025 (pérdida Rician NLR, e70136). Xie et al., arXiv 2602.22235 (2026, pérdidas corregidas por sesgo Rician en DIP).

**No verificado en esta sesión (de memoria; confirmar antes de citar):**
- Noise2Self (Batson & Royer, ICML 2019); Noise2Void (Krull, Buchholz & Jug, CVPR 2019); Noise2Noise (Lehtinen et al., ICML 2018); Self2Self (Quan et al., CVPR 2020).
- Patch2Self (Fadnavis et al., NeurIPS 2020); MP-PCA (Veraart et al., NeuroImage 2016); NORDIC (Moeller et al., NeuroImage 2021); corrección de sesgo Rician de Koay & Basser (JMR 2006).

**Qué es realmente nuevo y cómo reclamarlo:**
- *No es nuevo:* combinar redundancia angular y espacial con blind spot (MD-S2S, SSDLFT, DDM2 etapa I), usar pocos volúmenes (DDM2, SDnDTI), ni que el objetivo sea independiente del backbone.
- *Sí es defendible:*
  1. El **re-muestreo aleatorio** del contexto en cada iteración como augmentation angular, con blind spot **solo en el target** y ensemble MC sobre contextos, sostenido por la ablación controlada.
  2. La observación empírica de que **K≈5–16 aleatorios bastan** (saturación angular).
  3. El **desacople de la entrada respecto de G**, que en principio permite un mismo modelo para protocolos distintos (falta probarlo).
  4. El análisis formal de en qué sitios hay J-invariance y en cuáles no.
- La frase de novedad debería ser modesta y precisa, con DDM2, MD-S2S y SSDLFT citados como los vecinos más cercanos.

---

## 6. Recomendaciones priorizadas

**Los 5 cambios de narrativa de mayor palanca (pregunta 7):**
1. **Arreglar primero la medición tensorial y reescribir los claims según lo que salga** (C1). Sin GPU: DTI nativo, b0 consistentes, MD en unidades físicas, fila "noisy input" en todas las tablas, FA estratificado y con signo, un solo protocolo de MP-PCA, intervalos por bootstrap. Si FA sigue peor que el input, decirlo en el abstract.
2. **Reencuadrar la contribución:** pasar de "architecture-agnostic + menos cómputo + mejor que P2S/MD-S2S" a *"un objetivo blind-spot con contexto angular aleatorio que desacopla la red del número de direcciones; pocas direcciones aleatorias bastan; análisis de J-invariance"*. Declarar que MP-PCA domina en este setting sintético. Bajar "architecture-agnostic" a resultado secundario, o sacarlo del título.
3. **Si la tesis es eficiencia, convertirla en un claim medido** (§4.2): benchmark total con P2S, P2S2 y MP-PCA; control K=G medido; Pareto con los barridos N_c/N_p ya corridos; inferencia estricta con máscaras complementarias (más barata y J-invariante); y transferencia sin reentrenar entre sujetos o protocolos como palanca real del "learning time". El candidato de eficiencia es el **backbone 2D ligero + inferencia recortada**, no K.
4. **Unificar teoría y FA en una sola historia:** estimador estricto + objetivo consciente de Rician + contexto consciente de la geometría (bvecs del target y relativos de cada contexto). Es una extensión metodológica pequeña, con buena probabilidad de mover FA, y le daría al paper una novedad propia más clara que "RGS".
5. **Robustez estadística mínima creíble:** ≥3 semillas de entrenamiento en las filas principales y en Restormer K=10/16/24; reparar o quitar MD-S2S y la "referencia supervisada"; segundo sujeto o phantom (Tier 2).

**Experimentos por costo:**

| Prioridad | Acción | GPU | Desbloquea |
|---|---|---|---|
| P0 | Auditoría DTI con arrays exportados (§4.1, 1–4) + fila noisy | No | Todo claim tensorial |
| P0 | Reportar barridos N_c/N_p ya corridos como Pareto calidad–costo | No | Historia de cómputo de inferencia |
| P0 | Corregir abstract, conclusión, L61, L65, L660–661, typos | No | Coherencia |
| P1 | Re-correr seeds/gap con flags de protocolo; `mask_p` **reentrenando** (ruta de checkpoint por `mask_p`) | Sí (Lightning) | Tier 1 válido |
| P1 | Inferencia estricta y con máscaras complementarias sobre checkpoints existentes | Sí (solo inferencia) | J-invariance en inferencia + costo |
| P1 | Control K=G (D-Brain) y tiempos de P2S/MP-PCA/P2S2 en el mismo hardware | Sí/No | Tesis de cómputo |
| P2 | Contexto con geometría + pérdida Rician-aware (DRCNet y Plain-CNN-2D) | Sí | Atacar FA |
| P2 | Transferencia sin reentrenar (sujeto A→B, D-Brain→Stanford) | Sí | "Reducir learning time" |
| P3 | Multi-sujeto, baseline reciente (DDM2/Di-Fusion/P2S2), test–retest, estadística formal | Sí | Journal fuerte |

---

## 7. Venue

- **Como tesis (CIMAT, por artículo):** alcanza, en línea con la Evaluación 1, **con una condición nueva:** antes de la defensa, el manuscrito debe contener la auditoría tensorial (P0) y una declaración honesta sobre FA frente al input ruidoso. Un sinodal con formación en dMRI preguntará por FA y por los MD en "a.u.".
- **Hoy, como paper:** MedIA/TMI casi seguro rechazan (n=1, FA peor que el input, MP-PCA domina, baselines débiles, prior art sin citar). Opciones realistas: **MICCAI CDMRI workshop** (Computational Diffusion MRI; el público adecuado y el que exigirá la métrica tensorial correcta), ISBI (4 páginas), MCPR (Mexican Conference on Pattern Recognition, LNCS), o revistas aplicadas (Biomedical Signal Processing and Control, Magnetic Resonance Imaging, Computers in Biology and Medicine). *Fechas límite no verificadas.*
- **Después de Tier 2** (tensor arreglado, FA ≤ input y competitivo con MP-PCA en WM, multi-sujeto, ≥1 baseline neuronal reciente, estadística, benchmark de costo): **MRM**, **NeuroImage / Imaging Neuroscience** o **NMR in Biomedicine**. MedIA/TMI solo con una novedad metodológica propia (por ejemplo, geometry-aware RGS + objetivo Rician-aware + inferencia estricta barata) y ventaja clara en al menos un eje (FA en WM o costo a igual calidad).

---

## Apéndice: fuentes de evidencia citadas

- Cascade consistente: `tmp/paper_final_k16_dl_mppca/paper_tables/cascade_summary.json`.
- Métricas por job: `tmp/paper_final_k16_out/paper_tables/paper_metrics_summary.csv`; `tmp/paper_final_k16_out/registry.jsonl` (campos `quality_metrics_roi`, `dti_metrics`, `control_metrics`, `hardware`).
- Costos: `tmp/paper_final_k16_out/paper_tables/paper_runtime_summary.csv`; `tmp/paper_final_k16_restormer3d_large/paper_tables/paper_runtime_summary.csv` (L4).
- Camino DTI híbrido: `src/drcnet_hybrid_rgs/run.py` L873–889 (reescalado y advertencia) y L942–978 (b0 de GT, ajuste sobre salida reescalada). P2S: `src/p2s/run.py` L508–529 (DTI sobre salida nativa). Cascade: `src/paper_eval/cascade_mppca.py` L262–310.
- Manifiesto Tier 1: `experiments/paper_manifest_final.yaml` (jobs `*_maskp_*`, `*_seed_910*_infer`, `*_gap_*_infer`).
