# Propuesta de investigación: geometría de q-space para un Hybrid RGS más barato (2026-11-29)

**Tipo:** propuesta de investigación para la siguiente etapa de la tesis (sin código de implementación).
**Objetivo del autor:** reducir el tiempo de aprendizaje y/o el cómputo requerido para denoising de DW-MRI, sin abandonar la auto-supervisión.
**Leído:** [`experiments/tesis_cierre_progreso.md`](../../../experiments/tesis_cierre_progreso.md), [`paper/Sepulveda_dwmri_restormer.tex`](../../../paper/Sepulveda_dwmri_restormer.tex) (Methods y Results completos), [`drcnet_hybrid_rgs/data.py`](../../drcnet_hybrid_rgs/data.py), [`drcnet_hybrid_rgs/model.py`](../../drcnet_hybrid_rgs/model.py), [`drcnet_hybrid_rgs/model2d.py`](../../drcnet_hybrid_rgs/model2d.py), [`drcnet_hybrid_rgs/fit.py`](../../drcnet_hybrid_rgs/fit.py), [`drcnet_hybrid_rgs/reconstruction.py`](../../drcnet_hybrid_rgs/reconstruction.py), [`restormer_hybrid_rgs/model.py`](../../restormer_hybrid_rgs/model.py), [`utils/film_layer.py`](../../utils/film_layer.py), [`utils/orientation_encoder.py`](../../utils/orientation_encoder.py), [`utils/data.py`](../../utils/data.py).
**Complementa (no duplica):** la revisión del mismo día [`2026-11-29_review_thesis_approach.md`](2026-11-29_review_thesis_approach.md), que ya documenta los costos reales del registry, los mecanismos plausibles de la degradación de FA y la recomendación de inferencia estricta. Aquí se cita por sección en vez de repetirla.
**Verificación hecha en esta sesión (solo CPU, scripts de scratch en `/tmp`, sin entrenamiento):** identidades matemáticas del operador leave-one-out en armónicos esféricos y diagnóstico del gradient table de D-Brain sobre los arrays exportados en `tmp/paper_final_k16_dbrain_exports/arrays/`.

---

## 0. Resumen ejecutivo

1. **Hallazgo bloqueante (sección 1).** La tabla de gradientes de D-Brain que usa el pipeline no contiene direcciones de gradiente: los "b-vectors" exportados son, con error $<2\times10^{-6}$, el vector normalizado $(b_{yy},\,2b_{yz},\,b_{zz})$ de una b-matrix. El diseño tensorial resultante tiene número de condición $1.8\times10^{6}$ y el ajuste DTI sobre el GT limpio da FA mediana 1.0 y MD de unidades de mm$^2$/s (físicamente imposible). Esto invalida todas las métricas FA/MD/AD/RD de D-Brain del manuscrito y el condicionamiento FiLM en D-Brain, y cualquier dirección geométrica de esta propuesta depende de corregirlo primero. Es la explicación más probable del "problema de unidades/tabla de gradientes" que la revisión (C1) dejó abierto.
2. **Ranking de direcciones (sección 3), por reducción esperada de cómputo a igual calidad:**
   - **A1. S$^2$-Hybrid:** blind spot sobre la variedad producto $\mathbb{R}^3\times S^2$, con codificación de q-space exactamente SO(3)-equivariante e invariante a permutaciones. Un solo modelo sirve para cualquier $K$ y cualquier $G$, cada pase supervisa todas las direcciones, y la inferencia estricta usa particiones complementarias. Ganancia esperada: de $G N_c N_p$ = 11 520 pases a $P R\approx 8$ pases por dataset ($\gtrsim 100\times$ menos FLOPs) y entrenamiento amortizable entre protocolos.
   - **A2. Operadores espectrales leave-one-out (SH-LOO):** canales geométricos fijos para los backbones diminutos existentes, más un "MP-PCA no lineal" en el dominio SH. Ganancia esperada: 16–48× en inferencia y un modelo para todo $K$/$G$, con riesgo mínimo. Es el fallback de A1.
   - **A3. Cabeza o pérdida consistente con la variedad SPD** (Log-Euclidea / afín-invariante). Cómputo neutro; ataca FA.
   - **A4. Profundidad continua con integradores de grupos de Lie** (Magnus, DEQ/NODE). Ganancia de cómputo incierta (a lo más $\sim1.5\times$ por pase); conexión teórica con Bloch–Torrey.
3. **Deep-dive (sección 4): A1.** Toda la red es función de $(1-M)\odot Y$, de $M$ y de la geometría $Q$, así que la J-invariancia en cada sitio enmascarado se cumple por construcción, para cualquier arquitectura. El ajuste SH por voxel usa pesos exactamente nulos en las entradas enmascaradas. La inferencia promedia solo predicciones ciegas, lo que resuelve la salvedad de J-invariancia en inferencia que hoy reconoce el manuscrito. Plan de 6 semanas, con un MVP de 2 semanas; presupuesto de $\approx$25 GPU-h en T4 ($\approx$50 con margen 2×).

---

## 1. Hallazgo bloqueante: la tabla de gradientes de D-Brain está corrupta

### 1.1 Evidencia (CPU, arrays exportados)

Cómo se encontró: un primer diagnóstico en CPU daba FA$_{GT}>0.3$ en el 99.6 % del ROI, lo cual no es anatómicamente plausible. Al rastrearlo apareció lo siguiente.

| Prueba (sobre `arrays/gt/bvecs`, las 60 DWI) | Resultado |
|---|---|
| Signos de las componentes | $x\in[0,0.994]$, $y\in[-0.816,0.816]$, $z\in[0.003,0.999]$: $x$ y $z$ nunca negativos |
| $\max_g \lvert y_g^2-4x_g z_g\rvert$ | $1.9\times10^{-6}$ (control con vectores unitarios aleatorios: 1.96) |
| Número de condición del diseño DTI de 6 columnas | $1.8\times10^{6}$ (con vectores bien distribuidos: $\approx 2$) |
| DTI OLS sobre el GT limpio (DIPY y ajuste manual) | FA mediana 1.0 (manual: 1.20, autovalores negativos en el 100 % de voxeles), MD mediana $4.3$ mm$^2$/s |

La identidad $y^2=4xz$ es exactamente la firma de $(g_y^2,\,2g_yg_z,\,g_z^2)$ normalizado. [`utils/data.py`](../../utils/data.py) (`DBrainDataLoader.load_gradient_table`) toma las columnas 3–5 del archivo `D_BRAIN_b2500_6_60_HCP_b_matrix.txt` como si fueran $(g_x,g_y,g_z)$ (el comentario del código dice "xy, xz, yz component"). Si el archivo sigue el orden triangular superior con off-diagonales duplicadas, $[b_{xx},\,2b_{xy},\,2b_{xz},\,b_{yy},\,2b_{yz},\,b_{zz}]$ (convención tipo ExploreDTI; *atribución de memoria, no verificada*), las columnas 3–5 son $b\,(g_y^2,\,2g_yg_z,\,g_z^2)$, lo que coincide con lo observado. [`drcnet_hybrid_rgs/run.py`](../../drcnet_hybrid_rgs/run.py) usa ese mismo `gtab` para FiLM (L475–479) y para las métricas DTI (L946–948).

Las direcciones verdaderas no se pueden recuperar de los vectores exportados: la normalización destruye la escala que fija $g_x$. Hace falta el archivo original, que está en S3/Lightning. No se pudo inspeccionar desde local, así que **hay que confirmar el orden de columnas mirando el archivo real**.

### 1.2 Corrección propuesta (Tier 0, no la aplico aquí)

- Reconstruir $g=(\sqrt{b_{xx}},\ \operatorname{sgn}(2b_{xy})\sqrt{b_{yy}},\ \operatorname{sgn}(2b_{xz})\sqrt{b_{zz}})/\sqrt{b}$ con $g_x\ge0$ (la simetría antipodal hace irrelevante el signo global). Si $g_x\approx0$, el signo relativo $g_y g_z$ sale de $\operatorname{sgn}(2b_{yz})$. Alternativa más robusta: ajustar DTI directamente con la b-matrix (filas de diseño $-[b_{xx},b_{yy},b_{zz},2b_{xy},2b_{xz},2b_{yz}]$).
- Tests de aceptación: el diseño DTI tiene número de condición $<10$; sobre el GT limpio, MD mediana en $\sim0.6$–$0.9\times10^{-3}$ mm$^2$/s y FA de WM en $\sim0.4$–$0.8$. El archivo local `tmp/synthetic_data/dbrain_synth_bmatrix.txt` es un placeholder sintético (columnas 0–2 en cero) y **no** sirve como referencia.

### 1.3 Implicaciones

- Todas las cifras FA/MD/AD/RD de D-Brain en las tablas del manuscrito (incluida la "debilidad central" FA-MAE 0.2575 vs 0.0898) son, con alta probabilidad, artefacto de esta tabla. Hay que recalcularlas antes de reinterpretar nada; esto subsume parte de C1 en la revisión.
- La ablación FiLM en D-Brain condicionó sobre un $q_t$ no geométrico: la red recibió un código fijo por volumen, no la dirección física. El resultado "mixto" está confundido.
- **Toda la propuesta geométrica (A1–A3) depende de esta corrección.** Stanford HARDI usa los bvecs de DIPY y en principio no está afectado; igual hay que verificar el marco de referencia (sección 4.3, R6).
- Un primer intento mío de evaluar un operador SH-LOO lineal en D-Brain usó la tabla corrupta y queda **invalidado**; no reporto esos números. Las métricas de imagen no dependen de la geometría. Como verificación del protocolo, recalculé PSNR-ROI = 20.01 dB (input ruidoso) y 28.44 dB (MP-PCA, igual que la tabla).

---

## 2. Diagnóstico del método actual en lenguaje geométrico

### 2.1 Dónde está el costo

Con los costos del registry citados en la revisión (§4.2): DRCNet3D tarda $\approx1.3$ h en entrenar y $\approx34$ min en inferir en D-Brain; Plain-CNN-2D $\approx20$ min en total (el manuscrito dice 8–12 h, lo cual es inconsistente; ver revisión, m1). El costo de inferencia es
$$
C_{\mathrm{RGS}} = G\,N_c\,N_p\; c_K\, N_{\mathrm{vox}},
$$
donde $c_K$ son las MAC por voxel del backbone con $K$ canales. Conteo propio a partir del código: DRCNet3D con $K=16$ da $c_K\approx5.97\times10^{4}$ MAC/voxel (coincide con sus 0.116M parámetros), y el 68 % está en las 4 iteraciones recurrentes del `GatedBlock` a media resolución. Plain-CNN-2D da $c_K\approx1.41\times10^{4}$ MAC/pixel. Para D-Brain, $G N_c N_p=11\,520$, es decir $\approx1.1\times10^{15}$ MAC por dataset con DRCNet3D. Para Stanford, $150\cdot16\cdot23=55\,200$. Además, **cada dataset nuevo exige re-entrenar** (no hay split train/test) y cada $K$ exige otro modelo.

$K$ casi no mueve el costo (revisión §4.2: +14 % de inferencia de $K=5$ a $K=30$). Los factores que dominan son tres: (i) el ensemble, (ii) el re-entrenamiento por dataset o protocolo, y (iii) que cada pase supervisa una sola dirección. Una propuesta de eficiencia debe atacar esos tres, no $K$.

### 2.2 Por qué la red no puede usar la geometría (y qué le hace eso a FA)

El shell de q-space es la esfera $S^2\cong SO(3)/SO(2)$ con identificación antipodal $S(q)=S(-q)$ (es decir, $\mathbb{RP}^2$). El contexto RGS se baraja en cada paso y entra sin b-vectors, de modo que la red es, en esperanza, invariante a permutaciones de las etiquetas de dirección del contexto. Solo puede extraer estadísticas *sin etiqueta* del contexto en cada voxel (media, dispersión, extremos), y ninguna de ellas dice dónde está $q_t$ respecto de la fibra. La componente angular de $\hat y_t$ solo puede salir de los voxeles visibles del propio target. Esto formaliza los mecanismos (b) y (c) de la revisión (§4.1):

- **Contracción hacia $\ell=0$:** el contexto sin etiqueta aporta esencialmente la media esférica (grado $\ell=0$), así que la MSE contrae las componentes $\ell\ge2$, que son las que portan la anisotropía.
- **Incoherencia angular:** cada volumen se reconstruye por separado, con contextos y máscaras independientes, así que los residuos entre direcciones son casi independientes y el ajuste tensorial los ve como ruido angular nuevo. MP-PCA proyecta todas las direcciones a la vez sobre un subespacio de bajo rango, y por eso su salida es angularmente coherente por construcción.

Ambas hipótesis se pueden falsar sin GPU (E0 en la sección 4.7), pero **solo después de corregir la tabla de gradientes**. La cura geométrica es la misma para las dos: predecir el perfil angular completo como una función suave en $S^2$ que conozca la dirección de cada medición.

### 2.3 Herramienta matemática común (la usan A1–A3)

- **Descomposición armónica.** $L^2(S^2)=\bigoplus_{\ell\ge0}\mathcal{H}_\ell$, con $\dim\mathcal{H}_\ell=2\ell+1$. SO(3) actúa irreduciblemente sobre cada $\mathcal{H}_\ell$ mediante las matrices de Wigner $D^\ell(R)$. La simetría antipodal deja solo los $\ell$ pares, así que hasta orden $L$ hay $N_L=(L+1)(L+2)/2$ coeficientes (15 para $L=4$, 28 para $L=6$, 45 para $L=8$).
- **Casimir y Schur.** El Laplace–Beltrami $\Delta_{S^2}=-\mathbf{L}^2$ es el Casimir de $\mathfrak{so}(3)$: el cuadrado del momento angular, el hamiltoniano del rotor rígido cuántico, con autovalor $-\ell(\ell+1)$ en $\mathcal{H}_\ell$. Por el lema de Schur (la descomposición no tiene multiplicidades), **todo operador lineal SO(3)-equivariante en $L^2(S^2)$ es un multiplicador espectral** $\lambda_\ell$ por grado. Equivalentemente, por Funk–Hecke es una convolución zonal $(Tf)(q)=\int k(q\cdot q')f(q')\,dq'$ con $\lambda_\ell=2\pi\int_{-1}^{1}k(u)P_\ell(u)\,du$. Ejemplo: el núcleo de calor $e^{\tau\Delta}=e^{-\tau\mathbf{L}^2}$ (propagador en tiempo imaginario del rotor) tiene $\lambda_\ell=e^{-\tau\ell(\ell+1)}$.
- **Ajuste discreto regularizado.** Con $B_{gj}=Y_j(q_g)$ y $\Lambda=\operatorname{diag}(\ell_j^2(\ell_j+1)^2)$ (Descoteaux et al., 2007),
$$
\hat c=(B^\top B+\lambda\Lambda)^{-1}B^\top y,\qquad H=B(B^\top B+\lambda\Lambda)^{-1}B^\top .
$$
Este ajuste es exactamente equivariante. Si $q_g\mapsto Rq_g$, entonces $B\mapsto BD(R)^\top$, y como $D(R)$ es ortogonal por bloques y conmuta con $\Lambda$, se tiene $\hat c\mapsto D(R)\hat c$. *Verificado numéricamente* ($G=60$, $L=6$, $\lambda=0.006$): $\max\lvert \hat f(q)-\hat f_R(Rq)\rvert=3\times10^{-16}$.
- **Operador leave-one-out exacto.** Se define $W_{tg}=H_{tg}/(1-H_{tt})$ para $g\neq t$ y $W_{tt}=0$. Por Sherman–Morrison (identidad PRESS), $(Wy)_t$ es exactamente la predicción en $q_t$ del ajuste re-hecho **sin** la medición $t$, y $\partial(Wy)_t/\partial y_t\equiv0$ de forma algebraica, no solo numérica. *Verificado:* diferencia con el re-ajuste explícito de $3.9\times10^{-16}$, y perturbar $y_t$ en $+10$ cambia $(Wy)_t$ en exactamente 0.0. Contraejemplo de lo que **no** se debe hacer: usar $Hy$ como canal de entrada filtra $y_{t,i}$ con peso $H_{tt}\approx0.26$ (media medida para $L=6$), y la red puede aprender a invertirlo hasta llegar a la identidad.
- **Variedad producto.** Los datos son un campo sobre $\mathcal{V}\times Q\subset\mathbb{R}^3\times S^2$ (malla de voxeles por esfera muestreada). La simetría física es la acción diagonal $(x,q)\mapsto(Rx+\tau,\,Rq)$ de SE(3) (Müller et al., 2021). Su subgrupo finito $O_h$ (las 48 matrices de permutación con signo) actúa **exactamente** sobre una malla isotrópica, y tanto D-Brain (1.4 mm) como Stanford (2 mm) son isotrópicos. Para modelos 2D por cortes se usa el subgrupo que preserva el eje $z$ salvo signo (16 elementos).

---

## 3. Parte A: direcciones candidatas, ordenadas

**Criterio de orden.** Primario: reducción esperada del costo total por dataset (entrenamiento + inferencia) a igual calidad, entendida como PSNR-ROI a no más de 0.3 dB del Hybrid RGS correspondiente, ponderada por la probabilidad de éxito. Secundario: capacidad de corregir FA, que solo se puede medir tras la sección 1.

| Rango | Dirección | Pases de inferencia por dataset (D-Brain) | Modelos a entrenar | Efecto en FA | Riesgo |
|---|---|---|---|---|---|
| 1 | A1 S$^2$-Hybrid | 11 520 → $PR\approx8$ (pases de "conjunto") | 1 para todo $K$, $G$ y protocolo (+ fine-tune corto) | Alto (coherencia angular + geometría) | Medio |
| 2 | A2 SH-LOO + backbone diminuto | 11 520 → $G\,N_p$=720 o $G P$=240 | 1 para todo $K$ y $G$ | Medio | Bajo |
| 3 | A3 Cabeza/pérdida SPD | Sin cambio (o el de A1 si se combina) | Sin cambio | Alto si el modelo tensorial aplica | Medio–alto |
| 4 | A4 Lie / profundidad continua | Sin cambio en pases; $\le1.5\times$ por pase | Sin cambio | Nulo | Alto |

### A1. S$^2$-Hybrid: blind spot sobre $\mathbb{R}^3\times S^2$ con codificación SO(3)-equivariante del conjunto de direcciones (deep-dive en la sección 4)

- **Idea central.** Generalizar el J-set de Hybrid RGS: en vez de enmascarar solo voxeles de *un* target, se enmascara un subconjunto aleatorio de pares (voxel, dirección) en $\mathcal{V}\times Q$. Las mediciones visibles se codifican como un **conjunto** de pares $(y_g,\bar q_g)$ mediante una proyección SH ponderada por voxel, que es exactamente SO(3)-equivariante, invariante a permutaciones y agnóstica a $G$ y $K$. Un tronco espacial (los backbones existentes) refina el campo SH, y cabezas ligeras por dirección evalúan ese campo en $q_t$ y lo corrigen con el contexto espacial del propio volumen enmascarado.
- **Matemática.** Espacio homogéneo $S^2=SO(3)/SO(2)$; representaciones irreducibles $\mathcal{H}_\ell$; ajuste SH regularizado por el Casimir; acción diagonal de $O_h\subset O(3)$ en $\mathbb{R}^3\times S^2$ con el operador de Reynolds $\frac{1}{|O_h|}\sum_{R}R^{-1}fR$ como simetrización (augmentation y, opcionalmente, test-time averaging); partición de Noise2Self sobre la variedad producto.
- **Por qué reduce cómputo** (detalle en la sección 4.5):
  - *Inferencia.* Un pase predice **todas** las direcciones en sus sitios enmascarados. Con $P$ particiones complementarias y $R$ repeticiones bastan $PR$ pases para todo el dataset, frente a $GN_cN_p$. Con $PR=8$, el costo estimado es $\approx23\,c_K N_{\mathrm{vox}}$ frente a $11\,520\,c_K N_{\mathrm{vox}}$ en D-Brain (troncos tipo DRCNet: $\approx500\times$ en FLOPs; tipo Plain-CNN-2D: $\approx230\times$). En Stanford, $\approx1\,400\times$. Objetivo conservador en wall-clock: $\ge100\times$, y $\ge15\times$ por encima del recorte barato $N_p=1$ que ya existe (revisión §4.2).
  - *Entrenamiento.* Un pase supervisa $p\,G\,|\text{parche}|$ sitios en vez de $p\,|\text{parche}|$. A igual número de MACs hay $\approx10$–$20\times$ más sitios supervisados; como los sitios están correlacionados, la ganancia efectiva esperada es de 2–5× menos épocas hasta la calidad objetivo (hipótesis a medir).
  - *Amortización.* La entrada del tronco tiene $N_L$ canales fijos, independientes de $G$ y $K$. Un solo modelo reemplaza los 10 del barrido de $K$ (5 valores × 2 backbones) y puede aplicarse a otro protocolo zero-shot o con un fine-tune corto. Esa es la palanca de mayor impacto para "reducir el tiempo de aprendizaje" según la revisión (§4.2, punto 5).
- **J-invariancia.** La red completa es función de $((1-M)\odot Y,\,M,\,Q)$, así que la salida en cualquier $(t,i)$ con $M_{i,t}=1$ no depende de $y_{t,i}$, por construcción y para cualquier arquitectura (prueba en la sección 4.3). El ajuste SH usa pesos exactamente cero en las entradas enmascaradas. La inferencia estricta usa solo predicciones ciegas.
- **Riesgos.** Truncamiento SH a $b=2500$ en cruces (Jeurissen et al., 2013, reportan $\sim90\%$ de voxeles de WM con $\ge2$ orientaciones), lo que se mitiga con la cabeza por dirección y un residual de atención zonal. Pérdida de contexto del mismo voxel al enmascarar varias direcciones a la vez. Ajustes por voxel mal condicionados si hay pocas direcciones visibles. Normalización por volumen incompatible con la geometría. Ruido espacialmente correlacionado en datos reales.
- **Trabajo previo más cercano.** Kerkelä y Zhang (2026; GNN invariante a rotaciones con pooling invariante a permutaciones, "train once, deploy anywhere"; *supervisado*, para microestructura). SamRobNODDI (Xiao et al., 2024; representación SH continua más augmentation de muestreo en q-space; supervisado). Goodwin-Allcock et al. (2022) y Kerkelä et al. (2024): CNN esféricas robustas a esquemas de gradiente y con menos datos. Elaldi et al. (IPMI 2021; MIDL 2023): convoluciones $E(3)\times SO(3)$ con pérdida de reconstrucción no supervisada, para deconvolución. Müller et al. (2021): equivarianza conjunta en espacio $p$ y $q$, *formulada en $\mathbb{R}^3\times\mathbb{R}^3$, no en $\mathbb{R}^3\times S^2$*. Noise2Self (Batson y Royer, 2019); Patch2Self y Patch2Self2. **Hueco** (búsqueda limitada, 3 consultas): no encontré trabajos que combinen J-invariancia estricta auto-supervisada, codificación exactamente equivariante de q-space que permita un solo modelo agnóstico al protocolo, e inferencia estricta amortizada en $\mathbb{R}^3\times S^2$.

### A2. Operadores espectrales leave-one-out (SH-LOO) como canales geométricos, y "MP-PCA no lineal"

- **Idea central.** Cambio mínimo sobre Hybrid RGS: sustituir los $K-1$ canales de contexto aleatorios por pocos canales geométricos deterministas calculados con el operador $W$ de la sección 2.3. Para cada target $t$, la entrada es $[\tilde y_t,\ (WY)_t,\ \overline{Y}_{-t}]$: el target enmascarado, la interpolación esférica leave-one-out evaluada en $q_t$ y la media esférica de las demás direcciones. Los tres canales para los $G$ targets se obtienen con **un** producto matricial $G\times G$ por voxel, $O(G^2N_{\mathrm{vox}})$, que son segundos en CPU. Para conservar la diversidad que dio RGS (+3.3 dB sobre la ventana secuencial), en cada paso se recalcula $W^{(\mathcal{S})}$ sobre un subconjunto aleatorio $\mathcal{S}$ de direcciones (sistema de $N_L\times N_L$, costo despreciable). Extensión "MP-PCA no lineal": regresión kernel ridge en $S^2$ con núcleo zonal (de calor o de Funk–Hecke aprendido), cuyo leave-one-out también tiene forma cerrada con la misma identidad del hat-matrix. Es un Patch2Self no lineal y geométrico sin entrenamiento iterativo.
- **Matemática.** Lema de Schur, Funk–Hecke, núcleo de calor en $S^2$ y la identidad PRESS de suavizadores lineales. La hipótesis de variedad de baja dimensión del perfil angular se refleja en $\operatorname{tr}H\approx15.8$ grados de libertad efectivos para $L=6$ y $G=60$ (medido), que juega el papel del rango de Marchenko–Pastur en MP-PCA.
- **Por qué reduce cómputo.** El contexto es determinista y usa las $G-1$ direcciones, así que $N_c$ desaparece: los pases por dataset bajan de 11 520 a $G N_p$=720 (16×) o $GP$=240 con máscaras complementarias estrictas (48×). Los canales de entrada son 3 fijos, de modo que un modelo sirve para todo $K$ y $G$. Plain-CNN-2D pasa de $1.41\times10^4$ a $1.04\times10^4$ MAC/pixel. El costo de entrenamiento por paso es igual al de RGS.
- **J-invariancia.** $(WY)_t$ excluye $y_t$ completo porque la diagonal es exactamente cero (la cancelación es algebraica). Los voxeles visibles del target están permitidos, igual que hoy. Prohibido usar $H$ en lugar de $W$.
- **Riesgos.** Un prior lineal SH puede ser demasiado suave a $b=2500$. Si la red no llega a usarlo, el resultado es "RGS con menos canales" y podría bajar PSNR. Al ser determinista se pierde parte del efecto de augmentation; los subconjuntos aleatorios lo mitigan.
- **Trabajo previo.** Descoteaux et al. (2007); Patch2Self y Patch2Self2 (regresión lineal entre volúmenes; P2S2 reduce el costo con sketching); MP-PCA (Veraart et al., 2016, *no verificado en esta sesión*); identidad PRESS (Allen, 1974, *no verificado*).

### A3. Cabeza o pérdida consistente con la variedad SPD (FA como objetivo de diseño)

- **Idea central.** Añadir a la salida de A1 una rama que prediga, por voxel, $(\log S_0,\,A)$ con $A\in\operatorname{Sym}(3)$ y $D=\exp(A)$ (parametrización Log-Euclidea, SPD garantizado). La predicción tensorial $S_0\exp(-b\,q_t^\top Dq_t)$ se mezcla con la predicción libre mediante una compuerta aprendida y se supervisa con la misma MSE enmascarada. Regularizador sin datos: energía de Dirichlet del campo tensorial, $\sum_{i\sim j}\lVert\log D_i-\log D_j\rVert_F^2$, o su versión afín-invariante $\lVert\log(D_i^{-1/2}D_jD_i^{-1/2})\rVert_F^2$. Opcional: pérdida consciente del sesgo Rician (revisión §4.3.1): como $\mathbb{E}[y^2\mid A]=A^2+2\sigma^2$, se entrena $\hat y^2$ contra $y^2-2\hat\sigma^2$.
- **Matemática.** $\mathrm{Sym}^+(3)\cong GL(3)/O(3)$ es un espacio simétrico riemanniano. La métrica afín-invariante (Pennec et al., 2006) y la Log-Euclidea (Arsigny et al., 2006) son ambas *no verificadas en esta sesión*. La anisotropía geodésica $\mathrm{GA}(D)=d(D,\det(D)^{1/3}I)$ (Fletcher y Joshi, 2007, verificada) es la versión "multiplicativa" de FA. Preservar la geometría del campo tensorial preserva la anisotropía.
- **Cómputo.** Neutro (+<5 %: cabeza de 7 canales y una exponencial matricial $3\times3$ en forma cerrada). Si se combina con A1, no añade pases.
- **J-invariancia.** Solo es segura en el **modo A** de A1, donde todas las salidas de un pase son función de $(1-M)\odot Y$. En el Hybrid RGS actual, ajustar un tensor con las *salidas* de otras direcciones para predecir $t$ **filtra** $y_t$, porque esas salidas pudieron ver $t$ como contexto. Es una trampa concreta que hay que evitar.
- **Riesgos.** El modelo tensorial está mal especificado en cruces (Jeurissen et al., 2013). Optimizar algo parecido a la métrica de evaluación es circular. Hay que mantener la rama libre y medir también métricas no tensoriales (CSD, ODF).
- **Trabajo previo.** SPDNet (Huang y Van Gool, 2017, *no verificado*); Riemannian batch norm (Brooks et al., 2019, *no verificado*); SDnDTI (Tian et al., 2022; usa el modelo tensorial para sintetizar repeticiones auto-supervisadas); Fletcher y Joshi (2007).

### A4. Profundidad continua con integradores de grupos de Lie (la matemática favorita, honestamente evaluada)

- **Idea central.** El bucle de 4 iteraciones del `GatedBlock` con pesos compartidos ya es la discretización de un flujo $\dot h=F_\theta(h,x)$. Opciones: (i) DEQ, punto fijo con memoria $O(1)$ en profundidad; (ii) NODE con paso adaptativo y parada temprana por voxel o parche; (iii) si el estado vive en una variedad, integradores que la preserven. Por ejemplo, un flujo tensorial $\dot D=AD+DA^\top$ tiene solución $D(t)=g(t)D_0g(t)^\top$ con $\dot g=Ag$ en $GL(3)$, y la expansión de Magnus $g=\exp(\Omega)$, $\Omega=\int A+\tfrac12\iint[A,A]+\dots$ preserva SPD a cualquier orden de truncamiento (métodos RKMK y Magnus).
- **Conexión física genuina.** La señal de difusión la genera la ecuación de Bloch–Torrey, $\partial_t m=-i\gamma\,\mathbf{g}(t)\!\cdot\!\mathbf{x}\,m+\nabla\!\cdot(D\nabla m)$, una ecuación tipo Schrödinger con hamiltoniano dependiente del tiempo. Su expansión de Magnus o de cumulantes da al primer orden la forma $b$-matrix y DTI, y a órdenes superiores DKI. Es la misma matemática de la tesis de licenciatura del autor, pero es relevante sobre todo para **multi-shell**; en single-shell se reduce a las bases SH y tensorial de A1 y A3.
- **Cómputo, con honestidad.** Por conteo, el `GatedBlock` es el 68 % de las MAC de DRCNet3D. Reducir de 4 a $\approx2$ iteraciones en promedio con parada adaptativa recortaría $\approx34$ % por pase ($\le1.5\times$). No reduce el número de pases ni de modelos. Los NODE suelen *aumentar* el wall-clock por el número de evaluaciones de función. Ganancia neta esperada entre 0.7 y 1.5×.
- **J-invariancia.** Neutra: cualquier función de la entrada enmascarada sirve.
- **Riesgos.** Altos: inestabilidad del DEQ, costo del NODE, poca ganancia en single-shell.
- **Trabajo previo.** Iserles et al. (Acta Numerica, 2000, verificado); Celledoni et al. (EJAM, 2021, verificado); Blanes et al. (Magnus, Phys. Rep. 2009, *no verificado*); Chen et al. (NODE, 2018) y Bai et al. (DEQ, 2019), *no verificados*; Torrey (1956) y Jensen et al. (DKI, 2005), *no verificados*. **Recomendación:** dejarla como sección teórica o de discusión (o como capítulo para multi-shell), no como palanca de cómputo.

### Descartadas para el objetivo de cómputo (útiles como evaluación o baseline)

- **Pérdidas de homología persistente** (Hu et al., 2019; Clough et al., 2020; clDice, Shit et al., 2021; todas *no verificadas*): el diagrama de persistencia sobre volúmenes 3D aumenta el costo por paso. Se proponen solo como **métrica** de evaluación (números de Betti de máscaras de WM umbralizadas por FA o de tractos), y solo después de la sección 1.
- **Convoluciones completas e3nn o $\mathbb{R}^3\times\mathbb{R}^3$** (Müller et al., 2021; e3nn, Geiger y Smidt, 2022): según Elaldi et al. (2023), las capas de Müller son intratables para volúmenes dMRI grandes. Los productos tensoriales de Clebsch–Gordan sobre $128^2\times96$ voxeles no caben en el presupuesto T4. A1 obtiene la equivarianza en q-space de forma exacta y barata con la proyección SH, y deja la parte espacial a backbones estándar más augmentation con $O_h$.
- **Denoisers de difusión generativa** (DDM2, ICLR 2023; Di-Fusion, ICLR 2025): más caros. Valen como baseline reciente, con costo publicado si no se pueden correr.

---

## 4. Parte B: deep-dive en A1 (S$^2$-Hybrid)

### 4.1 Formulación

Notación consistente con el manuscrito (`tab:notation`), con estas extensiones:

| Símbolo | Definición |
|---|---|
| $G,\ y_g,\ t,\ K$ | Como en el manuscrito. $K$ pasa a ser un **hiperparámetro de muestreo** (tamaño del subconjunto de direcciones por muestra), no de arquitectura |
| $\mathcal{V}$ | Malla de voxeles del parche (o del volumen en inferencia); $i\in\mathcal{V}$ |
| $\mathcal{S}\subseteq\{1,\dots,G\}$, $\lvert\mathcal{S}\rvert=K$ | Direcciones de la muestra; con $K=G$ entran todas |
| $\bar q_g=[q_g,\ b_g/1000]$ | Metadatos con $b$ **absoluto** en ms/μm$^2$. El código actual usa $b_g/b_{\max}$ por dataset ([`data.py`](../../drcnet_hybrid_rgs/data.py), L359), que vale 1 en ambos datasets y borra la diferencia entre $b=2500$ y $b=2000$ |
| $M\in\{0,1\}^{\mathcal{V}\times\mathcal{S}}$ | Máscara en la variedad producto, con $M_{i,g}=1$ = **enmascarado** (convención del manuscrito; el código actual usa la inversa, `mask=1` visible, en [`data.py`](../../drcnet_hybrid_rgs/data.py) L326 y `1 - mask` en [`fit.py`](../../drcnet_hybrid_rgs/fit.py) L25). La $m$ del manuscrito es $M_{\cdot,t}$ en el modo T |
| $\mathcal{J}=\{(t,i):M_{i,t}=1\}$ | J-set supervisado |
| $C_t$ | En el modo T, $C_t=\mathcal{S}\setminus\{t\}$ (como en el manuscrito) |
| $L,\ N_L,\ B,\ \Lambda,\ \lambda$ | Orden SH par, número de coeficientes, base, penalización de Laplace–Beltrami y su peso |
| $P,\ R,\ b_s$ | Número de particiones complementarias, repeticiones en inferencia y tamaño de bloque espacial del patrón de máscara |

**Modos de máscara.**
- **Modo T** (target, generaliza exactamente Hybrid RGS): un único $t\in\mathcal{S}$, $M_{i,t}\sim\mathrm{Bern}(p)$ y $M_{i,g}=0$ para $g\neq t$. Sirve para aislar el efecto de la geometría con el J-set del paper intacto.
- **Modo A** (todas las direcciones): en cada voxel, una partición aleatoria de $\mathcal{S}$ en $P$ grupos, enmascarando uno, de modo que $\Pr(M_{i,g}=1)=1/P=p$. Todas las direcciones de la muestra son targets.
- **Modo S** (estructurado): el patrón de partición es constante sobre bloques espaciales de lado $b_s$. Con $b_s=1$ se obtiene Noise2Self 4D a nivel de voxel. Con $b_s=$ volumen completo, cada dirección enmascarada desaparece en todo el volumen y se recupera **un Patch2Self no lineal y geométrico** (J-invariancia volumétrica). El parámetro $b_s$ interpola entre Patch2Self y Self2Self, y además sirve contra ruido espacialmente correlacionado.

**Paso 1: codificación del conjunto (no aprendida, geométrica).** Para cada voxel, ajuste SH ponderado solo con las entradas visibles:
$$
c_i=\big(B_{\mathcal{S}}^\top\bar M_iB_{\mathcal{S}}+\lambda\Lambda\big)^{-1}B_{\mathcal{S}}^\top\bar M_i\,\tilde y_i,\qquad \bar M_i=\operatorname{diag}(1-M_{i,g})_{g\in\mathcal{S}},\quad \tilde y_i=((1-M_{i,g})\,y_{g,i})_{g\in\mathcal{S}}.
$$
Es invariante a permutaciones de $\mathcal{S}$, agnóstico a $G$ y $K$, y SO(3)-equivariante ($c_i\mapsto D(R)c_i$). Se le añaden canales de confianza: el número de direcciones visibles y el residuo del ajuste sobre las visibles. *Implementación eficiente:* un banco de $Q$ patrones de partición precalculados, cada uno con su pseudo-inversa $N_L\times K$. A cada voxel se le asigna un patrón al azar, independiente de los datos, y el ajuste se reduce a un gather más $N_L K$ MAC por voxel ($\approx1.7\times10^3$ para $L=6$ y $K=60$). Así se evitan $10^6$ sistemas $N_L\times N_L$ por paso.

**Paso 2: tronco espacial.** $F_\theta:\mathbb{R}^{N_L+2}\to\mathbb{R}^{N_L}$, aplicado al campo $c$ sobre $\mathcal{V}$. Puede ser cualquier backbone existente cambiando solo los canales de entrada y salida: `DenoiserNet(input_channels=N_L+2, output_channels=N_L)`, `DenoiserNet2D(...)` o `Restormer3D(inp_channels=..., out_channels=...)`. Produce $\hat c_i$, el perfil angular refinado como función continua en $S^2$.

**Paso 3: cabezas por dirección.** Para cada $t\in\mathcal{S}$, la evaluación es $\hat s_{t,i}=\sum_j\hat c_{i,j}Y_j(q_t)$, una síntesis de $N_L$ MAC. Un encoder compartido $\phi_\theta$ (2 capas, 8 canales) aplicado a $[\tilde y_t,\,1-M_{\cdot,t}]$ da $h_t$, la vía Self2Self con el contexto espacial de la propia dirección. La cabeza ligera $g_\theta$, condicionada por FiLM sobre $\bar q_t$ ([`utils/film_layer.py`](../../utils/film_layer.py), con `cond_dim=4`), produce
$$
\hat y_{t,i}=g_\theta\big(\hat s_{t,\cdot},\,h_t,\,\bar q_t\big)_i .
$$
Aquí FiLM tiene un papel bien definido: la red sabe en qué dirección está evaluando y el tronco conoce la geometría completa a través de los coeficientes SH.

**Paso 2b opcional: residual de atención zonal.** $a_{t,i}=\sum_{g\in\mathcal{S}\setminus\{t\}}\operatorname{softmax}_g\big(\kappa_\psi(\lvert q_t\cdot q_g\rvert,b_t,b_g)\big)\,v_\theta(h_{g})_i$. Los pesos dependen solo de la distancia geodésica antipodal, de modo que son invariantes a SO(3) y equivariantes a permutaciones. Captura contenido angular por encima de $L$ y es la versión aprendida, no lineal, de la convolución zonal de la sección 2.3.

### 4.2 Diagrama de arquitectura

```mermaid
flowchart TD
  A["Adquisicion: volumenes y_g, g = 1..G, con b-vectores q_g en S2"] --> B["Muestreo: subconjunto S de K direcciones, parche espacial, rotacion R en O_h aplicada al parche y a los q_g"]
  B --> C["Particion J en R3 x S2: mascara M por voxel y direccion, fraccion p = 1/P, patron por bloques b_s"]
  C --> D["Conjunto enmascarado: (1 - M) * y_g, M_g, qbar_g para g en S"]
  D --> E["Ajuste SH enmascarado por voxel, orden L, regularizacion Laplace-Beltrami: c_i con N_L coeficientes"]
  D --> F["Encoder por direccion phi con pesos compartidos: h_g"]
  E --> G["Tronco espacial F_theta: Plain-CNN-2D o DRCNet3D sobre el campo SH"]
  G --> H["Campo SH refinado c_hat_i: perfil angular continuo por voxel"]
  H --> I["Evaluacion en q_t: s_hat_t,i = suma_j c_hat_i,j Y_j(q_t)"]
  F --> J["Cabeza ligera por direccion g_theta con FiLM sobre qbar_t"]
  I --> J
  J --> K["Prediccion y_hat_t,i para todo t en S"]
  K --> L["Perdida: MSE solo en sitios con M_i,t = 1"]
```

```mermaid
flowchart LR
  A["Volumen completo con las G direcciones"] --> B["Para r = 1..R: particion aleatoria de cada columna angular en P grupos"]
  B --> C["Para k = 1..P: M = 1 en el grupo k de cada voxel"]
  C --> D["Un pase de S2-Hybrid sobre todas las direcciones"]
  D --> E["Conservar la salida solo en sitios con M = 1"]
  E --> F["Promedio sobre r: cada sitio recibe exactamente R predicciones ciegas"]
```

### 4.3 Argumento exacto de J-invariancia (restricción dura)

**Proposición 1 (entrenamiento).** Sea $\Phi_\theta(\tilde Y,M,Q)$ la red completa (pasos 1–3 y 2b), con $\tilde Y=(1-M)\odot Y_{\mathcal{S}}$, y supongamos que $M$ y $Q$ se generan independientemente de $Y$. Entonces, para todo $(t,i)\in\mathcal{J}$ y todo par $Y,Y'$ que difieran solo en la entrada $(t,i)$, se cumple $\Phi_\theta(\tilde Y,M,Q)_{t,i}=\Phi_\theta(\tilde Y',M,Q)_{t,i}$.

*Prueba.* Como $M_{i,t}=1$, $\tilde Y_{t,i}=(1-1)\,y_{t,i}=0=\tilde Y'_{t,i}$, y todas las demás entradas coinciden, así que $\tilde Y=\tilde Y'$. Además $M$ y $Q$ no dependen de $Y$. Como $\Phi_\theta$ es función solo de $(\tilde Y,M,Q)$, las salidas coinciden. $\square$

Esto cumple la definición `eq:j-invariance-definition` del manuscrito en *todos* los sitios de $\mathcal{J}$ a la vez, para cualquier arquitectura. Los J-bloques $\{(t,i)\}$ son disjuntos, y la pérdida es la suma estándar de Noise2Self sobre una partición aleatoria independiente de $Y$, que es válida en esperanza sobre máscaras (revisión §4.3, punto 4).

**Proposición 2 (inferencia estricta).** Con $P$ particiones complementarias por repetición, el estimador
$$
\hat y_{g,i}=\frac1R\sum_{r=1}^{R}\Phi_\theta\big((1-M^{(r,k_r(g,i))})\odot Y,\ M^{(r,k_r(g,i))},\ Q\big)_{g,i},
$$
donde $k_r(g,i)$ es el único pase de la repetición $r$ en que $(g,i)$ está enmascarado, es una suma de términos que no dependen de $y_{g,i}$. Por lo tanto es **J-invariante voxel a voxel y dirección a dirección** (partición en singletons). Esto sustituye el ensemble completo `eq:inference-ensemble`, que el manuscrito reconoce como no estrictamente J-invariante. Corolario útil: bajo independencia del ruido y media cero, $\lVert\hat y-y\rVert^2$ evaluado en todos los sitios estima $\lVert\hat y-x\rVert^2+\lVert y-x\rVert^2$, lo que da una **pérdida de validación sin referencia** para Stanford. Con ruido Rician hay un término de sesgo, así que sirve para ordenar modelos, no como MSE absoluto.

**Requisitos de implementación** (cada uno con su test):
- **R1. Pesos exactamente cero.** El ajuste SH usa $\bar M_i$ con ceros exactos, no pesos pequeños. Test: perturbar $y_{t,i}$ en sitios enmascarados y comprobar que $\Phi_{t,i}$ no cambia a precisión de máquina, y que $\partial\Phi_{t,i}/\partial y_{t,i}=0$ por autograd. Se hace sobre $Y$ *antes* de enmascarar, para probar el pipeline completo.
- **R2. Normalización.** Prohibidas las estadísticas por volumen calculadas sobre $Y$ sin enmascarar *dentro* del forward. Las constantes globales calculadas una sola vez (min–max por volumen, $\hat\sigma$) inducen una fuga escalar de orden $O(1/N_{\mathrm{vox}})$, que se documenta. En D-Brain la normalización usa el GT, así que no hay fuga.
- **R3. Sin BatchNorm.** Dos parches solapados en el mismo batch pueden tener $(t,i)$ enmascarado en uno y visible en el otro, y las estadísticas del batch mezclarían $y_{t,i}$. DRCNet (PReLU) y Restormer (LayerNorm por posición) ya cumplen; hay que mantenerlo.
- **R4. Modo T.** El contexto excluye $t$ completo y el target va enmascarado. Si se usa un canal SH-LOO (A2), tiene que ser $W$, nunca $H$.
- **R5. Inferencia.** Solo el estimador de la Proposición 2. Test: cada sitio recibe exactamente $R$ predicciones, todas de pases en que estaba enmascarado.
- **R6. Augmentation con $O_h$.** Se rota el parche y los $q_g$ con la misma $R$, lo cual exige b-vectors en el marco de voxeles (convención FSL y signo de $x$ según el determinante de la affine). Test sobre el GT limpio, tras la sección 1: con datos rotados y bvecs rotados, FA idéntica y V1 rotado de forma consistente.
- **R7. Supuestos de ruido.** La identidad de riesgo requiere independencia condicional entre el ruido de $(t,i)$ y el de todas las entradas visibles. En D-Brain sintético se cumple (i.i.d. por voxel y volumen). En Stanford, la independencia entre direcciones es plausible (adquisiciones separadas), pero puede haber correlación espacial; se usa el modo S con $b_s\ge2$ y se reporta la sensibilidad a $b_s$. El minimizador bajo Rician es la media con piso de ruido (revisión §4.3.1), y la variante de la pérdida Rician-aware lo corrige.

### 4.4 Objetivo de entrenamiento

$$
\mathcal{L}(\theta)=\mathbb{E}_{\mathcal{S},M,R,\text{parche}}\Big[\frac{1}{\lvert\mathcal{J}\rvert}\sum_{(t,i)\in\mathcal{J}}\rho\big(\hat y_{t,i}-y_{t,i}\big)+\alpha\,\frac{1}{\lvert\mathcal{J}\rvert}\sum_{(t,i)\in\mathcal{J}}\rho\big(\hat s_{t,i}-y_{t,i}\big)\Big],\qquad \rho(u)=u^2 .
$$

- El segundo término es supervisión profunda del tronco SH. También es J-invariante, porque $\hat s$ es función de la entrada enmascarada, y empuja a que el perfil angular por sí solo sea predictivo, es decir, a la coherencia angular. Valor sugerido $\alpha\in[0.1,0.5]$.
- **Variante Rician-aware**, como ablación: $\rho\big(\hat y_{t,i}^2-(y_{t,i}^2-2\hat\sigma^2)\big)$. La identidad de Noise2Self vale para la "observación" $y^2-2\sigma^2$, que es una medición insesgada de $A^2$ con ruido independiente entre sitios. $\hat\sigma$ es un escalar global (fondo o estimador PCA).
- Muestreo por paso: $K\sim\mathcal{U}\{K_{\min},G\}$ ("angular dropout", conserva la idea RGS y entrena la robustez a protocolos escasos), modo A con probabilidad $1-\pi_T$ y modo T con $\pi_T$ (currículo: $\pi_T$ de 0.5 a 0), $R\sim\mathcal{U}(O_h)$ y $p=1/P$ con $P\in\{3,4\}$ para que coincida con la inferencia.
- Optimizador y esquema progresivo como en el paper (Adam $4.5\times10^{-4}$, parches progresivos). Selección del checkpoint por la pérdida enmascarada en máscaras frescas (validación J-invariante), no por la pérdida de entrenamiento.

### 4.5 Inferencia y modelo de costo

Algoritmo: el segundo diagrama, con $P$ particiones complementarias por voxel y $R$ repeticiones, sobre el volumen completo (con tiles en 3D si hace falta) y con todas las $G$ direcciones. Las cabezas se procesan en bloques de direcciones para acotar la memoria.

**Costo por pase** (MAC por voxel; conteo propio a partir del código, a confirmar con `torch.utils.flop_counter.FlopCounterMode`, disponible en el torch 2.11 instalado):

| Componente | DRCNet3D | Plain-CNN-2D |
|---|---|---|
| Hybrid RGS, un pase con $K=16$ ($c_K$) | $5.97\times10^4$ | $1.41\times10^4$ |
| Tronco S$^2$, $L=6$ ($N_L=28$ entrada y salida) | $\approx9.4\times10^4$ | $\approx2.5\times10^4$ |
| Ajuste SH con banco de patrones ($N_LG$, $G=60$) | $1.7\times10^3$ | $1.7\times10^3$ |
| Cabezas ($G\times\sim1.3\times10^3$, $G=60$) | $\approx7.8\times10^4$ | $\approx6\times10^4$ |
| **Total por pase S$^2$** | $\approx1.74\times10^5$ ($2.9\,c_K$) | $\approx8.7\times10^4$ ($6.2\,c_K$) |

**Por dataset:**
$$
\frac{C_{\mathrm{RGS}}}{C_{S^2}}=\frac{G\,N_c\,N_p\,c_K}{P\,R\,(c_{\mathrm{fit}}+c_{\mathrm{trunk}}+G\,c_{\mathrm{head}})}.
$$
- D-Brain con $PR=8$: $11\,520/23\approx500\times$ (tronco DRCNet) y $11\,520/50\approx230\times$ (tronco Plain).
- Stanford ($G=150$, $N_p=23$): $55\,200/39\approx1\,400\times$ (DRCNet).
- Frente al recorte barato ya medido ($N_p=1$: 960 pases, 26.85 dB, $\approx7\times$ más barato en wall-clock; revisión §4.2): todavía $\approx20$–$40\times$ en FLOPs ($960/49$ a $960/23$).
- *Supuestos:* las cabezas cuestan $\le1.3\times10^3$ MAC/voxel/dirección y no hay sobrecosto por llamadas de Python ni movimiento de memoria. En una T4 las convoluciones 3D con pocos canales están limitadas por memoria (el registry implica $\approx1$ TFLOP/s efectivo), así que el claim es "$\ge100\times$ en wall-clock" y se mide.

**Entrenamiento:** sitios supervisados por MAC, $\dfrac{G\,c_K}{c_{\mathrm{trunk}}+Gc_{\mathrm{head}}+c_{\mathrm{fit}}}\approx20\times$ (DRCNet) o $\approx10\times$ (Plain) en D-Brain. Los sitios del mismo voxel están muy correlacionados, así que la hipótesis cuantitativa es **2–5× menos épocas** para llegar al mismo PSNR-ROI. Costo por dataset nuevo: con RGS, $T_{\mathrm{train}}+T_{\mathrm{infer}}$ ($\approx1.9$ h con DRCNet3D, $\approx20$ min con Plain-CNN-2D); con S$^2$, solo $T_{\mathrm{infer}}$ (segundos a $\sim1$ min) si es zero-shot, o $T_{\mathrm{ft}}+T_{\mathrm{infer}}$ con $T_{\mathrm{ft}}\le10\%\,T_{\mathrm{train}}$ como objetivo.

### 4.6 Integración con el pipeline

- **Prerrequisito (fuera de esta propuesta):** corregir `DBrainDataLoader.load_gradient_table` en [`utils/data.py`](../../utils/data.py) (sección 1.2) y recalcular las métricas tensoriales de todos los brazos con el protocolo P0 de la revisión.
- **Paquete nuevo `src/s2_hybrid/`,** con la misma estructura que `drcnet_hybrid_rgs/` para reusar [`experiments/driver.py`](../../../experiments/driver.py) y el registry:
  - `geometry.py`: base SH par (`dipy.reconst.shm.real_sh_descoteaux(sh_order_max, theta, phi, legacy=False)` y `sph_harm_ind_list`, verificadas en DIPY 1.12.1), $\Lambda$, operador $W$, banco de patrones y pseudo-inversas, ajuste enmascarado en torch, y el grupo $O_h$ (o el subgrupo 2D) actuando sobre parches (`torch.rot90`/`flip`) y sobre los b-vectors.
  - `data.py`: reusa `compute_valid_patch_coords` de [`drcnet_hybrid_rgs/data.py`](../../drcnet_hybrid_rgs/data.py). **Cambio de interfaz:** `__getitem__` devuelve `(y_masked_set[K,...], M_set[K,...], y_noisy_set[K,...], qbar_set[K,4])` en lugar de `(x_masked, mask, noisy_target_volume, orientation_info)`. Usa la convención $M=1$ enmascarado y $b$ absoluto.
  - `model.py`: el envoltorio `S2Hybrid(trunk, L, head)` sobre `DenoiserNet`, `DenoiserNet2D` o `Restormer3D` sin modificarlos (solo cambian los canales de entrada y salida).
  - `fit.py`: generaliza `_masked_mse` a tensores $(B,K,\dots)$ con `masked_sites = M` y añade la variante Rician-aware.
  - `reconstruction.py`: `reconstruct_dwis_s2_partition(model, data, bvecs, bvals, P, R, seed, dir_chunk)`, que sustituye a `reconstruct_dwis_rgs`.
  - `run.py` y `config.yaml` con perfiles `dbrain` y `stanford`, y overrides con el prefijo `dbrain.` según [`experiments/AGENTS.md`](../../../experiments/AGENTS.md).
- **Se reusan sin cambios:** [`utils/film_layer.py`](../../utils/film_layer.py) (en la cabeza), `paper_eval/dti_metrics.py`, `paper_eval/csd_fixels.py` y `utils/eval_protocol.py` (tras P0). [`utils/orientation_encoder.py`](../../utils/orientation_encoder.py) queda obsoleto en esta ruta: la proyección SH lo reemplaza con una codificación geométricamente correcta.
- Contador de FLOPs (`FlopCounterMode`) y tiempos por fase registrados en el registry (`flops_per_pass`, `passes_per_dataset`, `sec_to_target`).

### 4.7 Plan experimental

**E0 (CPU, semana 1, bloqueante).**
- (a) Corregir la tabla y recalcular FA/MD/AD/RD de los arrays exportados (noisy, MP-PCA, P2S, DRCNet3D, Restormer3D) con el protocolo P0 de la revisión: DTI nativo, b0 idénticos, MD en mm$^2$/s, FA con signo y estratificado en WM (FA$_{GT}>0.3$) frente al resto.
- (b) Baseline SH-LOO lineal (operador $W$, segundos) en D-Brain y Stanford, barriendo $L\in\{2,4,6,8\}$ y $\lambda$.
- (c) Falsar la sección 2.2: cociente de potencia SH por grado $E_\ell(\text{método})/E_\ell(\text{GT})$ en WM (si es $<1$ en $\ell\ge2$, hay contracción) y espectro del residuo por grado (energía repartida en $\ell$ altos, incoherencia), para RGS, MP-PCA y P2S. El script de scratch de esta sesión ya implementa ambos y solo hay que volver a correrlo con la tabla corregida.
- (d) Prototipos en CPU: tests R1–R5 y conteo de FLOPs.

**E1 (geometría sola).** Modo T de S$^2$ frente a Hybrid RGS, con el mismo backbone (Plain-CNN-2D primero, DRCNet3D después), $K=16$ y el mismo presupuesto. Aísla el efecto de la geometría con el J-set intacto.

**E2 (amortización del J-set).** Modo A frente a modo T: curvas de PSNR-ROI contra wall-clock y contra épocas. El GT se usa solo para *reportar* las curvas, nunca para seleccionar.

**E3 (Pareto de inferencia).** S$^2$ estricto con $P\in\{3,4,5\}$ y $R\in\{1,2,4\}$, frente a RGS en la grilla $(N_c,N_p)$ ya corrida, más el estimador estricto de RGS (`eq:strict-masked-inference`) para separar el efecto "estricto" del efecto "geométrico".

**E4 (un modelo para todo).** Entrenar una sola vez con $K$ aleatorio y evaluar sub-protocolos $G'\in\{15,30,45,60\}$ (submuestreo uniforme y aleatorio de direcciones) contra los 10 modelos RGS existentes de $K\in\{5,10,16,24,30\}$. Da la curva de eficiencia de muestra frente al número de gradientes disponibles.

**E5 (transferencia).**
- Stanford→D-Brain zero-shot y con fine-tune de $\{0,5,20,50\}$ épocas, **evaluable con GT**.
- D-Brain→Stanford, con la pérdida de validación J-invariante y métricas sin referencia: R$^2$ de validación cruzada de DTI y CSD, como en Patch2Self y Di-Fusion.
- Transferencia de ruido: entrenar con $\sigma=0.1$ y probar con $\sigma\in\{0.05,0.15,0.20\}$.

**E6 (ablaciones, con Plain-CNN-2D por costo).** $L$; con y sin atención zonal; con y sin $O_h$; con y sin la vía $h_t$; $p$; $b_s\in\{1,2,4,\text{volumen}\}$ (el extremo volumen es el límite Patch2Self); **control de geometría equivocada** con b-vectors barajados, que debería degradar FA hacia el nivel RGS y es el test de que la geometría se usa; pérdida Rician-aware; normalización global frente a por volumen; ruido sintético con $\sigma$ físico común definido por el SNR del b0 (revisión M5), además del protocolo legacy para comparabilidad.

**E7 (robustez).** Tres semillas en las filas principales y barrido de $\sigma$ del modelo final.

**Baselines:** noisy, MP-PCA, Patch2Self (DIPY OLS), Patch2Self2 (CPU), SH-LOO lineal (nuevo), Hybrid RGS (DRCNet3D y Plain-CNN-2D con $K=16$, en sus variantes de 192 pases, $N_p=1$ y estricta), MD-S2S (tras su re-run). DDM2 o Di-Fusion entran con costo publicado si no caben en el presupuesto.

### 4.8 Métricas de costo a reportar

- Parámetros; MAC y FLOPs por pase (`FlopCounterMode`); pases por dataset; FLOPs y wall-clock totales de inferencia; VRAM pico.
- GPU-h de entrenamiento; **tiempo hasta calidad** (TTQ), definido como el wall-clock hasta PSNR-ROI $\ge$ (PSNR-ROI de RGS DRCNet3D $-0.3$ dB) en D-Brain con $\sigma=0.1$, con el umbral recalibrado tras P0; épocas hasta el plateau (mejora $<0.5\%$ en 10 épocas); sitios supervisados por segundo.
- **Costo por dataset nuevo** (entrenamiento más inferencia) en zero-shot, con fine-tune y desde cero.
- Eficiencia de muestra: PSNR-ROI y FA-MAE de WM frente a $G'$ disponibles y frente a épocas.
- En Stanford: pérdida de validación J-invariante frente al presupuesto de fine-tune.
- Tiempos de CPU de P2S, P2S2 y MP-PCA en la misma máquina, porque esa es la vara real de eficiencia (revisión §4.2).

### 4.9 Presupuesto de cómputo (una T4 de 15 GB en Lightning AI)

Estimaciones a partir del registry citado en la revisión (Plain-CNN-2D $\approx15$ min de entrenamiento, DRCNet3D $\approx1.3$ h), suponiendo que una época de S$^2$ cuesta $\le2\times$ una de RGS. **Esa suposición se verifica en la semana 1 y es gate.**

| Bloque | Corridas | GPU-h |
|---|---|---|
| E1 | 2 Plain + 1 DRCNet3D | $\approx2$ |
| E2 | Modo A: 2 Plain + 1 DRCNet3D, con curvas | $\approx3$ |
| E3 | Solo inferencia (grilla P×R + RGS estricto) | $\approx1$ |
| E4 | Evaluación de sub-protocolos (sin entrenar) | $\approx0.5$ |
| E5 | 4 fine-tunes × 2 direcciones + 1 desde cero en Stanford | $\approx4$ |
| E6 | $\sim12$ ablaciones Plain + 2 DRCNet3D | $\approx6$ |
| E7 | 2 semillas extra × 3 filas + barrido de $\sigma$ | $\approx6$ |
| **Total** | | **$\approx23$ GPU-h ($\approx50$ con margen 2×)** |

Memoria: el tronco con 28 canales de entrada equivale a un RGS con $K=28$ (DRCNet $K=30$ ya cabía, con 8.35 GB pico); las cabezas se procesan en bloques de direcciones. Restormer3D-large queda fuera: necesitó una L4 (revisión, m1).

### 4.10 Hitos y gates de decisión

| Semana | Entregable | Gate |
|---|---|---|
| 1 (CPU) | E0 completo; `geometry.py` con tests R1–R6; contador de FLOPs | **G0:** tabla corregida (cond $<10$, MD físico); SH-LOO con la geometría correcta $\ge$ input ruidoso en PSNR-ROI; espectros por grado calculados |
| 2 | Modo T y E1 (Plain, luego DRCNet3D) | **G1:** S$^2$-T $\ge$ RGS $-0.3$ dB y FA-MAE de WM (pipeline corregido) mejor o igual |
| 3 | Modo A, inferencia por particiones, E2 y E3 | **G2:** $\ge50\times$ menos FLOPs de inferencia con pérdida $\le0.3$ dB; TTQ $\le$ el de RGS |
| 4 | E4 y E5 | **G3:** zero-shot o fine-tune $\le10\%$ queda a $\le0.5$ dB del entrenamiento desde cero (Stanford→D-Brain, con GT) |
| 5 | E6 y E7 | Ablaciones y semillas cerradas |
| 6 | Redacción (sección nueva o paper corto), figuras de Pareto y TTQ | La bitácora la actualiza el flujo de cierre |

**MVP de 2 semanas:** semana 1 más modo T con inferencia estricta por particiones solo sobre la máscara del target ($GP$ pases). Ya entrega "un modelo para todo $K$ y $G$, inferencia estricta y $\approx48\times$ menos pases" y es publicable como paper corto en un workshop.

### 4.11 Riesgos y fallback

| Riesgo | Señal temprana | Mitigación o fallback |
|---|---|---|
| La corrección de la tabla cambia toda la historia de FA | E0(a) | Re-encuadrar FA con números válidos antes de cualquier claim; los claims de A1 sobre FA quedan condicionados |
| Truncamiento SH en cruces ($b=2500$) | Cociente $E_\ell<1$ en $\ell\ge4$ en WM | $L=8$ (Stanford, $G=150$), atención zonal, vía $h_t$ |
| El modo A pierde calidad frente al modo T | E2 | Currículo mixto, $P=5$ ($p=0.2$); fallback al modo T con particiones estrictas solo sobre el target ($GP$ pases) |
| Ajustes por voxel mal condicionados | Número de condición por voxel | $\lambda$ adaptativo, $L$ menor por voxel, canal de confianza |
| Normalización por volumen distorsiona $S(g)/S_0$ | Residuo SH alto en el GT limpio | Des-normalizar con los parámetros guardados antes del ajuste; GLS con $\sigma_g$ (la diferencia entre máximos por volumen es $\le3\%$ en D-Brain) |
| Ruido espacialmente correlacionado (Stanford) | Validación J-invariante peor con $b_s=1$ | Modo S con $b_s\ge2$; límite Patch2Self |
| La ganancia en FLOPs no se traduce a wall-clock | Perfilado en la semana 3 | Fusionar las cabezas, banco de patrones, AMP; reportar ambos |
| Novedad cuestionada ("es Noise2Self 4D con features SH") | Revisión interna | Posicionar como contribución: (i) partición en $\mathbb{R}^3\times S^2$ con familia $b_s$ que unifica Patch2Self y Self2Self, (ii) codificación exactamente equivariante que da modelos agnósticos al protocolo, (iii) estimador estricto barato, (iv) análisis espectral de FA |
| **Fallback global** | Fallan G1 o G2 | A2 (SH-LOO como canales en Hybrid RGS): cambio mínimo, 16–48× en inferencia y un modelo para todo $K$/$G$ |

### 4.12 Claim publicable esperado

*"S$^2$-Hybrid es un denoiser de DW-MRI auto-supervisado y estrictamente J-invariante sobre $\mathbb{R}^3\times S^2$. Un único modelo, entrenado una vez, sirve para cualquier tamaño de subconjunto y cualquier esquema de gradientes. Reduce la inferencia de $G N_c N_p\approx10^4$–$10^5$ pases a $PR\approx8$ pases por dataset (al menos dos órdenes de magnitud menos FLOPs) con un estimador J-invariante sitio a sitio. Reduce el costo por dataset nuevo a un fine-tune corto o a cero. Y, con la tabla de gradientes corregida, preserva la anisotropía en WM al menos tan bien como el input ruidoso y de forma competitiva con MP-PCA, sin perder PSNR-ROI frente a Hybrid RGS."* Los números son objetivos o hipótesis, y la parte de FA depende de E0.

**Venue:** con E1–E3 basta para MICCAI CDMRI o MIDL (short). Con E5 y un segundo sujeto: MRM o NeuroImage. MedIA solo con multi-sujeto (Tier 2), que esta propuesta abarata directamente porque un modelo agnóstico al protocolo se puede entrenar sobre varios sujetos o datasets públicos de DIPY a costo amortizado.

---

## 5. Referencias

**Verificadas en esta sesión (búsqueda web):**
- Müller, Golkov, Tomassini, Cremers. *Rotation-Equivariant Deep Learning for Diffusion MRI.* arXiv:2102.06942 (2021). Nota: la formulación es en $\mathbb{R}^3\times\mathbb{R}^3$ (q-space continuo), no en $\mathbb{R}^3\times S^2$.
- Elaldi, Gerig, Dey. *$E(3)\times SO(3)$-Equivariant Networks for Spherical Deconvolution in Diffusion MRI.* MIDL 2023, PMLR 227:301–319; arXiv:2304.06103. (Es MIDL 2023, no IPMI.) Elaldi et al., *Equivariant Spherical Deconvolution*, IPMI 2021.
- Fadnavis, Chowdhury, Batson, Drineas, Garyfallidis. *Patch2Self2.* CVPR 2024, pp. 27641–27651. Fadnavis et al., *Patch2Self*, arXiv:2011.01355.
- Xiang, Yurt, Syed, Setsompop, Chaudhari. *DDM2.* ICLR 2023, arXiv:2302.03018. Wu, Kong, Jiang, Zhou. *Di-Fusion.* ICLR 2025, arXiv:2501.13514.
- *Replace2Self.* IEEE TMI 2025, doi:10.1109/TMI.2025.3552611 (solo el abstract).
- Xiao, Cheng, Fan, Dong, Zheng, Wang. *SamRobNODDI.* arXiv:2411.06444.
- Kerkelä, Zhang. *Rotation-invariant graph message passing enables acquisition protocol generalisation in learning-based brain microstructure estimation.* arXiv:2603.06496 (2026).
- Kerkelä et al. *Spherical convolutional neural networks can improve brain microstructure estimation from diffusion MRI data.* Frontiers in Neuroimaging (2024), doi:10.3389/fnimg.2024.1349415. Goodwin-Allcock et al. *How can spherical CNNs benefit ML-based diffusion MRI parameter estimation?* CDMRI 2022, arXiv:2207.00572.
- Tian et al. *SDnDTI.* NeuroImage 253:119033 (2022).
- Fletcher, Joshi. *Riemannian Geometry for the Statistical Analysis of Diffusion Tensor Data.* Signal Processing 87(2):250–262 (2007).
- Celledoni et al. *Structure-preserving deep learning.* Eur. J. Appl. Math. 32(5):888–936 (2021). Iserles, Munthe-Kaas, Nørsett, Zanna. *Lie-group methods.* Acta Numerica 9:215–365 (2000).
- Descoteaux, Angelino, Fitzgibbons, Deriche. *Regularized, fast, and robust analytical Q-ball imaging.* MRM 58:497–510 (2007).
- Jeurissen et al. *Investigating the prevalence of complex fiber configurations in white matter tissue with diffusion MRI.* HBM 34(11):2747–2766 (2013).
- Geiger, Smidt. *e3nn: Euclidean Neural Networks.* arXiv:2207.09453. Laine, Karras, Lehtinen, Aila. *High-Quality Self-Supervised Deep Image Denoising.* NeurIPS 2019, arXiv:1901.10277.

**Verificadas en la revisión del mismo día (no re-verificadas aquí):** MD-S2S (Kang et al., MRM 2024); Jones y Basser (MRM 2004); Manzano-Patrón et al. (Imaging Neuroscience 2024); Parker et al. (NMR Biomed 2025); SSDLFT (Sci. Rep. 2025).

**No verificadas (de memoria; confirmar antes de citar):** Cohen et al., *Spherical CNNs* (ICLR 2018); Esteves et al. (ECCV 2018); Thomas et al., *Tensor Field Networks* (2018); Weiler et al., *3D Steerable CNNs* (NeurIPS 2018); Zaheer et al., *Deep Sets* (NeurIPS 2017); Lee et al., *Set Transformer* (ICML 2019); Batson y Royer, *Noise2Self* (ICML 2019); Krull et al., *Noise2Void* (CVPR 2019); Quan et al., *Self2Self* (CVPR 2020); Huang y Van Gool, *SPDNet* (AAAI 2017); Arsigny et al., Log-Euclidean (MRM 2006); Pennec, Fillard, Ayache (IJCV 2006); Brooks et al., Riemannian BN (NeurIPS 2019); Chen et al., *Neural ODEs* (NeurIPS 2018); Bai, Kolter, Koltun, *DEQ* (NeurIPS 2019); Blanes, Casas, Oteo, Ros, *The Magnus expansion* (Phys. Rep. 2009); Torrey (Phys. Rev. 1956); Jensen et al., DKI (MRM 2005); Hu et al., topology-preserving segmentation (NeurIPS 2019); Clough et al. (TPAMI 2020); Shit et al., *clDice* (CVPR 2021); Veraart et al., MP-PCA (NeuroImage 2016); Koay y Basser (JMR 2006); Allen, PRESS (Technometrics 1974); Perraudin et al., *DeepSphere* (2019); la convención de columnas de la b-matrix de ExploreDTI.

---

## Apéndice: verificaciones de esta sesión (scripts de scratch en `/tmp`, fuera del repo)

- `/tmp/s2_checks.py`: operador leave-one-out $W$ contra re-ajuste explícito ($3.9\times10^{-16}$); invariancia de $(Wy)_t$ ante perturbar $y_t$ (0.0 exacto); equivarianza SO(3) del ajuste SH regularizado ($3.1\times10^{-16}$); $N_L=28$, condición de $B^\top B+\lambda\Lambda$ igual a 3.3 y $\operatorname{tr}H=15.8$ para $G=60$, $L=6$, $\lambda=0.006$.
- `/tmp/s2_bmatrix_check.py` y comprobación inline: firma $y^2=4xz$ de los bvecs exportados ($1.9\times10^{-6}$), número de condición $1.8\times10^6$ y ajuste DTI no físico sobre el GT (sección 1.1).
- `/tmp/s2_dbrain_diag.py`: diagnóstico espectral y de FA por grado. **Sus resultados de FA y SH quedan invalidados por la sección 1**; se reutiliza tal cual en E0(c) tras la corrección. Los PSNR-ROI de noisy (20.01 dB) y MP-PCA (28.44 dB) no dependen de la geometría y validan el protocolo de métricas de imagen.
