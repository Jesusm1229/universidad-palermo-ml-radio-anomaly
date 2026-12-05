# Plan del TP Final — Detección de anomalías en señales de radio

**Curso:** Machine Learning  
**Profesor:** Ing. Marcelo Bozunovsky  
**Alumno:** Jesús Medina  
**Universidad de Palermo**  
**Estado:** tema aprobado por cátedra (opción 3)

---

## 1. Problema a resolver

En monitoreo de señales de radio, la mayor parte de los segmentos es normal y solo una minoría es anómala. Revisar todo a mano no escala. Un umbral fijo o un modelo que maximiza accuracy puede “acertar” mucho sin detectar casi ninguna anomalía.

**Objetivo del trabajo:** construir y evaluar un detector que marque segmentos anómalos a partir de features estadísticas del segmento, para priorizar revisión humana y reducir el riesgo de perder eventos raros.

## 2. Pregunta de investigación

> ¿Se puede detectar de forma confiable cuándo un segmento de señal de radio es anómalo, usando variables estadísticas del segmento, y superar un baseline simple sin perder demasiados casos raros?

## 3. Hipótesis

Modelos basados en árboles (y ajuste de umbral de decisión), evaluados con F1 y recall sobre la clase anómala, superarán a un baseline lineal o trivial en un escenario desbalanceado.

## 4. Dataset

| Campo | Detalle |
|---|---|
| Nombre | DSRH 2026 Selection Challenge Data |
| Fuente | https://www.kaggle.com/datasets/kevinobot3/dsrh-2026-selection-challenge |
| Tipo | Clasificación binaria sobre features de segmentos de radio |
| Target | `anomaly` (1 = anómalo, 0 = normal) |
| Observación clave | Clases desbalanceadas (~20% anomalías): accuracy sola no basta |

Archivos esperados:

- `train.csv` — segmentos etiquetados
- `test.csv` — segmentos sin etiqueta (si se usa solo para análisis exploratorio o holdout externo)
- `data_dictionary.md` — definición de columnas

Ubicación local prevista: `data/raw/`

## 5. Alcance

**Incluye**

- EDA y descripción del dataset
- Preprocesamiento y split estratificado
- Baseline + 2–3 modelos supervisados
- Manejo explícito del desbalance (pesos / umbral)
- Evaluación con métricas adecuadas a anomalías
- Interpretación de errores y limitaciones
- Entrega en formato de artículo científico (PDF)

**No incluye (por ahora)**

- Reconstrucción de la señal cruda desde cero
- Despliegue en producción
- Deep learning pesado salvo que el baseline lo justifique

## 6. Metodología

### 6.1 Exploración

1. Cargar datos y diccionario
2. Contar filas/columnas, tipos y faltantes
3. Medir desbalance de clases
4. Analizar distribución de features y relación con el target
5. Revisar el rol de `channel` (¿feature? ¿estratificación? ¿análisis por canal?)

### 6.2 Preprocesamiento

1. Separar features / target
2. Encoding de categóricas si aplica
3. Escalado cuando el modelo lo requiera
4. Split train/validation estratificado (y test interno si no hay labels públicos útiles)
5. Documentar cada decisión

### 6.3 Modelos

Comparación mínima:

1. **Baseline trivial** (mayoría / umbral simple)
2. **Regresión logística**
3. **Random Forest**
4. **Gradient boosting** (XGBoost o LightGBM), si el entorno lo permite

Opcional (si hay tiempo): Isolation Forest como contraste “anomaly detection” vs clasificación supervisada.

### 6.4 Desbalance

Probar y reportar:

- `class_weight='balanced'` o equivalente
- Ajuste de umbral de decisión priorizando recall de anomalías sin destruir precision
- Oversampling (p. ej. SMOTE) solo si mejora de forma justificada

Prioridad operativa del problema: **no perder anomalías** → recall de la clase positiva es crítico; F1 resume el trade-off.

### 6.5 Métricas

| Métrica | Rol |
|---|---|
| **F1 (clase anómala)** | Principal |
| Precision / Recall (clase anómala) | Trade-off operativo |
| Matriz de confusión | Análisis de errores |
| PR-AUC o ROC-AUC | Complementaria |
| Accuracy | Solo contexto; no decisoria |

## 7. Entregables

| Entregable | Ubicación |
|---|---|
| Plan (este documento) | `docs/PLAN.md` |
| Notebooks de EDA / modelos | `notebooks/` |
| Código reutilizable | `src/` |
| Datos crudos | `data/raw/` (no versionar si pesa o tiene licencia restrictiva) |
| Figuras del paper | `figures/` |
| Artículo científico (PDF) | `docs/` (versión final) |

Estructura del paper (consigna):

1. Título y autoría  
2. Resumen  
3. Introducción  
4. Materiales y métodos  
5. Resultados  
6. Discusión  
7. Conclusiones  
8. Referencias  

## 8. Cronograma de trabajo

### Etapa A — Datos y pregunta (primero)
- [x] Descargar dataset y diccionario
- [x] EDA inicial
- [x] Confirmar desbalance y métrica principal
- [x] Congelar pregunta de investigación y alcance

### Etapa B — Baselines
- [x] Split estratificado
- [x] Baseline trivial + logística
- [x] Tabla de métricas inicial

### Etapa C — Modelos y desbalance
- [x] Random Forest / boosting
- [x] Pesos de clase y ajuste de umbral
- [x] Comparación justa entre modelos

### Etapa D — Análisis y paper
- [x] Errores (FP/FN) e importancia de variables
- [x] Figuras y tablas finales (EDA + confusion/ROC/PR/importance)
- [x] Redacción del artículo PDF (Markdown humanizado + LaTeX)
- [x] Revisión de coherencia problema ↔ método ↔ resultados

## 9. Riesgos

- Optimizar accuracy y “ganar” sin detectar anomalías
- Probar demasiados modelos sin profundidad
- No justificar F1/recall frente al problema real
- Fugas de información en el preprocesamiento (escalar antes del split)
- Sobreajustar a un canal o a un subset poco representativo

## 10. Título tentativo del paper

**Detección de anomalías en segmentos de señales de radio mediante modelos de clasificación supervisada**

## 11. Criterio de “listo”

El TP se considera listo para entrega cuando:

1. La pregunta de investigación está respondida con evidencia numérica.
2. Hay al menos un baseline y dos modelos comparados con F1/recall.
3. El desbalance está tratado y discutido.
4. Existen limitaciones honestas en la discusión.
5. El PDF cumple el formato de artículo científico de la consigna.
