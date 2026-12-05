> **Canonical paper:** `docs/latex/paper_en.tex` / `paper_es.tex` (compiled PDFs).  
> This Markdown is a working draft. Prefer the LaTeX PDFs for delivery.  
> Isolation Forest contrast + oral Q&A: see PDF appendix and `docs/DEFENSE_QA.md`.

# Detección de anomalías en segmentos de señales de radio mediante clasificación supervisada

Jesús Medina  
Universidad de Palermo  
Machine Learning · Prof. Ing. Marcelo Bozunovsky (2026)

## Resumen

Este trabajo evalúa si se pueden marcar segmentos anómalos de radio a partir de features estadísticas ya calculadas sobre cada segmento. El dataset público DSRH 2026 Selection Challenge aporta 1698 segmentos etiquetados y 425 sin etiqueta; cerca del 20% de los casos de entrenamiento son anomalías. Un clasificador que siempre predice la clase mayoritaria alcanza ~80% de accuracy y 0 de recall sobre anomalías, así que la métrica principal es F1 de la clase positiva, junto con precision, recall, PR-AUC y ROC-AUC. Se comparan un baseline trivial, regresión logística balanceada, Random Forest balanceado e HistGradientBoosting, con umbral ajustado sobre validación. En holdout, Random Forest obtiene F1 = 0,9277, precision = 0,9747 y recall = 0,8851; en validación cruzada de 5 folds el F1 medio es 0,8930. Las variables más útiles concentran conteos de picos y formas derivadas de la señal. El límite principal es que el dataset no entrega la forma de onda cruda, solo atributos agregados.

## 1. Introducción

En monitoreo de radio la mayor parte del tráfico es normal. Las anomalías son pocas, pero perderlas cuesta: se deja pasar un evento raro o se satura al operador con revisión manual. Si el criterio de éxito es accuracy, un modelo flojo puede “ganar” sin detectar casi nada.

La pregunta de este TP es concreta:

> ¿Se puede detectar de forma confiable un segmento anómalo de radio usando variables estadísticas del segmento, superar un baseline simple y no perder demasiados casos raros?

La hipótesis de trabajo: árboles con pesos de clase y umbral elegido por F1 superan a un baseline trivial y a un lineal simple en ese escenario desbalanceado.

## 2. Dataset

Fuente: DSRH 2026 Selection Challenge Data (Kaggle). Cada fila es un segmento de un canal de radio. Entrenamiento: 1698 filas; prueba: 425. Target: `anomaly` (1 = anómalo, 0 = normal). Hay nueve canales. Features: media, varianza, desvío, curtosis, sesgo, conteos de picos (incluye suavizados y diferencias), gaps y cocientes con duración/longitud.

Distribución en train: 1351 normales y 347 anomalías (20,44%). Sin faltantes. La tasa de anomalías cambia fuerte por canal (por ejemplo CADC0890 ~75%, CADC0884 ~0%), pero el modelado no depende solo de ese campo.

![Distribución de clases en el conjunto de entrenamiento](../figures/class_distribution.png)

![Tasa de anomalías por canal](../figures/anomaly_rate_by_channel.png)

![Principales correlaciones absolutas con anomaly](../figures/top_correlations.png)

## 3. Materiales y métodos

### 3.1 Preprocesamiento

Se excluyeron `anomaly` (target) e `id` (identificador). En una pasada temprana `id` aparecía con importancia artificial; dejarlo habría sesgado la lectura del modelo. `channel` se codificó con one-hot. Las numéricas se imputaron con mediana y se estandarizaron dentro del pipeline. El escalado se ajusta solo sobre train/folds para no filtrar información al holdout.

### 3.2 Modelos

1. DummyClassifier (`most_frequent`)
2. LogisticRegression con `class_weight='balanced'`
3. RandomForestClassifier con `class_weight='balanced_subsample'`, 400 árboles, `min_samples_leaf=2`
4. HistGradientBoostingClassifier (`max_depth=6`, `learning_rate=0.05`)

### 3.3 Evaluación

Split estratificado 75/25 (`random_state=42`) para comparación holdout. Validación cruzada estratificada de 5 folds para estabilidad. En modelos con probabilidad se barre el umbral en [0,05; 0,95] y se elige el que maximiza F1 de la clase anómala en validación.

Métricas: F1 (principal), precision, recall, accuracy (solo contexto), PR-AUC y ROC-AUC. Accuracy no decide el ranking porque el desbalance la infla.

## 4. Resultados

### 4.1 Holdout

| Modelo | Threshold | F1 | Precision | Recall | Accuracy | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest balanceado | 0,49 | 0,9277 | 0,9747 | 0,8851 | 0,9718 | 0,9709 | 0,9886 |
| HistGradientBoosting | 0,47 | 0,9167 | 0,9506 | 0,8851 | 0,9671 | 0,9705 | 0,9906 |
| Logistic Regression balanceada | 0,53 | 0,8786 | 0,8837 | 0,8736 | 0,9506 | 0,9224 | 0,9502 |
| Dummy most frequent | 0,05 | 0,0000 | 0,0000 | 0,0000 | 0,7953 | 0,2047 | 0,5000 |

Matriz de confusión del Random Forest (holdout, umbral 0,49): TN=336, FP=2, FN=10, TP=77.

![Matriz de confusión del Random Forest](../figures/confusion_matrix_rf.png)

![Curva ROC del Random Forest](../figures/roc_curve_rf.png)

![Curva Precision-Recall del Random Forest](../figures/pr_curve_rf.png)

### 4.2 Validación cruzada

| Modelo | F1 medio | F1 std | Precision media | Recall medio | PR-AUC media | ROC-AUC media |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest balanceado | 0,8930 | 0,0146 | 0,9505 | 0,8443 | 0,9624 | 0,9871 |
| HistGradientBoosting | 0,8839 | 0,0143 | 0,9275 | 0,8472 | 0,9585 | 0,9838 |
| Logistic Regression balanceada | 0,8321 | 0,0182 | 0,7964 | 0,8791 | 0,9224 | 0,9600 |

El ranking se mantiene fuera de un solo split. La logística trae más recall medio; Random Forest trae mejor F1 y precision.

### 4.3 Importancia de variables

Top del Random Forest (sin `id` ni `channel` en esa corrida de importancia): `n_peaks`, `diff2_peaks`, `smooth10_n_peaks`, `diff_peaks`, `len`, `kurtosis`. El patrón útil está en picos y forma local de la señal, no en un identificador ni solo en el nombre del canal.

![Importancia de features del Random Forest](../figures/feature_importance_rf.png)

## 5. Discusión

El baseline con ~80% de accuracy y recall 0 deja claro por qué F1 manda aquí. Random Forest, con umbral ~0,49, deja pocas falsas alarmas (2) y atrapa 77 de 87 anomalías del holdout. Eso encaja con un filtro de priorización: el operador revisa una cola corta de segmentos sospechosos.

Sacar `id` fue una decisión de validez, no cosmética. Si un identificador “explica” el target, el paper miente sobre qué aprendió el modelo.

Una corrida auxiliar sin `channel` mantuvo F1 alto en CV, así que el desempeño no es solo memorizar tasas por canal.

## 6. Limitaciones

1. Solo hay features agregadas; no se modela la forma de onda cruda.
2. No hubo búsqueda amplia de hiperparámetros.
3. El `test.csv` público no trae etiquetas; la evaluación formal es holdout + CV sobre train.
4. El enfoque es clasificación supervisada, no detección no supervisada pura.
5. N de entrenamiento es moderado (1698); los IC por fold se resumen con media/std, no con bootstrap.

## 7. Conclusiones

Sobre DSRH, con features estadísticas y métricas orientadas a desbalance, Random Forest balanceado es el mejor compromiso medido (F1 holdout 0,9277; F1 CV 0,8930). El valor práctico es priorizar revisión humana de segmentos raros sin depender de accuracy.

Trabajo futuro razonable: Isolation Forest u otros no supervisados como contraste, tuneo sistemático, features sobre señal cruda si aparece el dataset, y análisis de errores por canal.

## Referencias

1. Kevin Obote. *DSRH 2026 Selection Challenge Data*. Kaggle. https://www.kaggle.com/datasets/kevinobot3/dsrh-2026-selection-challenge
2. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
3. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
4. Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, 10(3), e0118432.
