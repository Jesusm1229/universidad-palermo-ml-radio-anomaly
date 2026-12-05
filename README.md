# TP Final — Radio-signal anomaly detection

Machine Learning · Prof. Ing. Marcelo Bozunovsky · Universidad de Palermo  
Student: Jesús Medina

**Problem:** flag anomalous radio segments so humans review a short queue first.  
**Dataset:** [DSRH 2026 Selection Challenge Data](https://www.kaggle.com/datasets/kevinobot3/dsrh-2026-selection-challenge)

## Deliverables (for review)

| Deliverable | Path |
|---|---|
| Paper PDF (English, main) | [`docs/PAPER_EN.pdf`](docs/PAPER_EN.pdf) / [`docs/latex/paper_en.pdf`](docs/latex/paper_en.pdf) |
| Paper PDF (Spanish) | [`docs/PAPER_ES.pdf`](docs/PAPER_ES.pdf) / [`docs/latex/paper_es.pdf`](docs/latex/paper_es.pdf) |
| LaTeX sources | [`docs/latex/paper_en.tex`](docs/latex/paper_en.tex), [`paper_es.tex`](docs/latex/paper_es.tex) |
| Code (EDA + training) | [`src/eda.py`](src/eda.py), [`src/train_models.py`](src/train_models.py) |
| Frozen metrics | [`data/processed/`](data/processed/) |
| Figures | [`figures/`](figures/) |
| Oral Q&A sheet | [`docs/DEFENSE_QA.md`](docs/DEFENSE_QA.md) |

## Papers (main = English)

| Lang | Source | PDF |
|---|---|---|
| **English (main)** | [`docs/latex/paper_en.tex`](docs/latex/paper_en.tex) | [`docs/latex/paper_en.pdf`](docs/latex/paper_en.pdf) |
| Spanish | [`docs/latex/paper_es.tex`](docs/latex/paper_es.tex) | [`docs/latex/paper_es.pdf`](docs/latex/paper_es.pdf) |

Also mirrored as `docs/PAPER.pdf` (EN) and `docs/PAPER_ES.pdf`.  
Oral probe sheet: [`docs/DEFENSE_QA.md`](docs/DEFENSE_QA.md) (also Appendix in the PDFs).

## Research question options

1. **ES (recommended Spanish):** ¿Se puede detectar de forma confiable un segmento anómalo de radio a partir de variables estadísticas del segmento, superar un baseline simple y no perder demasiados casos raros?
2. **EN:** Using only per-segment statistical features, can a supervised detector beat a majority baseline on radio anomalies while keeping high recall on the rare class?
3. **Math-framed:** Under π≈0.2 anomaly prevalence, which supervised model and threshold maximize F1 for radio-segment anomaly flags without relying on row identifiers?

## Models

Dummy (majority) · Logistic (balanced, $p=\sigma(w^\top x)$) · Random Forest (balanced) · HistGradientBoosting · **Isolation Forest (fit on normals only)**

## Best measured result (holdout)

| Model | Thr. | F1 | Prec. | Rec. |
|---|---:|---:|---:|---:|
| **Random Forest (balanced)** | 0.49 | **0.9277** | 0.9747 | 0.8851 |
| HistGradientBoosting | 0.47 | 0.9167 | 0.9506 | 0.8851 |
| Logistic (balanced) | 0.53 | 0.8786 | 0.8837 | 0.8736 |
| Isolation Forest (normals) | 0.45 | 0.4732 | 0.3869 | 0.6092 |
| Majority dummy | — | 0.0000 | 0.0000 | 0.0000 |

CV mean F1 (RF): **0.8930**. IF CV mean F1: **0.5079**.

## Code layout

| Path | Role |
|---|---|
| `src/eda.py` | EDA + figures |
| `src/train_models.py` | Train, threshold search, CV, IF contrast, test export |
| `data/processed/*_no_id.json` | Frozen holdout / CV metrics |
| `figures/` | Class balance, correlations, CM / ROC / PR / importances |
| `docs/DEFENSE_QA.md` | Anticipated professor questions |

## Run experiments

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/eda.py
.venv/bin/python src/train_models.py
```

## Compile papers

```bash
cd docs/latex
tectonic paper_en.tex
tectonic paper_es.tex
```
