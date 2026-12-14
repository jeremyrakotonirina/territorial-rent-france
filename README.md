# Modeling Territorial Attractiveness in France

**Predicting municipal rent per m² from open data, without the spatial shortcut.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1vi2U-npUhTbiu1g_S5qdUkcTis6iuLYr?usp=sharing)
![Python](https://img.shields.io/badge/python-3.10+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)

> Master 1 project · *Hands-on Machine Learning* (Prof. Marc Evrard) · Université Paris-Saclay
> Team: **Naïm Courbois**, **Jeremy Rakotonirina**, **Kazi Redwan**

---

## Overview

Most rent / price models (Kaggle Paris House Prices, DVF transactions) value **one dwelling** from its intrinsic features (surface, rooms, age).
This project takes a **territorial** view instead: we predict the average rent per m² of **31,254 French municipalities** from their *extrinsic fundamentals*: facilities, income, and urban morphology.

The goal is not only to maximize R², but to build a model whose drivers are **actionable for urban planning** (e.g. spotting under-equipped areas).

### The spatial trap

The ministry's *Carte des Loyers* is spatially smoothed (86–91% of rural values are pooled across multi-commune meshes). If you give a model GPS coordinates or the department, it simply **memorizes the administrative map**: R² goes up, but socio-economic and infrastructure effects collapse to near zero (the department alone takes > 60% of permutation importance).

We therefore build a **structural policy model without lat/lon/department**, and accept a small cost (−0.026 R²) in exchange for interpretable levers.

## Key results

| Metric | Policy model (no GPS/dept) |
|---|---|
| Test R² | **0.856** |
| MAE | **0.716 €/m²** |
| Features | 30 structural features |
| Spatial leakage | none |

### Model benchmark (test set)

| Model | R² train | R² test | MAE | RMSE |
|---|---|---|---|---|
| **HistGradientBoosting** | 0.8939 | **0.8469** | **0.740** | **0.989** |
| Random Forest | 0.8918 | 0.8309 | 0.766 | 1.039 |
| k-NN (k=5) | 0.8467 | 0.7757 | 0.887 | 1.197 |
| SVR (RBF) | 0.8649 | 0.7483 | 0.884 | 1.268 |
| Decision Tree (depth 10) | 0.7921 | 0.7471 | 0.934 | 1.271 |
| Linear Regression | 0.6916 | 0.6909 | 1.070 | 1.405 |
| Dummy (mean) | 0 | 0 | 1.811 | 2.528 |

HistGradientBoosting tuned with 5-fold `GridSearchCV`: `learning_rate=0.08`, `max_leaf_nodes=63`, `min_samples_leaf=25`, `l2_regularization=10` (CV R² 0.8452).

### Dataset ablation (tuned HistGradientBoosting)

| # | Configuration | N features | Test R² | MAE |
|---|---|---|---|---|
| 0 | Raw BPE counts | 235 | 0.5412 | 1.288 |
| 1 | Municipal infrastructure, domain PCA | 14 | 0.4041 | 1.460 |
| 2 | All infrastructure, PCA + EPCI | 21 | 0.8077 | 0.805 |
| 3 | Filosofi only | 5 | 0.5692 | 1.277 |
| 4 | Urban morphology only | 4 | 0.4482 | 1.356 |
| 5 | All infrastructure + Filosofi | 26 | 0.8481 | 0.737 |
| **6** | **Structural policy model (no GPS/dept)** | **30** | **0.8561** | **0.715** |
| 7 | Pure spatial shortcut: lat/lon/dept | 3 | 0.8750 | 0.668 |
| 8 | Full hybrid + lat/lon/dept | 33 | 0.8817 | 0.654 |

**Takeaways**
- **EPCI catchments matter:** infrastructure R² jumps from 0.404 to 0.808 once facilities are aggregated at the intercommunal level. Housing markets work across commuting basins, not municipal borders.
- **Income + infrastructure are complementary:** income alone (0.569) can't tell rural prosperity apart from urban pressure.
- **Segments behave differently:** small apartments (T1-T2) are driven by transit connectivity and centrality; larger apartments (T3+) and houses by median income and local services.

## Data

Four open datasets joined on `code_insee` (communes + Paris/Lyon/Marseille arrondissements):

| Dataset | Source | Use |
|---|---|---|
| Carte des Loyers 2025 | Ministère de la Transition écologique / data.gouv.fr | 4 targets: apartments (all, T1-T2, T3+), houses |
| BPE 2025 (Base Permanente des Équipements) | INSEE | 235 facility types |
| Filosofi 2021 | INSEE | Median income, poverty rate, D9/D1, taxes & benefits shares |
| Communes de France 2026 | data.gouv.fr | Density, altitude, density grid, QPV, lat/lon, EPCI |

> Raw data is **not** included in this repo (size + licensing). See [`data/README.md`](data/README.md) for download links, or run the notebook, which downloads it.

## Method

1. **Diagnose raw counts.** A model on raw BPE counts reaches R² 0.54, but permutation importance shows it mostly learns city size (taxis, estate agencies…). Raw counts are rejected.
2. **Empirical Bayes normalization.** Facilities per 1,000 households with a prior of k = 100 households, then `log1p`. This shrinks tiny villages toward the median instead of letting one bakery for 10 households explode the ratio.
3. **Domain PCA.** 7 INSEE facility domains → `StandardScaler` + PCA (fit on train only), keeping PC1 (service intensity) and PC2 (specialization) → 14 features.
4. **EPCI catchment features.** 7 `log1p` ratios of facilities per intercommunal basin.
5. **Final feature set (30):** 14 PCA + 7 EPCI + 5 Filosofi + 4 morphology.
6. **Split & leakage control.** 75/25 split (23,440 train / 7,814 test); all imputation and scaling fitted on train only; BPE "total" columns removed.

## Repository structure

```
.
├── notebooks/
│   └── territorial_rent.ipynb   # full pipeline (also on Colab)
├── data/
│   └── README.md                # data sources and download instructions
├── reports/
│   └── presentation.pdf         # project slides
├── figures/                     # plots used in the slides
├── requirements.txt
├── LICENSE
└── README.md
```

## Getting started

**Easiest:** open the notebook in Colab with the badge above.

**Locally:**
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/territorial_rent.ipynb
```

## Limitations

- ~14% unexplained variance: architecture and micro-neighbourhood effects (Paris core, ski resorts) aren't captured.
- The ground truth is smoothed: for 86–91% of rural communes, rents come from mesh pooling, not observed transactions.
- Confidential Filosofi values for small communes are median-imputed.
- Datasets come from different years (2021–2026).

## Future work

- Real travel times (road and high-speed rail) to employment hubs
- Housing stock quality: DVF transactions and DPE energy ratings
- Climate hazards (CatNat): heatwaves, storms, floods

## License

Code under the MIT License. Data belongs to its producers (INSEE, Ministère de la Transition écologique, data.gouv.fr) under their respective open licenses (Licence Ouverte / Etalab).
