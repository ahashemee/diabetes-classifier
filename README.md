# Diabetes Phase 2 — Binary Classification (CIS 412)

Binary classification of diabetes status (`Diabetes_binary`) using the BRFSS 2015
health indicators dataset, following the CRISP-DM framework. All modeling techniques
come from the CIS 412 lecture notes and Software Labs 3, 5, 6, 7, 8, and Software
Lab #4. No external methods.

## What this project does

- Loads the BRFSS 2015 binary diabetes dataset (~253,680 rows, 21 features, ~6:1 imbalanced).
- Runs an EDA, preprocessing, baseline, core model comparison, class-imbalance
  comparison, hyperparameter tuning, and a frozen test-set evaluation.
- Produces interpretability outputs (logistic regression odds ratios and tree
  feature importances).

## How to run

You have two equivalent entry points — pick whichever you prefer.

### Option A — Plain Python script (no Jupyter required)

```bash
pip3 install -r requirements.txt
python3 phase2_main.py
```

The script runs every step end-to-end and writes all figures to
`outputs/figures/` and all tables to `outputs/tables/`.

### Option B — Jupyter notebook

```bash
pip3 install -r requirements.txt jupyter
python3 -m jupyter notebook notebooks/phase2_main.ipynb
```

Then **Kernel → Restart & Run All**. Same outputs.

`phase2_main.py` and `notebooks/phase2_main.ipynb` are generated from the
same source cells in `build_notebook.py`, so they always stay in sync.
Regenerate both with `python3 build_notebook.py`.

## Where to find things

- Model comparison table: `outputs/tables/model_comparison.csv`
- Class-imbalance comparison: `outputs/tables/imbalance_comparison.csv`
- Feature importance / odds ratios: `outputs/tables/feature_importance.csv`
- EDA and evaluation figures: `outputs/figures/`

## Reproducibility

- One global seed: `random_state=0` everywhere.
- One shared `KFold(n_splits=10, shuffle=True, random_state=0)` across every CV call.
- Test set is split off once in Section 4 and only touched in Section 9.
