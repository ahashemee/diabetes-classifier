"""Generate phase2_main.ipynb (notebook) and phase2_main.py (plain script)
from the same structured cell definitions."""
import json
from pathlib import Path

HERE = Path(__file__).parent
OUT_NB = HERE / "notebooks" / "phase2_main.ipynb"
OUT_PY = HERE / "phase2_main.py"

cells = []


def md(text: str):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    })


def code(text: str):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    })


md("""# CIS 412 Phase 2 — Diabetes Binary Classification

Binary classification of `Diabetes_binary` on the BRFSS 2015 health indicators
dataset. CRISP-DM framework. All techniques come from CIS 412 lecture notes and
Software Labs 3, 5, 6, 7, 8, and Software Lab #4.
""")

# ---------------------------------------------------------------------------
md("""## 1. Setup and Imports

Single imports cell, shared matplotlib style, global seed. Every later cell
assumes this cell has been run.
""")

code("""import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, KFold, cross_validate, GridSearchCV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    BaggingClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)

SEED = 0
np.random.seed(SEED)

# Project paths — works locally and in Colab when the repo is cloned.
PROJECT_ROOT = Path.cwd()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
DATA_PATH = PROJECT_ROOT / "data" / "diabetes_binary_health_indicators_BRFSS2015.csv"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
TAB_DIR = PROJECT_ROOT / "outputs" / "tables"
for d in (FIG_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)

print("Project root:", PROJECT_ROOT)
""")

# ---------------------------------------------------------------------------
md("""## 2. Data Loading

Load the file and confirm shape, target, and dtypes. No analysis here.
""")

code("""df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
print("Target value counts:")
print(df["Diabetes_binary"].value_counts())
print("\\nDtype counts:")
print(df.dtypes.value_counts())
assert "Diabetes_binary" in df.columns, "Target column missing"
df.head()
""")

# ---------------------------------------------------------------------------
md("""## 3. Data Understanding (EDA)

Every figure is saved to `outputs/figures/`. This is what drives the business
narrative in the slides.

**Feature types**

- Binary (0/1): `HighBP`, `HighChol`, `CholCheck`, `Smoker`, `Stroke`,
  `HeartDiseaseorAttack`, `PhysActivity`, `Fruits`, `Veggies`,
  `HvyAlcoholConsump`, `AnyHealthcare`, `NoDocbcCost`, `DiffWalk`, `Sex`.
- Ordinal-coded integers: `GenHlth` (1–5), `Age` (1–13), `Education` (1–6),
  `Income` (1–8).
- Continuous/count-like: `BMI`, `MentHlth`, `PhysHlth`.

For purely ordinal-coded features we leave them as integers (matches Lab 3's
treatment of numeric predictors), so no one-hot encoding is applied.
""")

code("""df.describe()
""")

code("""# Target distribution
fig, ax = plt.subplots()
df["Diabetes_binary"].value_counts().sort_index().plot(kind="bar", ax=ax, color=["#4C72B0", "#DD8452"])
ax.set_title("Target class distribution (Diabetes_binary)")
ax.set_xlabel("Class (0 = non-diabetic, 1 = diabetic/pre-diabetic)")
ax.set_ylabel("Count")
plt.tight_layout()
plt.savefig(FIG_DIR / "eda_target_distribution.png", dpi=150)
plt.show()

counts = df["Diabetes_binary"].value_counts()
print(f"Imbalance ratio (neg:pos) = {counts[0] / counts[1]:.2f} : 1")
""")

code("""# Correlation heatmap (Pearson)
fig, ax = plt.subplots(figsize=(12, 10))
corr = df.corr(method="pearson")
sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, ax=ax)
ax.set_title("Pearson correlation heatmap")
plt.tight_layout()
plt.savefig(FIG_DIR / "eda_correlation_heatmap.png", dpi=150)
plt.show()

print("Top absolute correlations with Diabetes_binary:")
print(corr["Diabetes_binary"].drop("Diabetes_binary").abs().sort_values(ascending=False).head(10))
""")

code("""# Feature-vs-target distributions for promising predictors
promising = ["BMI", "HighBP", "GenHlth", "Age"]
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for ax, col in zip(axes.ravel(), promising):
    if df[col].nunique() <= 15:
        ct = pd.crosstab(df[col], df["Diabetes_binary"], normalize="index")
        ct.plot(kind="bar", stacked=True, ax=ax, color=["#4C72B0", "#DD8452"])
        ax.set_title(f"{col} vs Diabetes_binary (proportion)")
        ax.set_ylabel("Proportion")
    else:
        for cls, sub in df.groupby("Diabetes_binary"):
            ax.hist(sub[col], bins=40, alpha=0.5, label=f"class {cls}", density=True)
        ax.set_title(f"{col} distribution by class")
        ax.set_xlabel(col)
        ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "eda_feature_vs_target.png", dpi=150)
plt.show()
""")

# ---------------------------------------------------------------------------
md("""## 4. Data Preparation (Preprocessing)

The BRFSS data has no missing values and is already numeric. We still need to
(a) separate `X`/`y`, (b) freeze a test split, (c) scale for logistic
regression, and (d) define the shared `KFold` object that every CV call
reuses.

**One-hot decision.** All 21 columns are numeric; binary flags are already 0/1,
and the ordinal-coded columns (`GenHlth`, `Age`, `Education`, `Income`) are left
as integers to match Lab 3's treatment of numeric predictors. We therefore do
not apply `pd.get_dummies` in this pass. If the team later decides to treat
`Age` or `Education` as strictly categorical, add
`pd.get_dummies(X, columns=[...], drop_first=True)` here and document the
change.
""")

code("""X = df.drop(columns=["Diabetes_binary"])
y = df["Diabetes_binary"].astype(int)
FEATURE_COLUMNS = list(X.columns)
print("Features:", len(FEATURE_COLUMNS))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED
)
print("Train:", X_train.shape, "Test:", X_test.shape)

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train), columns=FEATURE_COLUMNS, index=X_train.index
)
X_test_scaled = pd.DataFrame(
    scaler.transform(X_test), columns=FEATURE_COLUMNS, index=X_test.index
)

# Shared CV object — course standard.
cv = KFold(n_splits=10, shuffle=True, random_state=SEED)

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "auc": "roc_auc",
}
""")

# ---------------------------------------------------------------------------
md("""## 5. Baseline Model

`DummyClassifier(strategy="uniform")` gives a random-guess reference. On a
~6:1 imbalance, naive accuracy ~86% can be reached just by always predicting
class 0, so we report precision, recall, and AUC alongside accuracy.
""")

code("""dummy = DummyClassifier(strategy="uniform", random_state=SEED)
dummy_cv = cross_validate(dummy, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1)

dummy_row = {
    f"{m}_mean": dummy_cv[f"test_{m}"].mean() for m in SCORING
}
dummy_row.update({f"{m}_std": dummy_cv[f"test_{m}"].std() for m in SCORING})
pd.DataFrame([dummy_row], index=["DummyClassifier(uniform)"])
""")

# ---------------------------------------------------------------------------
md("""## 6. Core Model Comparison

Six models from the labs. Logistic Regression uses scaled features; tree
ensembles use unscaled. Phase 1 listed SVM — SVM has no lab template and is
extremely slow on 253k rows, so it is replaced here by Gradient Boosting
(Lab 6). The headline comparison is Logistic Regression vs Decision Tree vs
Random Forest vs Gradient Boosting, with Bagging and AdaBoost included as
lab-consistent ensemble reference points.
""")

code("""models_unscaled = {
    "DecisionTree": DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED),
    "Bagging": BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=SEED),
        n_estimators=50,
        max_samples=0.8,
        bootstrap=True,
        oob_score=True,
        random_state=SEED,
        n_jobs=-1,
    ),
    "AdaBoost": AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1, random_state=SEED),
        n_estimators=50,
        learning_rate=0.1,
        random_state=SEED,
    ),
    "GradientBoosting": GradientBoostingClassifier(
        n_estimators=50, learning_rate=0.05, max_depth=3, random_state=SEED
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=50,
        max_depth=3,
        max_features="sqrt",
        bootstrap=True,
        oob_score=True,
        random_state=SEED,
        n_jobs=-1,
    ),
}
models_scaled = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=SEED),
}

rows = []
for name, mdl in models_scaled.items():
    res = cross_validate(mdl, X_train_scaled, y_train, cv=cv, scoring=SCORING, n_jobs=-1)
    rows.append({
        "model": name,
        **{f"{m}_mean": res[f"test_{m}"].mean() for m in SCORING},
        **{f"{m}_std": res[f"test_{m}"].std() for m in SCORING},
    })
for name, mdl in models_unscaled.items():
    res = cross_validate(mdl, X_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1)
    rows.append({
        "model": name,
        **{f"{m}_mean": res[f"test_{m}"].mean() for m in SCORING},
        **{f"{m}_std": res[f"test_{m}"].std() for m in SCORING},
    })

model_comparison = pd.DataFrame(rows).set_index("model").sort_values("auc_mean", ascending=False)
model_comparison.to_csv(TAB_DIR / "model_comparison.csv")
model_comparison
""")

# ---------------------------------------------------------------------------
md("""## 7. Class Imbalance Handling

Four-way comparison following Lab 5, applied to the best base model from
Section 6 (commonly Gradient Boosting or Random Forest on this dataset). The
resampler **must** sit inside `imblearn.pipeline.Pipeline` so it only runs on
training folds during cross-validation. Resampling the full dataset before
splitting would leak class information into the validation folds.
""")

code("""best_base_name = model_comparison["auc_mean"].idxmax()
print("Best base model from Section 6:", best_base_name)

def fresh_best():
    if best_base_name == "LogisticRegression":
        return LogisticRegression(max_iter=1000, random_state=SEED)
    if best_base_name == "DecisionTree":
        return DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
    if best_base_name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=50, max_depth=3, max_features="sqrt",
            bootstrap=True, random_state=SEED, n_jobs=-1,
        )
    if best_base_name == "GradientBoosting":
        return GradientBoostingClassifier(
            n_estimators=50, learning_rate=0.05, max_depth=3, random_state=SEED
        )
    if best_base_name == "Bagging":
        return BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=SEED),
            n_estimators=50, max_samples=0.8, bootstrap=True,
            random_state=SEED, n_jobs=-1,
        )
    if best_base_name == "AdaBoost":
        return AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=SEED),
            n_estimators=50, learning_rate=0.1, random_state=SEED,
        )
    raise ValueError(best_base_name)

use_scaled = best_base_name == "LogisticRegression"
X_cv_train = X_train_scaled if use_scaled else X_train

variants = {
    "baseline":       fresh_best(),
    "oversample":     ImbPipeline([("ros", RandomOverSampler(random_state=SEED)), ("mdl", fresh_best())]),
    "undersample":    ImbPipeline([("rus", RandomUnderSampler(random_state=SEED)), ("mdl", fresh_best())]),
    "smote":          ImbPipeline([("smote", SMOTE(k_neighbors=5, random_state=SEED)), ("mdl", fresh_best())]),
}

rows = []
for label, est in variants.items():
    res = cross_validate(est, X_cv_train, y_train, cv=cv, scoring=SCORING, n_jobs=-1)
    rows.append({
        "variant": label,
        **{f"{m}_mean": res[f"test_{m}"].mean() for m in SCORING},
        **{f"{m}_std": res[f"test_{m}"].std() for m in SCORING},
    })

imbalance_comparison = pd.DataFrame(rows).set_index("variant")
imbalance_comparison.to_csv(TAB_DIR / "imbalance_comparison.csv")
imbalance_comparison
""")

md("""Lab 6 also supports `class_weight="balanced"` for tree and logistic
models as an alternative to resampling. Uncomment the block below to add it
as a fifth comparison row.
""")

code("""# Optional fifth comparison row: class_weight="balanced" where supported.
if best_base_name in {"LogisticRegression", "DecisionTree", "RandomForest"}:
    if best_base_name == "LogisticRegression":
        cw_est = LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced")
        data_cw = X_train_scaled
    elif best_base_name == "DecisionTree":
        cw_est = DecisionTreeClassifier(
            criterion="entropy", max_depth=4, random_state=SEED, class_weight="balanced"
        )
        data_cw = X_train
    else:
        cw_est = RandomForestClassifier(
            n_estimators=50, max_depth=3, max_features="sqrt",
            bootstrap=True, random_state=SEED, n_jobs=-1, class_weight="balanced",
        )
        data_cw = X_train
    res = cross_validate(cw_est, data_cw, y_train, cv=cv, scoring=SCORING, n_jobs=-1)
    cw_row = {
        **{f"{m}_mean": res[f"test_{m}"].mean() for m in SCORING},
        **{f"{m}_std": res[f"test_{m}"].std() for m in SCORING},
    }
    imbalance_comparison.loc["class_weight_balanced"] = cw_row
    imbalance_comparison.to_csv(TAB_DIR / "imbalance_comparison.csv")
imbalance_comparison
""")

# ---------------------------------------------------------------------------
md("""## 8. Hyperparameter Tuning

`GridSearchCV` with the shared 10-fold CV, matching Lab 6. Grids kept small
because of the 253k-row dataset. Runtime trick permitted by the layout doc:
tune on a random subsample, then refit the winning config on the full training
set.
""")

code("""# Optional subsample for tuning speed; does not touch the test set.
TUNE_SUBSAMPLE = 40_000  # set to None to use the full training set
if TUNE_SUBSAMPLE is not None and len(X_train) > TUNE_SUBSAMPLE:
    idx = X_train.sample(TUNE_SUBSAMPLE, random_state=SEED).index
    X_tune = X_train.loc[idx]
    y_tune = y_train.loc[idx]
else:
    X_tune, y_tune = X_train, y_train

grids = {
    "DecisionTree": (
        DecisionTreeClassifier(random_state=SEED),
        {
            "criterion": ["gini", "entropy"],
            "max_depth": [3, 5, 7, 10],
            "max_leaf_nodes": [None, 20, 50],
        },
    ),
    "RandomForest": (
        RandomForestClassifier(random_state=SEED, n_jobs=-1),
        {
            "n_estimators": [50, 100],
            "max_depth": [3, 5, 10],
            "max_features": ["sqrt", "log2"],
        },
    ),
    "GradientBoosting": (
        GradientBoostingClassifier(random_state=SEED),
        {
            "n_estimators": [50, 100],
            "learning_rate": [0.05, 0.1],
            "max_depth": [2, 3],
        },
    ),
}

# Tune the winning base model plus one strong alternative (GradientBoosting by default).
to_tune = {best_base_name} if best_base_name in grids else set()
to_tune.add("GradientBoosting")

best_tuned = {}
for name in to_tune:
    est, grid = grids[name]
    gs = GridSearchCV(est, grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True)
    gs.fit(X_tune, y_tune)
    print(f"{name}: best AUC={gs.best_score_:.4f}")
    print("  best params:", gs.best_params_)
    print("  best estimator params:", gs.best_estimator_.get_params())
    best_tuned[name] = gs

# Report each tuned model's CV AUC on the tuning subsample.
pd.Series({k: v.best_score_ for k, v in best_tuned.items()}, name="cv_auc").sort_values(ascending=False)
""")

# ---------------------------------------------------------------------------
md("""## 9. Final Model Selection and Test-Set Evaluation

Pick the single best configuration from Sections 6–8, refit on the full
training set, and score on the frozen test set exactly once.
""")

code("""# Pick the tuned model with the highest CV AUC.
final_name = max(best_tuned, key=lambda k: best_tuned[k].best_score_)
final_model = best_tuned[final_name].best_estimator_.__class__(**best_tuned[final_name].best_params_, random_state=SEED)
print("Final model:", final_name)
print("Params:", final_model.get_params())

USE_SCALED_FINAL = final_name == "LogisticRegression"
X_train_final = X_train_scaled if USE_SCALED_FINAL else X_train
X_test_final  = X_test_scaled  if USE_SCALED_FINAL else X_test

final_model.fit(X_train_final, y_train)

# --- Test-set metrics (touched once) ---
y_pred = final_model.predict(X_test_final)
y_proba = final_model.predict_proba(X_test_final)[:, 1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC AUC :", roc_auc_score(y_test, y_proba))
print("\\nClassification report:\\n", classification_report(y_test, y_pred))
""")

code("""# Confusion matrix
fig, ax = plt.subplots()
ConfusionMatrixDisplay.from_estimator(final_model, X_test_final, y_test, ax=ax, cmap="Blues")
ax.set_title(f"Confusion Matrix — {final_name}")
plt.tight_layout()
plt.savefig(FIG_DIR / "final_confusion_matrix.png", dpi=150)
plt.show()
""")

code("""# ROC curve for the final model
fig, ax = plt.subplots()
RocCurveDisplay.from_estimator(final_model, X_test_final, y_test, ax=ax)
ax.set_title(f"ROC — {final_name}")
plt.tight_layout()
plt.savefig(FIG_DIR / "final_roc_curve.png", dpi=150)
plt.show()
""")

code("""# Overlay ROC comparing all core models on the test set
core_models = {
    "LogisticRegression": (LogisticRegression(max_iter=1000, random_state=SEED), True),
    "DecisionTree": (DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED), False),
    "RandomForest": (
        RandomForestClassifier(n_estimators=50, max_depth=3, max_features="sqrt",
                               bootstrap=True, random_state=SEED, n_jobs=-1),
        False,
    ),
    "GradientBoosting": (
        GradientBoostingClassifier(n_estimators=50, learning_rate=0.05, max_depth=3, random_state=SEED),
        False,
    ),
}

fig, ax = plt.subplots()
for name, (mdl, use_scaled_m) in core_models.items():
    Xt = X_train_scaled if use_scaled_m else X_train
    Xe = X_test_scaled  if use_scaled_m else X_test
    mdl.fit(Xt, y_train)
    proba = mdl.predict_proba(Xe)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, proba):.3f})")
ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC overlay — core models (test set)")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "roc_overlay_core_models.png", dpi=150)
plt.show()
""")

code("""# Lift curve — Lab 5 style. Sort by predicted proba, cumulative TP vs random baseline.
order = np.argsort(-y_proba)
y_sorted = y_test.values[order]
cum_tp = np.cumsum(y_sorted)
total_pos = y_sorted.sum()
total_n = len(y_sorted)
pct_targeted = np.arange(1, total_n + 1) / total_n
cum_tp_rate = cum_tp / total_pos
baseline = pct_targeted  # random targeting recovers x% of positives at x% contacted
lift = cum_tp_rate / baseline

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].plot(pct_targeted, cum_tp_rate, label="Model")
axes[0].plot(pct_targeted, baseline, "k--", label="Random")
axes[0].set_xlabel("Proportion of population targeted")
axes[0].set_ylabel("Proportion of positives captured")
axes[0].set_title("Cumulative gains")
axes[0].legend()
axes[1].plot(pct_targeted, lift)
axes[1].axhline(1.0, color="k", linestyle="--", alpha=0.5)
axes[1].set_xlabel("Proportion of population targeted")
axes[1].set_ylabel("Lift")
axes[1].set_title("Lift curve")
plt.tight_layout()
plt.savefig(FIG_DIR / "final_lift_curve.png", dpi=150)
plt.show()
""")

# ---------------------------------------------------------------------------
md("""## 10. Interpretability

Two business-legible views: logistic regression odds ratios (Lab 3) and tree
ensemble feature importances (Lab 6). Both are saved to `outputs/` as PNGs
and combined into a single CSV.
""")

code("""# Logistic Regression odds ratios (Lab 3)
lr_interp = LogisticRegression(max_iter=1000, random_state=SEED)
lr_interp.fit(X_train_scaled, y_train)
odds = pd.Series(np.exp(lr_interp.coef_[0]), index=FEATURE_COLUMNS).sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(8, 7))
odds.plot(kind="barh", ax=ax, color="#4C72B0")
ax.invert_yaxis()
ax.axvline(1.0, color="k", linestyle="--", alpha=0.5)
ax.set_title("Logistic Regression odds ratios (scaled features)")
ax.set_xlabel("exp(coefficient)")
plt.tight_layout()
plt.savefig(FIG_DIR / "interp_odds_ratios.png", dpi=150)
plt.show()
odds
""")

code("""# Tree ensemble feature importance from the final model (if tree-based).
if hasattr(final_model, "feature_importances_"):
    importances = pd.Series(final_model.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)
    importance_source = final_name
else:
    # Fallback: fit a GradientBoosting on the training data for importances.
    gb = GradientBoostingClassifier(n_estimators=50, learning_rate=0.05, max_depth=3, random_state=SEED)
    gb.fit(X_train, y_train)
    importances = pd.Series(gb.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)
    importance_source = "GradientBoosting (fallback)"

fig, ax = plt.subplots(figsize=(8, 7))
importances.plot(kind="barh", ax=ax, color="#DD8452")
ax.invert_yaxis()
ax.set_title(f"Feature importance — {importance_source}")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig(FIG_DIR / "interp_feature_importance.png", dpi=150)
plt.show()

interp_table = pd.DataFrame({
    "odds_ratio_logreg": odds,
    "importance_tree": importances,
}).sort_values("importance_tree", ascending=False)
interp_table.to_csv(TAB_DIR / "feature_importance.csv")
interp_table
""")

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT_NB.write_text(json.dumps(notebook, indent=1))
print(f"Wrote {OUT_NB} ({len(cells)} cells)")

# ---- Also emit a plain-Python script that runs the full pipeline --------
py_parts = [
    '"""Phase 2 pipeline — generated from build_notebook.py.',
    "",
    "Runs every step of notebooks/phase2_main.ipynb end-to-end and writes all",
    "figures to outputs/figures/ and all tables to outputs/tables/.",
    "",
    "Usage:",
    "    python3 phase2_main.py",
    '"""',
    "import matplotlib",
    "matplotlib.use('Agg')  # headless backend so plt.show() never blocks",
    "",
]
for c in cells:
    src = "".join(c["source"])
    if c["cell_type"] == "markdown":
        for line in src.splitlines():
            py_parts.append("# " + line if line else "#")
        py_parts.append("")
    else:
        py_parts.append(src.rstrip())
        py_parts.append("")

OUT_PY.write_text("\n".join(py_parts) + "\n")
print(f"Wrote {OUT_PY}")
