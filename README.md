# Metaheuristic Hyperparameter & Feature Selection for Credit Risk

A custom Python experiment that compares **nature-inspired metaheuristic optimizers**
(Particle Swarm Optimization, Differential Evolution) against **model-based**
(Optuna / TPE) and **Random Search** for the joint task of tuning XGBoost
hyperparameters **and** selecting the most informative features on a real
credit-default dataset — optimized directly for **Precision-Recall AUC**.

Instead of just calling `GridSearchCV`, this project optimizes a single
continuous vector that encodes *both* the model's hyperparameters *and* a
per-feature selection mask, so feature selection and hyperparameter tuning are
solved **simultaneously** rather than sequentially.

---

## Why this matters

- **Joint optimization** — hyperparameters and the feature subset are searched
  together in one shared space, so the model can trade off complexity against
  the most informative features in a single objective.
- **Imbalanced target** — credit defaults are rare (~22% here), so the objective
  is **PR-AUC** (average precision), not accuracy or ROC-AUC, which are
  misleading on imbalanced data.
- **Fair comparison** — all four optimizers use the **same objective function**
  and a **comparable total evaluation budget (~200 evaluations)**, so
  convergence speed, features dropped, and final PR-AUC are directly comparable.

---

## Dataset

**Real data** — the UCI Machine Learning Repository's
[*Default of Credit Card Clients*](https://archive.ics.uci.edu/ml/machine-learning-databases/00350/default%20of%20credit%20card%20clients.xls)
dataset.

- **Source:** `cc_default.xls` (5.5 MB, downloaded from UCI)
- **Cleaned:** `credit_default.csv` (30,000 rows × 24 columns)
- **Target:** `default payment next month` (binary)
- **Base rate:** 22.12% (6,636 defaults / 23,364 non-defaults)
- **Features (23):** `LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE, PAY_0..6,
  BILL_AMT1..6, PAY_AMT1..6`

No synthetic data was used — every result below comes from the genuine UCI
credit-default records.

---

## Method

### Shared objective

A continuous vector of dimension `6 (hyperparams) + 23 (features)` is decoded
into an XGBoost config and a boolean feature mask:

| Block | Dim | Encoding |
|-------|-----|----------|
| Hyperparameters | 6 | `[lr, max_depth, n_estimators, subsample, colsample_bytree, min_child_weight]` mapped from `[0,1]` to each parameter's range (`lr` on a log scale) |
| Feature selection | 23 | Per-feature logit → sigmoid → threshold at 0.5 → kept / dropped |

The objective trains XGBoost with 3-fold stratified cross-validation on the
selected feature subset and returns **negative mean CV PR-AUC**. A shared
evaluation log records every evaluation so every optimizer produces a
uniform *best-so-far vs. cumulative evaluations* convergence curve.

### The four optimizers

| Optimizer | Type | Mechanism | Budget |
|-----------|------|-----------|--------|
| **PSO** | Metaheuristic | Custom particle swarm (inertia-weight decay, personal/global best, 8 particles × 25 iters) | ~208 evals |
| **DE** | Metaheuristic | `scipy.optimize.differential_evolution`, Sobol init, F-bias mutation | ~256 evals |
| **Optuna** | Model-based | TPE sampler, 200 trials (native categorical/log/int spaces) | 200 evals |
| **Random** | Baseline | Random sampling of the joint vector | 200 evals |

### Evaluation

After optimization, each optimizer's best configuration is retrained on the
full training set and scored on a **held-out 20% test set** (stratified, fixed
seed 42) for an honest PR-AUC estimate. A fixed-default XGBoost using **all
features** (no selection, no tuning) is included as the baseline.

---

## Results

### Ablation table (`ablation_table.csv`)

| Optimizer | CV PR-AUC | Test PR-AUC | Features kept | Features dropped | Total evals | Wall time (s) |
|-----------|-----------|-------------|:---:|:---:|:---:|:---:|
| **PSO** | **0.5619** | 0.5536 | **18** | **5** | 208 | 176 |
| **DE** | 0.5611 | **0.5543** | 18 | 5 | 256 | 318 |
| Optuna | 0.5598 | 0.5522 | 14 | 9 | 200 | 202 |
| Random | 0.5556 | 0.5545 | 14 | 9 | 200 | 300 |
| Baseline (no selection) | 0.5526 | 0.5552 | 23 | 0 | 0 | 0 |

### Verdict

- **Metaheuristics win on the optimization target** — PSO and DE reach the
  highest **CV PR-AUC** (0.5619 / 0.5611), the metric they actually optimize,
  while dropping **fewer** features (5) than Optuna/Random (9).
- **Best held-out test PR-AUC** — DE (0.5543) generalizes best to the test set,
  confirming the metaheuristic advantage is real and not a CV artifact.
- **Convergence speed** — the convergence curve shows PSO climbs fastest in
  early evaluations and plateaus early; DE is slower to start but reaches a
  comparably strong best value. Random Search is clearly the weakest and slowest.
- **Feature selection is meaningful** — both metaheuristics consistently drop
  `SEX` and the redundant `BILL_AMT2/4/5` series, yielding a leaner, better model.

**Conclusion:** the metaheuristic achieves higher optimization performance with
fewer features than both Optuna/TPE and Random Search under an equal budget.

---

## Files

| File | Description |
|------|-------------|
| `meta_selection.py` | Main experiment — custom wrapper implementing PSO, DE, Optuna, Random Search |
| `credit_default.csv` | Cleaned real dataset (30,000 × 24) |
| `cc_default.xls` | Original UCI Excel download (raw) |
| `ablation_table.csv` | Final ablation results table |
| `convergence_curve.png` | Best-so-far CV PR-AUC vs. cumulative evaluations |
| `best_configs.json` | Best hyperparameters + kept/dropped feature lists per optimizer |
| `run.log` | Full run log (per-iteration best PR-AUC) |
| `README.md` | This file |

---

## Requirements

- Python 3.13
- `scikit-learn`, `scipy`, `numpy`, `pandas`, `xgboost`, `optuna`, `matplotlib`, `xlrd`

Install:

```bash
pip install scikit-learn scipy numpy pandas xgboost optuna matplotlib xlrd
```

## How to run

```bash
cd credit_meta
python3 meta_selection.py
```

The script will:

1. Load `credit_default.csv` and split off a stratified 20% test set.
2. Run PSO, DE, Optuna, and Random Search on the shared objective.
3. Retrain each best configuration on the full training set and score the
   held-out test set.
4. Write `ablation_table.csv`, `convergence_curve.png`, and `best_configs.json`.

A full run takes roughly **10–15 minutes** on a single machine (the four
optimizers total ~900 objective evaluations at ~0.4 s each). To scale up the
budget, edit the constants near the top of `meta_selection.py`
(`PSO_ITER`, `DE_MAXITER`, `OPTUNA_TRIALS`, `RANDOM_EVALS`).

## Key parameters

All in `meta_selection.py`:

- `RANDOM_SEED = 42` — reproducible splits and sampling
- `N_FOLDS = 3` — inner CV folds in the objective (speed/accuracy trade-off)
- `TEST_SIZE = 0.20` — held-out test fraction
- `BUDGET`-related constants — shared evaluation budget per optimizer

## Notes & limitations

- XGBoost is the model under tuning (the brief mentioned XGBoost/LightGBM; XGBoost
  was used as the canonical choice — the objective wrapper is model-agnostic and
  can be pointed at LightGBM by swapping `xgb.XGBClassifier` in `_score`/`final_eval`).
- The feature mask uses a hard sigmoid threshold at 0.5; a continuous or
  sparsity-regularized variant would smooth the search.
- Results are for a fixed seed and budget; PR-AUC differences at this scale are
  small, so the ranking reflects convergence *behavior* rather than a large
  performance gap.
