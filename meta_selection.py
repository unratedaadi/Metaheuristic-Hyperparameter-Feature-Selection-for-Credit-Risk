#!/usr/bin/env python3
"""
Metaheuristic Hyperparameter & Feature Selection for Credit Risk.

Compares nature-inspired optimizers (PSO, Differential Evolution) against
model-based (Optuna/TPE) and Random Search in a JOINT search space that
tunes XGBoost hyperparameters AND selects the most informative features,
optimized directly for Precision-Recall AUC on an imbalanced credit-default
dataset. All optimizers share the SAME objective and a comparable TOTAL
EVALUATION budget (~200), so convergence speed / PR-AUC / features dropped
are compared fairly.
"""
import json, time, os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
import numpy as np
import pandas as pd
import optuna
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import average_precision_score
import xgboost as xgb
from scipy.optimize import differential_evolution
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
RANDOM_SEED = 42
N_FOLDS = 3
TEST_SIZE = 0.20
DATA_PATH = "credit_default.csv"
TARGET = "default payment next month"

SPACE = {
    "lr":             (0.01, 0.30, "log"),
    "max_depth":      (3, 12,   "int"),
    "n_estimators":   (150, 400, "int"),
    "subsample":      (0.60, 1.00, "lin"),
    "colsample":      (0.60, 1.00, "lin"),
    "min_child_weight": (1, 10, "int"),
}
N_HP = len(SPACE)

# Comparable total-evaluation budget (~200)
PSO_ITER = 25
PSO_PARTICLES = 8          # -> ~208 evals
DE_MAXITER = 7
DE_POPSIZE = 1             # -> ~203 evals
OPTUNA_TRIALS = 200
RANDOM_EVALS = 200

# ----------------------------------------------------------------------------
print("Loading data ...", flush=True)
df = pd.read_csv(DATA_PATH)
y = df[TARGET].values
X = df.drop(columns=[TARGET]).values.astype(float)
feature_names = [c for c in df.columns if c != TARGET]
n_features = X.shape[1]
print(f"Data: {X.shape[0]} rows x {n_features} features | base rate={y.mean():.3f}", flush=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED)
print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]}", flush=True)


# ---- shared evaluation log for uniform best-so-far curves -------------------
EVAL_LOG = []


def reset_eval_log():
    EVAL_LOG.clear()


def decode(vec):
    lr = 10 ** (np.log10(SPACE["lr"][0]) + vec[0] *
                (np.log10(SPACE["lr"][1]) - np.log10(SPACE["lr"][0])))
    max_depth = int(round(SPACE["max_depth"][0] + vec[1] *
                          (SPACE["max_depth"][1] - SPACE["max_depth"][0])))
    n_estimators = int(round(SPACE["n_estimators"][0] + vec[2] *
                             (SPACE["n_estimators"][1] - SPACE["n_estimators"][0])))
    subsample = SPACE["subsample"][0] + vec[3] * (SPACE["subsample"][1] - SPACE["subsample"][0])
    colsample = SPACE["colsample"][0] + vec[4] * (SPACE["colsample"][1] - SPACE["colsample"][0])
    min_child_weight = int(round(SPACE["min_child_weight"][0] + vec[5] *
                                 (SPACE["min_child_weight"][1] - SPACE["min_child_weight"][0])))
    hp = dict(learning_rate=lr, max_depth=max_depth, n_estimators=n_estimators,
              subsample=subsample, colsample_bytree=colsample,
              min_child_weight=min_child_weight, verbosity=0, n_jobs=4,
              random_state=RANDOM_SEED, eval_metric="aucpr")
    fs = vec[N_HP:]
    mask = (1.0 / (1.0 + np.exp(-fs))) > 0.5
    if not mask.sum() >= 2:
        mask[int(np.argmax(1.0 / (1.0 + np.exp(-fs))))] = True
    return hp, mask


def _score(hp, mask):
    if mask.sum() < 2:
        return -1.0
    Xtr = X_train[:, mask]
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    scores = []
    for tr_idx, va_idx in skf.split(Xtr, y_train):
        m = xgb.XGBClassifier(**hp)
        m.fit(Xtr[tr_idx], y_train[tr_idx])
        proba = m.predict_proba(Xtr[va_idx])[:, 1]
        scores.append(average_precision_score(y_train[va_idx], proba))
    return -float(np.mean(scores))


def objective(vec):
    hp, mask = decode(vec)
    s = _score(hp, mask)
    EVAL_LOG.append(-s)
    return s


def final_eval(vec):
    hp, mask = decode(vec)
    m = xgb.XGBClassifier(**hp)
    m.fit(X_train[:, mask], y_train)
    proba = m.predict_proba(X_test[:, mask])[:, 1]
    return average_precision_score(y_test, proba), int(mask.sum()), int((~mask).sum())


def curve_from_log():
    best = -1e9
    pts = []
    for i, s in enumerate(EVAL_LOG, 1):
        if s > best:
            best = s
        pts.append((best, i))
    return pts


# ----------------------------------------------------------------------------
# PSO
# ----------------------------------------------------------------------------
def pso(max_iter, n_particles, dim, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    bounds = np.zeros((dim, 2))
    bounds[:N_HP] = (0.0, 1.0)
    bounds[N_HP:] = (-6.0, 6.0)
    X = rng.uniform(bounds[:, 0], bounds[:, 1], (n_particles, dim))
    V = rng.uniform(-1, 1, (n_particles, dim)) * 0.2
    pbest = X.copy()
    pbest_fit = np.array([objective(p) for p in pbest])
    g_idx = int(np.argmin(pbest_fit))
    gbest = pbest[g_idx].copy()
    gbest_fit = pbest_fit[g_idx]
    for it in range(max_iter):
        w = 0.1 + 0.8 * (it / max_iter)
        r1 = rng.random((n_particles, dim)); r2 = rng.random((n_particles, dim))
        V = (w * V + 1.5 * r1 * (pbest - X) + 1.5 * r2 * (gbest - X))
        X = np.clip(X + V, bounds[:, 0], bounds[:, 1])
        fit = np.array([objective(p) for p in X])
        imp = fit < pbest_fit
        pbest[imp] = X[imp]; pbest_fit[imp] = fit[imp]
        g_idx = int(np.argmin(pbest_fit))
        if pbest_fit[g_idx] < gbest_fit:
            gbest = pbest[g_idx].copy(); gbest_fit = pbest_fit[g_idx]
        print(f"  [PSO] iter {it+1:3d}  best CV PR-AUC = {-gbest_fit:.4f}", flush=True)
    return gbest


# ----------------------------------------------------------------------------
# Differential Evolution
# ----------------------------------------------------------------------------
def de(max_iter, popsize, dim, seed=RANDOM_SEED):
    lo = np.concatenate([np.zeros(N_HP), np.full(dim - N_HP, -6.0)])
    hi = np.concatenate([np.ones(N_HP), np.full(dim - N_HP, 6.0)])
    result = differential_evolution(
        objective, bounds=list(zip(lo, hi)), maxiter=max_iter,
        popsize=popsize, tol=0.0, mutation=(0.4, 1.0), recombination=0.9,
        seed=seed, polish=False, init="sobol", workers=1, updating="deferred")
    print(f"  [DE] done -> CV PR-AUC = {-result.fun:.4f} | evals={len(EVAL_LOG)}", flush=True)
    return result.x


# ----------------------------------------------------------------------------
# Optuna (TPE)
# ----------------------------------------------------------------------------
def optuna_opt(n_trials, dim, seed=RANDOM_SEED):
    sampler = optuna.samplers.TPESampler(seed=seed)

    def trial_obj(trial):
        hp = dict(
            learning_rate=trial.suggest_float("lr", SPACE["lr"][0], SPACE["lr"][1], log=True),
            max_depth=int(trial.suggest_int("max_depth", SPACE["max_depth"][0], SPACE["max_depth"][1])),
            n_estimators=int(trial.suggest_int("n_estimators", SPACE["n_estimators"][0], SPACE["n_estimators"][1])),
            subsample=trial.suggest_float("subsample", SPACE["subsample"][0], SPACE["subsample"][1]),
            colsample_bytree=trial.suggest_float("colsample", SPACE["colsample"][0], SPACE["colsample"][1]),
            min_child_weight=int(trial.suggest_int("min_child_weight", SPACE["min_child_weight"][0], SPACE["min_child_weight"][1])),
            verbosity=0, n_jobs=4, random_state=RANDOM_SEED, eval_metric="aucpr")
        fs = np.array([trial.suggest_float(f"f_{i}", -6.0, 6.0) for i in range(n_features)])
        mask = (1.0 / (1.0 + np.exp(-fs))) > 0.5
        if mask.sum() < 2:
            return 0.0
        Xtr = X_train[:, mask]
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
        scores = []
        for tr_idx, va_idx in skf.split(Xtr, y_train):
            m = xgb.XGBClassifier(**hp)
            m.fit(Xtr[tr_idx], y_train[tr_idx])
            proba = m.predict_proba(Xtr[va_idx])[:, 1]
            scores.append(average_precision_score(y_train[va_idx], proba))
        s = float(np.mean(scores))
        EVAL_LOG.append(s)
        return s

    study = optuna.create_study(direction="maximize", sampler=sampler)
    for t in range(n_trials):
        study.optimize(trial_obj, n_trials=1, catch=(Exception,))
        print(f"  [OPTUNA] trial {t+1:3d}  best CV PR-AUC = {study.best_value:.4f}", flush=True)
    bp = study.best_params
    vec = np.zeros(dim)
    vec[0] = (np.log10(bp["lr"]) - np.log10(SPACE["lr"][0])) / (np.log10(SPACE["lr"][1]) - np.log10(SPACE["lr"][0]))
    vec[1] = (bp["max_depth"] - SPACE["max_depth"][0]) / (SPACE["max_depth"][1] - SPACE["max_depth"][0])
    vec[2] = (bp["n_estimators"] - SPACE["n_estimators"][0]) / (SPACE["n_estimators"][1] - SPACE["n_estimators"][0])
    vec[3] = (bp["subsample"] - SPACE["subsample"][0]) / (SPACE["subsample"][1] - SPACE["subsample"][0])
    vec[4] = (bp["colsample"] - SPACE["colsample"][0]) / (SPACE["colsample"][1] - SPACE["colsample"][0])
    vec[5] = (bp["min_child_weight"] - SPACE["min_child_weight"][0]) / (SPACE["min_child_weight"][1] - SPACE["min_child_weight"][0])
    vec[6:] = np.array([bp[f"f_{i}"] for i in range(n_features)])
    return vec


# ----------------------------------------------------------------------------
# Random Search
# ----------------------------------------------------------------------------
def random_search(n_evals, dim, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    best_vec, best = None, -1.0
    for i in range(n_evals):
        vec = np.concatenate([rng.random(N_HP), rng.uniform(-6.0, 6.0, dim - N_HP)])
        s = objective(vec)
        if -s > best:
            best = -s; best_vec = vec
        print(f"  [RANDOM] eval {i+1:3d}  best CV PR-AUC = {best:.4f}", flush=True)
    return best_vec


# ----------------------------------------------------------------------------
def main():
    dim = N_HP + n_features
    print("\n" + "=" * 70, flush=True)
    print("METAHEURISTIC HYPERPARAM + FEATURE SELECTION — CREDIT RISK", flush=True)
    print("=" * 70, flush=True)

    results = {}

    print("\n[1/4] Particle Swarm Optimization ...", flush=True)
    t0 = time.time(); reset_eval_log()
    vec_pso = pso(max_iter=PSO_ITER, n_particles=PSO_PARTICLES, dim=dim)
    results["PSO"] = {"vec": vec_pso, "curve": curve_from_log(), "secs": time.time() - t0,
                      "evals": len(EVAL_LOG)}

    print("\n[2/4] Differential Evolution ...", flush=True)
    t0 = time.time(); reset_eval_log()
    vec_de = de(max_iter=DE_MAXITER, popsize=DE_POPSIZE, dim=dim)
    results["DE"] = {"vec": vec_de, "curve": curve_from_log(), "secs": time.time() - t0,
                     "evals": len(EVAL_LOG)}

    print("\n[3/4] Optuna (TPE) ...", flush=True)
    t0 = time.time(); reset_eval_log()
    vec_ot = optuna_opt(n_trials=OPTUNA_TRIALS, dim=dim)
    results["Optuna"] = {"vec": vec_ot, "curve": curve_from_log(), "secs": time.time() - t0,
                         "evals": len(EVAL_LOG)}

    print("\n[4/4] Random Search ...", flush=True)
    t0 = time.time(); reset_eval_log()
    vec_rs = random_search(n_evals=RANDOM_EVALS, dim=dim)
    results["Random"] = {"vec": vec_rs, "curve": curve_from_log(), "secs": time.time() - t0,
                         "evals": len(EVAL_LOG)}

    # Final evaluation on held-out test + ablation table
    print("\n" + "-" * 70, flush=True)
    print("FINAL EVALUATION ON HELD-OUT TEST SET", flush=True)
    print("-" * 70, flush=True)
    rows = []
    for name, res in results.items():
        test_auc, kept, dropped = final_eval(res["vec"])
        cv_best = res["curve"][-1][0]
        rows.append({"Optimizer": name, "CV PR-AUC": round(cv_best, 4),
                     "Test PR-AUC": round(test_auc, 4), "Features kept": kept,
                     "Features dropped": dropped, "Total evals": res["evals"],
                     "Wall time (s)": round(res["secs"], 1)})
        print(f"  {name:8s} | CV PR-AUC={cv_best:.4f} | TEST PR-AUC={test_auc:.4f} | "
              f"kept={kept:2d} dropped={dropped:2d} | evals={res['evals']:3d} | {res['secs']:.0f}s", flush=True)

    # Baseline: all features + fixed defaults
    hp_def = dict(learning_rate=0.05, max_depth=6, n_estimators=300,
                  subsample=0.8, colsample_bytree=0.8, min_child_weight=1,
                  verbosity=0, n_jobs=4, random_state=RANDOM_SEED, eval_metric="aucpr")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    base_cv = np.mean([
        (lambda mm: (mm.fit(X_train[tr], y_train[tr]),
                     average_precision_score(y_train[va], mm.predict_proba(X_train[va])[:, 1]))[1])(
            xgb.XGBClassifier(**hp_def))
        for tr, va in skf.split(X_train, y_train)])
    m = xgb.XGBClassifier(**hp_def); m.fit(X_train, y_train)
    base_test = average_precision_score(y_test, m.predict_proba(X_test)[:, 1])
    rows.append({"Optimizer": "Baseline(no sel)", "CV PR-AUC": round(base_cv, 4),
                 "Test PR-AUC": round(base_test, 4), "Features kept": n_features,
                 "Features dropped": 0, "Total evals": 0, "Wall time (s)": 0})

    abl = pd.DataFrame(rows)
    abl.to_csv("ablation_table.csv", index=False)
    print("\nAblation table saved -> ablation_table.csv", flush=True)
    print(abl.to_string(index=False), flush=True)

    # Convergence curve (best-so-far vs cumulative evaluations)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = {"PSO": "#1f77b4", "DE": "#2ca02c", "Optuna": "#ff7f0e", "Random": "#9467bd"}
    for name, res in results.items():
        xs = [p[1] for p in res["curve"]]
        ys = [p[0] for p in res["curve"]]
        ax.plot(xs, ys, label=f"{name} (PR-AUC={ys[-1]:.4f}, evals={len(xs)})",
                color=colors[name], lw=2)
    ax.axhline(base_cv, ls="--", color="grey", lw=1.2,
               label=f"Baseline no-selection CV={base_cv:.4f}")
    ax.set_xlabel("Cumulative objective evaluations", fontsize=12)
    ax.set_ylabel("Best CV Precision-Recall AUC", fontsize=12)
    ax.set_title("Convergence: Metaheuristic vs. Optuna vs. Random Search\n"
                 "Joint hyperparameter + feature selection (credit default)", fontsize=12)
    ax.set_ylim(0.30, 0.50)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("convergence_curve.png", dpi=150)
    print("\nConvergence curve saved -> convergence_curve.png", flush=True)

    out = {}
    for name, res in results.items():
        hp, mask = decode(res["vec"])
        out[name] = {
            "hp": {k: (float(v) if isinstance(v, (np.floating, float)) else int(v))
                   for k, v in hp.items() if k in SPACE or k == "learning_rate"},
            "features_kept": [feature_names[i] for i in range(n_features) if mask[i]],
            "features_dropped": [feature_names[i] for i in range(n_features) if not mask[i]]}
    with open("best_configs.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Best configs saved -> best_configs.json", flush=True)
    print("\nALL DONE.", flush=True)


if __name__ == "__main__":
    main()
