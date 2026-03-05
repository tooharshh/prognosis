from __future__ import annotations

import json
import logging
import warnings

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import shap
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.linear_model import Ridge

import config as cfg
import preprocess as pp
from models import InterpolationBaseline
from utils import compute_metrics, inverse_log, set_seeds, setup_logging

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
log = setup_logging()


def _anchored_lgbm(model, X, anchor_log):
    """Anchored prediction: expm1(clip(log_newton_remaining + residual, 0))."""
    return np.expm1(np.clip(anchor_log + model.predict(X), 0.0, None))


def _anchored_cat(model, X, anchor_log):
    """Anchored prediction: expm1(clip(log_newton_remaining + residual, 0))."""
    return np.expm1(np.clip(anchor_log + model.predict(X), 0.0, None))


def tune_lgbm(train, val, train_raw, val_raw, n_trials=cfg.LGBM_OPTUNA_TRIALS):
    log.info("Tuning LightGBM (%d trials)", n_trials)
    X_tr, y_tr = train[cfg.FEATURE_COLS], train["residual_target"]
    X_va, y_va = val[cfg.FEATURE_COLS], val["residual_target"]
    y_va_real = val_raw["elapsed_time"].values

    def objective(trial):
        p = dict(
            n_estimators=3000,
            num_leaves=trial.suggest_int("num_leaves", 15, 63),
            max_depth=trial.suggest_int("max_depth", 3, 7),
            learning_rate=trial.suggest_float("learning_rate", 5e-3, 0.05, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 20, 80),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 0.1, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1.0, 10.0, log=True),
            objective="huber", metric="mae", verbose=-1, random_state=cfg.SEED,
        )
        m = lgb.LGBMRegressor(**p)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
              callbacks=[lgb.early_stopping(cfg.LGBM_EARLY_STOPPING, verbose=False),
                         lgb.log_evaluation(-1)])
        pred_val = _anchored_lgbm(m, X_va, val_raw["log_newton_remaining"].values)
        pred_tr = _anchored_lgbm(m, X_tr, train_raw["log_newton_remaining"].values)
        val_mae = float(np.mean(np.abs(y_va_real - pred_val)))
        train_mae = float(np.mean(np.abs(train_raw["elapsed_time"].values - pred_tr)))
        # Penalise large train-val gap to discourage overfitting
        gap_penalty = max(0.0, val_mae - train_mae) * 0.15
        return val_mae + gap_penalty

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=cfg.SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    log.info("LightGBM best MAE: %.2fs (trial %d)", study.best_value, study.best_trial.number)
    _plot_optuna(study, "lgbm")
    return {**cfg.LGBM_PARAMS, **study.best_params}


def tune_catboost(train, val, train_raw, val_raw, n_trials=cfg.CATBOOST_OPTUNA_TRIALS):
    log.info("Tuning CatBoost (%d trials)", n_trials)
    X_tr, y_tr = train[cfg.FEATURE_COLS].values, train["residual_target"].values
    X_va, y_va = val[cfg.FEATURE_COLS].values, val["residual_target"].values
    y_va_real = val_raw["elapsed_time"].values

    def objective(trial):
        p = dict(
            iterations=2000,
            depth=trial.suggest_int("depth", 4, 10),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            random_strength=trial.suggest_float("random_strength", 0.1, 2.0),
            bagging_temperature=trial.suggest_float("bagging_temperature", 0.3, 1.5),
            loss_function="RMSE", eval_metric="MAE",
            od_type="Iter", od_wait=80, random_seed=cfg.SEED, verbose=0,
        )
        m = CatBoostRegressor(**p)
        m.fit(X_tr, y_tr, eval_set=(X_va, y_va), use_best_model=True, verbose=0)
        pred = _anchored_cat(m, X_va, val_raw["log_newton_remaining"].values)
        return float(np.mean(np.abs(y_va_real - pred)))

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=cfg.SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    log.info("CatBoost best MAE: %.2fs (trial %d)", study.best_value, study.best_trial.number)
    _plot_optuna(study, "catboost")
    return {**cfg.CATBOOST_PARAMS, **study.best_params}


def train_lgbm_final(train, val, params):
    log.info("Training final LightGBM")
    m = lgb.LGBMRegressor(**params)
    m.fit(
        train[cfg.FEATURE_COLS], train["residual_target"],
        eval_set=[(val[cfg.FEATURE_COLS], val["residual_target"])],
        callbacks=[lgb.early_stopping(cfg.LGBM_EARLY_STOPPING, verbose=False),
                   lgb.log_evaluation(-1)],
    )
    log.info("  best iteration: %d", m.best_iteration_)
    return m


def train_lgbm_retrain(combined, params, n_iterations):
    """Retrain LightGBM on combined train+val with fixed iteration count."""
    log.info("Retraining LightGBM on combined data (%d iters)", n_iterations)
    p = {**params, "n_estimators": n_iterations}
    m = lgb.LGBMRegressor(**p)
    m.fit(combined[cfg.FEATURE_COLS], combined["residual_target"],
          callbacks=[lgb.log_evaluation(-1)])
    return m


def train_catboost_final(train, val, params):
    log.info("Training final CatBoost")
    m = CatBoostRegressor(**params)
    m.fit(
        train[cfg.FEATURE_COLS].values, train["residual_target"].values,
        eval_set=(val[cfg.FEATURE_COLS].values, val["residual_target"].values),
        use_best_model=True, verbose=0,
    )
    log.info("  best iteration: %d", m.best_iteration_)
    return m


def train_catboost_retrain(combined, params, n_iterations):
    """Retrain CatBoost on combined train+val with fixed iteration count."""
    log.info("Retraining CatBoost on combined data (%d iters)", n_iterations)
    p = {**params, "iterations": n_iterations, "od_wait": 999999}
    m = CatBoostRegressor(**p)
    m.fit(combined[cfg.FEATURE_COLS].values, combined["residual_target"].values, verbose=0)
    return m


def generate_oof(train_raw, lgbm_params, cat_params):
    log.info("LOEO out-of-fold predictions")
    run_ids = sorted(train_raw["run_id"].unique())
    oof = pd.DataFrame(index=train_raw.index,
                       columns=["lgbm", "catboost", "interp"],
                       dtype=float)

    for fold_i, held_out in enumerate(run_ids):
        log.info("  fold %d/%d  hold out run %d", fold_i + 1, len(run_ids), held_out)
        fold_train = train_raw[train_raw["run_id"] != held_out].copy()
        fold_val = train_raw[train_raw["run_id"] == held_out].copy()

        scaler = pp.fit_scaler(fold_train)
        ft = pp.apply_scaler(fold_train, scaler)
        fv = pp.apply_scaler(fold_val, scaler)

        m_lgb = lgb.LGBMRegressor(**lgbm_params)
        m_lgb.fit(ft[cfg.FEATURE_COLS], ft["residual_target"],
                  eval_set=[(fv[cfg.FEATURE_COLS], fv["residual_target"])],
                  callbacks=[lgb.early_stopping(cfg.LGBM_EARLY_STOPPING, verbose=False),
                             lgb.log_evaluation(-1)])
        oof.loc[fold_val.index, "lgbm"] = _anchored_lgbm(
            m_lgb, fv[cfg.FEATURE_COLS], fold_val["log_newton_remaining"].values)

        m_cb = CatBoostRegressor(**cat_params)
        m_cb.fit(ft[cfg.FEATURE_COLS].values, ft["residual_target"].values,
                 eval_set=(fv[cfg.FEATURE_COLS].values, fv["residual_target"].values),
                 use_best_model=True, verbose=0)
        oof.loc[fold_val.index, "catboost"] = _anchored_cat(
            m_cb, fv[cfg.FEATURE_COLS].values, fold_val["log_newton_remaining"].values)

        interp = InterpolationBaseline().fit(fold_train)
        oof.loc[fold_val.index, "interp"] = interp.predict(fold_val)

    oof = oof.astype(float)
    log.info("  OOF done, NaN count: %d", oof.isna().sum().sum())
    return oof


def train_stacking(oof, y_true):
    log.info("Training Ridge meta-learner")
    # Exclude interpolation: it fails catastrophically on out-of-distribution test runs
    X_meta = oof[["lgbm", "catboost"]].values
    ridge = Ridge(alpha=cfg.RIDGE_ALPHA)
    ridge.fit(X_meta, y_true)
    log.info("  weights: %s", dict(zip(["lgbm", "catboost"],
                                       ridge.coef_.round(4))))
    return ridge


def train_scipy_ensemble(oof, y_true):
    # Exclude interpolation: use only lgbm + catboost with constrained weights
    X_meta = oof[["lgbm", "catboost"]].values

    def obj(w):
        return np.mean(np.abs(y_true - X_meta @ w))

    n = X_meta.shape[1]
    result = minimize(obj, x0=np.ones(n) / n, method="SLSQP",
                      bounds=[(0, 1)] * n,
                      constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
    log.info("  scipy weights: %s", dict(zip(["lgbm", "catboost"],
                                             result.x.round(4))))
    return result.x


def ensemble_predict(preds, meta_model, method="ridge"):
    X = np.column_stack([preds["lgbm"], preds["catboost"]])
    if method == "ridge":
        return meta_model.predict(X)
    return X @ meta_model


def evaluate_split(name, df, lgbm_model, cat_model,
                   interp_model, meta_ridge, scaler):
    df_s = pp.apply_scaler(df, scaler)
    y_real = df["elapsed_time"].values

    preds = {}
    preds["lgbm"] = _anchored_lgbm(lgbm_model, df_s[cfg.FEATURE_COLS], df["log_newton_remaining"].values)
    preds["catboost"] = _anchored_cat(cat_model, df_s[cfg.FEATURE_COLS].values, df["log_newton_remaining"].values)
    preds["interp"] = interp_model.predict(df)
    preds["ensemble"] = ensemble_predict(preds, meta_ridge, "ridge")

    results = {}
    for mname, p in preds.items():
        m = compute_metrics(y_real, p)
        results[mname] = m
        log.info("  %-15s %s MAE=%.2f  RMSE=%.2f  MAPE=%.1f%%  R2=%.4f",
                 mname, name, m["mae"], m["rmse"], m["mape"], m["r2"])
    return results


def _get_all_preds(df_raw, df_scaled, lgbm_model, cat_model,
                   interp_model, scaler):
    preds = {}
    preds["lgbm"] = _anchored_lgbm(lgbm_model, df_scaled[cfg.FEATURE_COLS], df_raw["log_newton_remaining"].values)
    preds["catboost"] = _anchored_cat(cat_model, df_scaled[cfg.FEATURE_COLS].values, df_raw["log_newton_remaining"].values)
    preds["interp"] = interp_model.predict(df_raw)
    return preds


def _plot_optuna(study, name):
    fig, ax = plt.subplots(figsize=(10, 4))
    vals = [t.value for t in study.trials if t.value is not None]
    ax.plot(vals, "o-", ms=3, alpha=0.7)
    best_so_far = pd.Series(vals).cummin()
    ax.plot(best_so_far, "r-", lw=2, label="best so far")
    ax.set(xlabel="Trial", ylabel="Val MAE (s)", title=f"Optuna - {name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg.PLOT_DIR / f"optuna_{name}.png", dpi=150)
    plt.close(fig)


def plot_shap(model, X, top_n=15):
    log.info("SHAP plots")
    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X.iloc[:2000])
        fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        plt.sca(axes[0])
        shap.summary_plot(sv, X.iloc[:2000], max_display=top_n, show=False)
        axes[0].set_title("Beeswarm")
        plt.sca(axes[1])
        shap.summary_plot(sv, X.iloc[:2000], plot_type="bar", max_display=top_n, show=False)
        axes[1].set_title("Feature Importance")
        fig.tight_layout()
        fig.savefig(cfg.PLOT_DIR / "shap_lgbm.png", dpi=150)
        plt.close(fig)
    except Exception as e:
        log.warning("SHAP failed: %s", e)


def _plot_cooling_profiles(train_raw, val_raw, test_raw):
    """Plot all cooling curves by split to spot distribution shift."""
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = {"train": "steelblue", "val": "orange", "test": "crimson"}
    for split_name, split_df, c in [
        ("train", train_raw, colors["train"]),
        ("val", val_raw, colors["val"]),
        ("test", test_raw, colors["test"]),
    ]:
        for rid, grp in split_df.groupby("run_id"):
            ax.plot(grp["elapsed_sec"].values, grp["temp"].values,
                    color=c, alpha=0.5, linewidth=1,
                    label=split_name if rid == split_df["run_id"].iloc[0] else "")
    ax.set(xlabel="Elapsed time (s)", ylabel="Temperature (°C)",
           title="Cooling Profiles by Split")
    handles = [plt.Line2D([0], [0], color=c, lw=2, label=n)
               for n, c in colors.items()]
    ax.legend(handles=handles)
    fig.tight_layout()
    fig.savefig(cfg.PLOT_DIR / "cooling_profiles.png", dpi=150)
    plt.close(fig)


def plot_pred_vs_actual(y_true, preds, split):
    n = len(preds)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]
    for ax, (mname, p) in zip(axes, preds.items()):
        ax.scatter(y_true, p, s=1, alpha=0.3)
        lim = max(y_true.max(), p.max()) * 1.05
        ax.plot([0, lim], [0, lim], "r--", lw=1)
        ax.set(xlabel="Actual (s)", ylabel="Predicted (s)", title=f"{mname} ({split})")
    fig.tight_layout()
    fig.savefig(cfg.PLOT_DIR / f"pred_vs_actual_{split}.png", dpi=150)
    plt.close(fig)


def plot_residuals(y_true, preds, split):
    n = len(preds)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, (mname, p) in zip(axes, preds.items()):
        res = p - y_true
        ax.hist(res, bins=60, alpha=0.7, edgecolor="k", linewidth=0.3)
        ax.axvline(0, color="r", ls="--")
        ax.set(xlabel="Residual (s)", title=f"{mname} ({split})")
    fig.tight_layout()
    fig.savefig(cfg.PLOT_DIR / f"residuals_{split}.png", dpi=150)
    plt.close(fig)


def compute_per_run_mae(split_df, lgbm_model, cat_model,
                        interp_model, meta_ridge, scaler):
    """Return a DataFrame of MAE per run_id for each model."""
    rows = []
    for rid, grp in split_df.groupby("run_id"):
        grp_s = pp.apply_scaler(grp, scaler)
        y = grp["elapsed_time"].values
        p_lgb = _anchored_lgbm(lgbm_model, grp_s[cfg.FEATURE_COLS], grp["log_newton_remaining"].values)
        p_cb = _anchored_cat(cat_model, grp_s[cfg.FEATURE_COLS].values, grp["log_newton_remaining"].values)
        p_int = interp_model.predict(grp)
        X_meta = np.column_stack([p_lgb, p_cb])
        p_ens = meta_ridge.predict(X_meta)
        rows.append({
            "run_id": rid,
            "lgbm": np.mean(np.abs(y - p_lgb)),
            "catboost": np.mean(np.abs(y - p_cb)),
            "interp": np.mean(np.abs(y - p_int)),
            "ensemble": np.mean(np.abs(y - p_ens)),
        })
    return pd.DataFrame(rows).set_index("run_id")


def plot_per_exp_mae(mae_df, split):
    fig, ax = plt.subplots(figsize=(10, 5))
    mae_df.plot.bar(ax=ax, alpha=0.8)
    ax.set(xlabel="run_id", ylabel="MAE (s)", title=f"Per-Experiment MAE ({split})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(cfg.PLOT_DIR / f"per_exp_mae_{split}.png", dpi=150)
    plt.close(fig)


def _print_table(results):
    header = f"{'Model':<15} {'Train MAE(s)':>12} {'Val MAE(s)':>11} {'Test MAE(s)':>12} {'R2':>8}"
    log.info("")
    log.info(header)
    log.info("-" * len(header))
    for m in ["interp", "lgbm", "catboost", "ensemble"]:
        tr = results.get("train", {}).get(m, {})
        va = results.get("val", {}).get(m, {})
        te = results.get("test", {}).get(m, {})
        log.info("%-15s %12.2f %11.2f %12.2f %8.4f",
                 m, tr.get("mae", 0), va.get("mae", 0), te.get("mae", 0), te.get("r2", 0))
    log.info("")


def main():
    set_seeds()
    log.info("=" * 60)
    log.info("Starting training pipeline")
    log.info("=" * 60)

    df = pp.load_and_engineer()
    train_raw, val_raw, test_raw = pp.split_data(df)
    scaler = pp.fit_scaler(train_raw)
    train = pp.apply_scaler(train_raw, scaler)
    val = pp.apply_scaler(val_raw, scaler)

    interp_model = InterpolationBaseline().fit(train_raw)

    lgbm_params = tune_lgbm(train, val, train_raw, val_raw)
    lgbm_model_init = train_lgbm_final(train, val, lgbm_params)
    best_lgbm_iters = lgbm_model_init.best_iteration_

    cat_params = tune_catboost(train, val, train_raw, val_raw)
    cat_model_init = train_catboost_final(train, val, cat_params)
    best_cat_iters = cat_model_init.best_iteration_

    # Retrain final models on extended set (all runs except holdout run 18)
    log.info("Retraining final models on EXTENDED_RUNS (%d runs)", len(cfg.EXTENDED_RUNS))
    combined_raw = df[df["run_id"].isin(cfg.EXTENDED_RUNS)].reset_index(drop=True)
    combined_scaler = pp.fit_scaler(combined_raw)
    combined = pp.apply_scaler(combined_raw, combined_scaler)
    lgbm_model = train_lgbm_retrain(combined, lgbm_params, best_lgbm_iters)
    cat_model = train_catboost_retrain(combined, cat_params, best_cat_iters)
    interp_model = InterpolationBaseline().fit(combined_raw)

    log.info("Building ensemble")
    # Generate OOF on all EXTENDED_RUNS (0-14, 15 folds) so the meta-learner
    # sees performance on val-like runs 12-14, giving fairer model weights
    oof = generate_oof(combined_raw, lgbm_params, cat_params)
    y_meta_real = combined_raw["elapsed_time"].values
    meta_ridge = train_stacking(oof, y_meta_real)
    scipy_weights = train_scipy_ensemble(oof, y_meta_real)

    val_preds_raw = _get_all_preds(val_raw, pp.apply_scaler(val_raw, combined_scaler),
                                   lgbm_model, cat_model, interp_model, combined_scaler)
    ens_ridge = ensemble_predict(val_preds_raw, meta_ridge, "ridge")
    ens_scipy = ensemble_predict(val_preds_raw, scipy_weights, "scipy")
    y_val_real = val_raw["elapsed_time"].values
    mae_ridge = np.mean(np.abs(y_val_real - ens_ridge))
    mae_scipy = np.mean(np.abs(y_val_real - ens_scipy))
    use_ridge = mae_ridge <= mae_scipy
    log.info("Ridge val MAE=%.2f  Scipy val MAE=%.2f  using %s",
             mae_ridge, mae_scipy, "Ridge" if use_ridge else "Scipy")

    log.info("Evaluating on all splits")
    results = {}
    for split_name, split_df in [("train", train_raw), ("val", val_raw), ("test", test_raw)]:
        log.info("[%s]", split_name)
        results[split_name] = evaluate_split(
            split_name, split_df, lgbm_model, cat_model,
            interp_model, meta_ridge, combined_scaler,
        )

    _print_table(results)

    log.info("Generating plots")
    _plot_cooling_profiles(train_raw, val_raw, test_raw)
    plot_shap(lgbm_model, combined[cfg.FEATURE_COLS])
    for split_name, split_df in [("val", val_raw), ("test", test_raw)]:
        all_p = _get_all_preds(split_df, pp.apply_scaler(split_df, combined_scaler),
                               lgbm_model, cat_model,
                               interp_model, combined_scaler)
        all_p["ensemble"] = ensemble_predict(all_p, meta_ridge, "ridge")
        y_real = split_df["elapsed_time"].values
        plot_pred_vs_actual(y_real, all_p, split_name)
        plot_residuals(y_real, all_p, split_name)

    log.info("Per-experiment MAE")
    for split_name, split_df in [("val", val_raw), ("test", test_raw)]:
        mae_df = compute_per_run_mae(
            split_df, lgbm_model, cat_model,
            interp_model, meta_ridge, combined_scaler,
        )
        log.info("  [%s]\n%s", split_name, mae_df.round(2).to_string())
        plot_per_exp_mae(mae_df, split_name)

    log.info("Saving artifacts")
    joblib.dump(lgbm_model, cfg.SAVE_DIR / "lgbm_model.pkl")
    cat_model.save_model(str(cfg.SAVE_DIR / "catboost_model.cbm"))
    joblib.dump(interp_model, cfg.SAVE_DIR / "interp_model.pkl")
    joblib.dump(meta_ridge, cfg.SAVE_DIR / "meta_ridge.pkl")
    joblib.dump(combined_scaler, cfg.SAVE_DIR / "scaler.pkl")
    joblib.dump(scipy_weights, cfg.SAVE_DIR / "scipy_weights.pkl")
    np.save(cfg.SAVE_DIR / "lgbm_params.npy", lgbm_params, allow_pickle=True)
    np.save(cfg.SAVE_DIR / "cat_params.npy", cat_params, allow_pickle=True)
    combined_raw.to_pickle(cfg.SAVE_DIR / "train_preprocessed.pkl")

    serializable = {}
    for split, models in results.items():
        serializable[split] = {m: {k: round(v, 4) for k, v in metrics.items()}
                               for m, metrics in models.items()}
    serializable["lgbm_params"] = {k: (int(v) if isinstance(v, (np.integer,)) else
                                       float(v) if isinstance(v, (np.floating,)) else v)
                                   for k, v in lgbm_params.items()}
    serializable["cat_params"] = {k: (int(v) if isinstance(v, (np.integer,)) else
                                      float(v) if isinstance(v, (np.floating,)) else v)
                                  for k, v in cat_params.items()}
    with open(cfg.RESULTS_PATH, "w") as f:
        json.dump(serializable, f, indent=2)

    log.info("=" * 60)
    log.info("Done. Artifacts saved to %s", cfg.SAVE_DIR)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
