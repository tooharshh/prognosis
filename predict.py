from __future__ import annotations

import argparse
import logging
from datetime import datetime, timedelta

import joblib
import numpy as np
from catboost import CatBoostRegressor

import config as cfg
import preprocess as pp
from models import InterpolationBaseline
from utils import inverse_log, set_seeds, setup_logging

log = setup_logging()


def load_artifacts():
    lgbm_model = joblib.load(cfg.SAVE_DIR / "lgbm_model.pkl")

    cat_model = CatBoostRegressor()
    cat_model.load_model(str(cfg.SAVE_DIR / "catboost_model.cbm"))

    interp_model = joblib.load(cfg.SAVE_DIR / "interp_model.pkl")
    meta_ridge = joblib.load(cfg.SAVE_DIR / "meta_ridge.pkl")
    scaler = joblib.load(cfg.SAVE_DIR / "scaler.pkl")
    train_data = joblib.load(cfg.SAVE_DIR / "train_preprocessed.pkl")

    return lgbm_model, cat_model, interp_model, meta_ridge, scaler, train_data


def predict(start_temp, threshold_temp, lgbm_model, cat_model,
            interp_model, meta_ridge, scaler, train_data):
    set_seeds()

    run_starts = train_data.groupby("run_id")["starting_temp"].first()
    best_run = int(run_starts.sub(start_temp).abs().idxmin())
    ref = train_data[train_data["run_id"] == best_run].copy()
    log.info("Matched to run %d (T_start=%.1f C)", best_run, run_starts[best_run])

    idx = (ref["temp"] - start_temp).abs().idxmin()
    row_idx = ref.index.get_loc(idx)

    row_raw = ref.iloc[[row_idx]]
    row_scaled = pp.apply_scaler(row_raw, scaler)
    anchor = float(row_raw["log_newton_remaining"].iloc[0])
    lgbm_pred = float(np.expm1(max(0.0, anchor + lgbm_model.predict(row_scaled[cfg.FEATURE_COLS])[0])))
    cat_pred = float(np.expm1(max(0.0, anchor + cat_model.predict(row_scaled[cfg.FEATURE_COLS].values)[0])))

    interp_pred = float(interp_model.predict_single(start_temp, start_temp))

    X_meta = np.array([[lgbm_pred, cat_pred, interp_pred]])
    ensemble_pred = float(meta_ridge.predict(X_meta)[0])

    preds_40 = {
        "LightGBM": lgbm_pred,
        "CatBoost": cat_pred,
        "Interpolation": interp_pred,
        "Ensemble": ensemble_pred,
    }

    if threshold_temp > cfg.AMBIENT_TEMP:
        ref_lookup = interp_model._match_run(start_temp)
        t_at_thresh = float(np.interp(threshold_temp, ref_lookup["temps"],
                                      ref_lookup["elapsed_times"]))
        preds_threshold = {k: max(v - t_at_thresh, 0) for k, v in preds_40.items()}
    else:
        t_at_thresh = 0.0
        preds_threshold = preds_40.copy()

    return {
        "preds_to_40": preds_40,
        "preds_to_threshold": preds_threshold,
        "matched_run": best_run,
        "threshold_offset": t_at_thresh,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start_time", type=str, required=True)
    parser.add_argument("--start_temp", type=float, required=True)
    parser.add_argument("--threshold", type=float, default=40.0)
    args = parser.parse_args()

    arts = load_artifacts()
    result = predict(args.start_temp, args.threshold, *arts)

    now = datetime.strptime(args.start_time, "%H:%M")
    ens_secs = result["preds_to_threshold"]["Ensemble"]
    finish = now + timedelta(seconds=ens_secs)

    print("\n" + "=" * 55)
    print(f"  Current temp:      {args.start_temp:.1f} C")
    print(f"  Threshold temp:    {args.threshold:.1f} C")
    print(f"  Start time:        {args.start_time}")
    print(f"  Matched train run: {result['matched_run']}")
    print("=" * 55)
    print(f"\n  Predicted time to reach {args.threshold:.0f} C:")
    for name, secs in result["preds_to_threshold"].items():
        t = now + timedelta(seconds=secs)
        print(f"    {name:<15s}  {secs:>7.0f}s  ({t.strftime('%H:%M')})")
    print(f"\n  Ensemble: {ens_secs:.0f}s -> finish at {finish.strftime('%H:%M')}")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
