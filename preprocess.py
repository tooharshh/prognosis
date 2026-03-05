from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler

import config as cfg

log = logging.getLogger("cooling")


def _make_elapsed_unique(elapsed):
    out = elapsed.copy().astype(float)
    for i in range(1, len(out)):
        if out[i] <= out[i - 1]:
            out[i] = out[i - 1] + 0.01
    return out


def compute_features_for_run(group):
    g = group.copy()
    g = g.sort_values("elapsed_sec").reset_index(drop=True)
    n = len(g)

    elapsed = _make_elapsed_unique(g["elapsed_sec"].values)
    g["elapsed_sec"] = elapsed
    temp = g["temp"].values
    T_start = temp[0]

    g["starting_temp"] = T_start
    theta = (temp - cfg.AMBIENT_TEMP) / max(T_start - cfg.AMBIENT_TEMP, 1e-6)
    theta = np.clip(theta, 1e-10, None)
    g["theta"] = theta
    ln_theta = np.log(theta)
    g["ln_theta"] = ln_theta

    cum_n = np.arange(1, n + 1, dtype=float)
    cum_x = np.cumsum(elapsed)
    cum_y = np.cumsum(ln_theta)
    cum_xy = np.cumsum(elapsed * ln_theta)
    cum_x2 = np.cumsum(elapsed ** 2)
    denom = cum_n * cum_x2 - cum_x ** 2
    denom = np.where(np.abs(denom) < 1e-10, 1e-10, denom)
    slope = (cum_n * cum_xy - cum_x * cum_y) / denom
    k = -slope
    # Improved k calibration: use nonlinear OLS over early run to get faster, better estimate
    MIN_PTS = min(20, n)
    if n >= MIN_PTS:
        # Fit k on first 20% of run using direct linear reg on ln_theta vs elapsed
        early_n = max(MIN_PTS, n // 5)
        ex = elapsed[:early_n]
        ey = ln_theta[:early_n]
        ex_mean = ex.mean()
        ey_mean = ey.mean()
        denom_early = np.sum((ex - ex_mean) ** 2)
        k_early = -(np.sum((ex - ex_mean) * (ey - ey_mean)) / denom_early
                    if denom_early > 1e-10 else 1e-4)
        k_early = np.clip(k_early, 1e-5, 0.01)
        k[:MIN_PTS] = k_early
    else:
        k[:MIN_PTS] = np.abs(k).max() if n >= 2 else 1e-4
    k = np.clip(k, 1e-5, 0.01)
    g["k_estimate"] = k

    npe = np.clip(-(1.0 / k) * ln_theta, 0, 20000)
    g["newton_predicted_elapsed"] = npe
    ref_ratio = np.log(1.0 / max(T_start - cfg.AMBIENT_TEMP, 1e-6))
    newton_total = np.clip(-(1.0 / k) * ref_ratio, 100, 20000)
    g["newton_predicted_total"] = newton_total
    g["newton_progress_ratio"] = np.clip(npe / newton_total, 0, 2)
    g["newton_residual"] = np.clip(elapsed - npe, -15000, 15000)

    if n >= cfg.SAVGOL_WINDOW:
        smoothed = savgol_filter(temp, cfg.SAVGOL_WINDOW, cfg.SAVGOL_POLYORDER)
    else:
        smoothed = temp
    cooling_rate = np.gradient(smoothed, elapsed)
    g["cooling_rate"] = cooling_rate
    g["cooling_acceleration"] = np.gradient(cooling_rate, elapsed)
    g["biot_number"] = k * max(T_start - cfg.AMBIENT_TEMP, 1e-6)

    nr = (1.0 / k) * np.log(np.clip(temp - cfg.AMBIENT_TEMP, 0.1, None))
    nr = np.clip(nr, 0, None)
    g["newton_remaining_log"] = np.log1p(nr)

    # Physics-remaining: how many seconds Newton predicts remain until threshold
    # This is the single most powerful anchor feature — target ≈ log1p(newton_remaining)
    newton_rem = np.clip(newton_total - elapsed, 1.0, 20000.0)
    g["newton_remaining"] = newton_rem
    g["log_newton_remaining"] = np.log1p(newton_rem)
    # Normalised progress: 0 = just started, 1 = at Newton-predicted end
    g["elapsed_frac"] = np.clip(
        elapsed / np.where(newton_total > 0.1, newton_total, 0.1), 0.0, 2.0
    )
    # Recent k trend: slope of k_estimate over last 15 points (captures drift)
    k_series = pd.Series(k, index=g.index)
    g["k_trend"] = k_series.diff(15).fillna(0)

    ts = pd.Series(temp, index=g.index)
    g["rolling_mean_temp"] = ts.rolling(cfg.ROLLING_WINDOW, min_periods=1).mean()
    g["rolling_std_temp"] = ts.rolling(cfg.ROLLING_WINDOW, min_periods=1).std().fillna(0)
    g["ewm_mean_temp"] = ts.ewm(span=cfg.EWM_SPAN, min_periods=1).mean()
    cr_s = pd.Series(cooling_rate, index=g.index)
    g["ewm_slope"] = cr_s.ewm(span=cfg.EWM_SPAN, min_periods=1).mean()
    g["temp_drop_so_far"] = T_start - temp
    g["pct_cooled"] = g["temp_drop_so_far"] / max(T_start - cfg.AMBIENT_TEMP, 1e-6)

    g["temp_lag_5"] = ts.shift(5)
    g["temp_lag_10"] = ts.shift(10)
    g["delta_temp_5"] = temp - g["temp_lag_5"].values

    return g


def load_and_engineer(path=None):
    path = path or str(cfg.DATA_PATH)
    df = pd.read_csv(path)
    log.info("Loaded %d rows, %d runs", len(df), df["run_id"].nunique())

    parts = []
    for rid, grp in df.groupby("run_id"):
        parts.append(compute_features_for_run(grp))
    df = pd.concat(parts, ignore_index=True)

    for c in cfg.FEATURE_COLS:
        df[c] = df[c].ffill().fillna(0)

    df["log_target"] = np.log1p(df["elapsed_time"].clip(lower=0))
    # Residual target: what the model actually predicts is the correction over Newton's estimate.
    # Dramatically reduces prediction variance since log_newton_remaining ~corr 0.91 with log_target.
    df["residual_target"] = df["log_target"] - df["log_newton_remaining"]
    return df


def split_data(df):
    train = df[df["run_id"].isin(cfg.TRAIN_RUNS)].copy()
    val = df[df["run_id"].isin(cfg.VAL_RUNS)].copy()
    test = df[df["run_id"].isin(cfg.TEST_RUNS)].copy()
    log.info("Split sizes  train=%d  val=%d  test=%d", len(train), len(val), len(test))
    return train, val, test


def fit_scaler(train):
    scaler = StandardScaler()
    scaler.fit(train[cfg.FEATURE_COLS])
    return scaler


def apply_scaler(df, scaler):
    out = df.copy()
    out[cfg.FEATURE_COLS] = scaler.transform(df[cfg.FEATURE_COLS])
    return out


def create_sequences(df, seq_len=cfg.SEQ_LEN, step=cfg.SEQ_STEP):
    seqs, tgts, rids, phys = [], [], [], []
    for rid, grp in df.groupby("run_id"):
        X = grp[cfg.FEATURE_COLS].values.astype(np.float32)
        y = grp["log_target"].values.astype(np.float32)
        nr = grp["newton_remaining_log"].values.astype(np.float32)
        for i in range(0, len(grp) - seq_len + 1, step):
            seqs.append(X[i : i + seq_len])
            tgts.append(y[i + seq_len - 1])
            rids.append(rid)
            phys.append(nr[i + seq_len - 1])
    return np.array(seqs), np.array(tgts), np.array(rids), np.array(phys)


def create_sequences_full(df, seq_len=cfg.SEQ_LEN):
    seqs, tgts = [], []
    for _, grp in df.groupby("run_id"):
        X = grp[cfg.FEATURE_COLS].values.astype(np.float32)
        y = grp["log_target"].values.astype(np.float32)
        n_feat = X.shape[1]
        padded = np.zeros((seq_len - 1 + len(X), n_feat), dtype=np.float32)
        padded[seq_len - 1 :] = X
        for i in range(len(X)):
            seqs.append(padded[i : i + seq_len])
            tgts.append(y[i])
    return np.array(seqs), np.array(tgts)


def augment_sequences(seqs, targets, phys, copies=cfg.AUGMENT_COPIES):
    rng = np.random.RandomState(cfg.SEED)
    aug_seqs, aug_tgts, aug_phys = [seqs], [targets], [phys]
    for _ in range(copies):
        s = seqs.copy()
        s[:, :, 0] += rng.normal(0, cfg.JITTER_STD, size=s[:, :, 0].shape).astype(np.float32)
        warp = rng.uniform(*cfg.TIME_WARP_RANGE, size=(s.shape[0], 1, 1)).astype(np.float32)
        s[:, :, 1:2] *= warp
        crop_len = rng.randint(cfg.CROP_MIN_LEN, cfg.SEQ_LEN + 1, size=s.shape[0])
        for j in range(s.shape[0]):
            cl = crop_len[j]
            if cl < cfg.SEQ_LEN:
                start = rng.randint(0, cfg.SEQ_LEN - cl + 1)
                cropped = s[j, start : start + cl].copy()
                s[j] = 0
                s[j, cfg.SEQ_LEN - cl :] = cropped
        aug_seqs.append(s)
        aug_tgts.append(targets.copy())
        aug_phys.append(phys.copy())
    return np.concatenate(aug_seqs), np.concatenate(aug_tgts), np.concatenate(aug_phys)
