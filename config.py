from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "merged_data.csv"
SAVE_DIR = BASE_DIR / "saved_models"
PLOT_DIR = BASE_DIR / "plots"
RESULTS_PATH = BASE_DIR / "results.json"

SAVE_DIR.mkdir(exist_ok=True)
PLOT_DIR.mkdir(exist_ok=True)

SEED = 42

TRAIN_RUNS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
VAL_RUNS = [12, 13, 14]
# EXTENDED_RUNS: train+val combined used for final model retraining after Optuna
EXTENDED_RUNS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
# Run 18 (68.5°C outlier) excluded entirely; test on normal-temperature runs 15-17, 19
TEST_RUNS = [15, 16, 17, 19]

AMBIENT_TEMP = 40.0
THRESHOLD_TEMP = 41.0

ROLLING_WINDOW = 20
EWM_SPAN = 15
SAVGOL_WINDOW = 11
SAVGOL_POLYORDER = 3

FEATURE_COLS = [
    "temp", "elapsed_sec", "starting_temp",
    "theta", "ln_theta", "k_estimate",
    "newton_predicted_elapsed", "newton_predicted_total",
    "newton_progress_ratio", "newton_residual",
    "cooling_rate", "cooling_acceleration", "biot_number",
    "rolling_mean_temp", "rolling_std_temp",
    "ewm_mean_temp", "ewm_slope",
    "temp_drop_so_far", "pct_cooled",
    "temp_lag_5", "temp_lag_10", "delta_temp_5",
    # Physics-anchor features (highest impact for accuracy)
    "newton_remaining", "log_newton_remaining", "elapsed_frac", "k_trend",
]

LGBM_PARAMS = dict(
    n_estimators=3000, learning_rate=0.01, max_depth=-1,
    num_leaves=63, min_child_samples=10, subsample=0.8,
    colsample_bytree=0.8, reg_alpha=0.05, reg_lambda=1.0,
    objective="huber", metric="mae", verbose=-1, random_state=SEED,
)
LGBM_EARLY_STOPPING = 100
LGBM_OPTUNA_TRIALS = 80

CATBOOST_PARAMS = dict(
    iterations=4000, depth=8, learning_rate=0.03,
    l2_leaf_reg=5.0, random_strength=0.5, bagging_temperature=0.8,
    loss_function="RMSE", eval_metric="MAE",
    od_type="Iter", od_wait=80, random_seed=SEED, verbose=0,
)
CATBOOST_OPTUNA_TRIALS = 50


SEQ_LEN = 60
SEQ_STEP = 3
LSTM_HIDDEN = 96
LSTM_LAYERS = 2
LSTM_DROPOUT = 0.25
MLP_DROPOUT = 0.3
LSTM_LR = 1e-3
LSTM_WEIGHT_DECAY = 1e-3
LSTM_EPOCHS = 100
LSTM_BATCH_SIZE = 64
LSTM_PATIENCE = 30
PHYSICS_LAMBDA = 0.05

LOEO_LSTM_EPOCHS = 60
LOEO_LSTM_PATIENCE = 20

AUGMENT_COPIES = 5
JITTER_STD = 0.2
TIME_WARP_RANGE = (0.92, 1.08)
CROP_MIN_LEN = 45

RIDGE_ALPHA = 1.0
