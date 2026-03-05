# Temperature Cooling-Time Prediction System

Predicts **how many seconds remain** until a cooling object reaches a target threshold temperature, using an ensemble of physics-informed ML models trained on 19 cooling experiments.

---

## Project Structure

```
prognosis/
├── config.py           # Hyperparameters, paths, feature lists, seeds
├── preprocess.py       # Data loading, feature engineering, scaling, sequencing
├── models.py           # InterpolationBaseline, PhysicsInformedBiLSTM, BiLSTMTrainer
├── train.py            # Full training pipeline (Optuna tuning, LOEO CV, ensemble, plots)
├── predict.py          # CLI inference script
├── utils.py            # Logging, seeding, metrics, inverse-log helpers
├── requirements.txt    # Python dependencies
├── merged_data.csv     # Dataset (26,003 rows, 19 cooling runs)
├── saved_models/       # Trained model artifacts (created by train.py)
├── plots/              # Generated evaluation plots (created by train.py)
└── results.json        # Final metrics summary (created by train.py)
```

## Models

| Model              | Type                     | Role                              |
|--------------------|--------------------------|-----------------------------------|
| LightGBM           | Gradient boosting        | Strongest single model on tabular |
| CatBoost           | Ordered boosting         | Complementary to LightGBM        |
| BiLSTM             | Physics-informed RNN     | Captures sequential cooling trends|
| Interpolation      | Nearest-experiment lookup| Strong physics-based baseline     |
| **Stacked Ensemble** | Ridge meta-learner     | Combines all 4 for final output   |

---

## Setup

### 1. Create virtual environment (Python 3.11)

```powershell
python3.11 -m venv venv
```

### 2. Activate the environment

**Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
```

**Windows (cmd):**
```cmd
.\venv\Scripts\activate.bat
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

---

## Running

### Train all models

```powershell
python train.py
```

This runs the full pipeline:

1. Loads and engineers ~22 physics + statistical features from `merged_data.csv`
2. Splits by run_id — Train: 0–11, Validation: 12–14, Test: 15–18
3. Tunes LightGBM with Optuna (80 trials)
4. Tunes CatBoost with Optuna (50 trials)
5. Trains the Physics-Informed BiLSTM (up to 200 epochs, early stopping)
6. Builds interpolation baseline from training runs
7. Fits a stacked Ridge ensemble via Leave-One-Experiment-Out CV
8. Evaluates all models on train / validation / test splits
9. Generates SHAP plots, loss curves, scatter plots, residual histograms
10. Saves everything to `saved_models/`, `plots/`, and `results.json`

**Expected runtime:** 30–60 minutes depending on hardware (Optuna tuning is the bottleneck).

**Output artifacts:**

| Location | Contents |
|-----------|----------|
| `saved_models/lgbm_model.pkl` | Tuned LightGBM model |
| `saved_models/catboost_model.cbm` | Tuned CatBoost model |
| `saved_models/bilstm.pt` | BiLSTM weights |
| `saved_models/interp_model.pkl` | Interpolation baseline |
| `saved_models/meta_ridge.pkl` | Stacked ensemble meta-learner |
| `saved_models/scaler.pkl` | Feature scaler (fitted on train) |
| `saved_models/train_preprocessed.pkl` | Preprocessed training data |
| `plots/shap_beeswarm.png` | SHAP feature importance (beeswarm) |
| `plots/shap_bar.png` | SHAP feature importance (bar) |
| `plots/bilstm_loss.png` | BiLSTM training/validation loss curves |
| `plots/pred_vs_actual.png` | Predicted vs actual scatter (all models) |
| `plots/residual_hist.png` | Residual distribution histograms |
| `plots/per_experiment_mae.png` | MAE broken down by experiment |
| `plots/optuna_lgbm.png` | LightGBM Optuna optimization history |
| `plots/optuna_catboost.png` | CatBoost Optuna optimization history |
| `results.json` | All metrics in machine-readable format |

**Final console output** — a comparison table like:

```
| Model         | Train MAE(s) | Val MAE(s) | Test MAE(s) |  R²   |
|---------------|-------------|-----------|-------------|-------|
| Interpolation |   ...       |   ...     |   ...       | ...   |
| LightGBM      |   ...       |   ...     |   ...       | ...   |
| BiLSTM        |   ...       |   ...     |   ...       | ...   |
| CatBoost      |   ...       |   ...     |   ...       | ...   |
| Ensemble      |   ...       |   ...     |   ...       | ...   |
```

---

### Run inference (predict remaining cooling time)

```powershell
python predict.py --start_time 14:30 --start_temp 90.0 --threshold 60.0
```

**Arguments:**

| Argument | Description | Example |
|----------|-------------|---------|
| `--start_time` | Current clock time (H:MM or HH:MM) | `14:30` |
| `--start_temp` | Current temperature in °C | `90.0` |
| `--threshold` | Target temperature in °C to predict time-to-reach | `60.0` |

**Example output:**

```
Predicted remaining time : 2340 seconds (39.0 minutes)
Predicted finish time    : 15:09
Per-model breakdown:
  Interpolation : 2280s
  LightGBM      : 2355s
  CatBoost      : 2310s
  BiLSTM        : 2390s
  Ensemble      : 2340s
```

**Note:** You must run `train.py` first to generate the model artifacts in `saved_models/`.

---

## Data Format

The input CSV (`merged_data.csv`) must have these 4 columns:

| Column | Type | Description |
|--------|------|-------------|
| `run_id` | int | Experiment identifier |
| `temp` | float | Temperature reading (°C) |
| `elapsed_sec` | float | Seconds since experiment start |
| `elapsed_time` | float | Seconds remaining until ~40°C (target) |

Each `run_id` is an independent cooling experiment where an object starts at ~90°C and cools toward ambient (~40°C).

---

## Key Design Decisions

- **Log-transformed target**: `log(1 + elapsed_time)` compresses the 0–12,315s range, improves predictions at low remaining times
- **Physics-informed features**: Newton's Law of Cooling provides `theta`, `ln_theta`, per-run decay constant `k`, Newton residuals — these are the most important features
- **Physics anchor loss (BiLSTM)**: Regularizes the neural network by penalizing deviation from Newton's Law predictions, critical with only 19 experiments
- **Leave-One-Experiment-Out CV**: Each fold holds out one full experiment, ensuring the model is evaluated on truly unseen cooling curves
- **Stacked ensemble**: Ridge meta-learner combines all models via out-of-fold predictions, more robust than simple averaging
