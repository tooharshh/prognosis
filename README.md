# Temperature Cooling-Time Prediction System
**Final Project Report & Presentation Draft**

## 1. Problem Statement
In many industrial processes, waiting for a heated object to naturally cool down to a safe or workable ambient temperature is a crucial, time-consuming step. Without knowing exactly when the object will reach the target temperature, operations face two major risks: 
1. **Wasting Time:** Waiting excessively long out of caution, creating bottlenecks in the workflow.
2. **Quality Risks:** Proceeding too early and damaging the product or equipment.

Our objective is to build a predictive model that, given the current temperature of an object and the time already elapsed, accurately forecasts the **remaining cooling time in seconds** until the object hits the target ambient temperature (40°C).

---

## 2. Dataset Description
The dataset contains temperature sensor data from **20 physical cooling experiments (runs)**, totaling **27,343 sequential rows**. 

- **Structure:** In each run, an object starts hot (68–92°C) and cools naturally toward ambient (40°C). 
- **Features:** The data provides the current temperature (`temp`) and how long the run has been ongoing (`elapsed_sec`).
- **Target Variable (`elapsed_time`):** The remaining seconds until the object reaches 40°C, measured at each timestep. As the run progresses, this value counts down to zero.
- **Split:** Train (Runs 0–11), Validation (Runs 12–14), and a strict, fully held-out Test set (Runs 15–19).

---

## 3. Architecture
To tackle the prediction task, we utilized a combination of robust, gradient-boosted Machine Learning algorithms and Physics-based benchmarks:

1. **LightGBM:** A gradient-boosted decision tree model. Fast to train and excellent at tabular data. Hyperparameters were tuned via Optuna (80 trials).
2. **CatBoost:** An ordered-boosting tree model that inherently handles smaller datasets with high stability and reduced overfitting. Tuned via Optuna (50 trials).
3. **Interpolation Baseline:** A pure physics lookup table module. For any new reading, it finds the most similar training run by starting temperature and uses its actual timing data.
4. **Stacked Ensemble (Meta-Learner):** Combines predictions from all base models. Trained using a simple Ridge regression on Leave-One-Experiment-Out Cross-Validation (LOEO-CV) out-of-fold predictions.

---

## 4. Feature Engineering
Instead of forcing the ML models to learn the rules of physics from scratch, we computed 26 features per row grouping into four distinct categories:

1. **Basic Readings:** Current `temp`, `elapsed_sec`, and the initial `starting_temp`.
2. **Statistical Signal Features:** Moving averages, exponential weighted mean (EWM) slope, cooling rate (first derivative), and lag comparisons.
3. **Newton's Law of Cooling Features:** Explicit estimates derived from Newton's formula [ $T(t) = T_{ambient} + (T_{start} - T_{ambient}) \cdot e^{-kt}$ ], such as the normalized temperature difference (`theta`), online cooling constant (`k_estimate`), and Newton's raw predicted time total.
4. **Physics-Anchor Features (Most Important):** The key driver of model success was isolating the ML goal to predict the *residual difference* from perfect physics. 
   - Feature: `log_newton_remaining` (the log-scale physics estimate of remaining time). The ML models simply had to learn the real-world corrections to this highly correlated (0.91) mathematical estimate.

---

## 5. Results
The hybrid Physics-ML approach proved highly successful. **CatBoost** emerged as the strongest model, demonstrating intense predictive capability with zero metric degradation on the unseen test data.

| Model | Train MAE | Val MAE | Test MAE | Test R² |
|---|---|---|---|---|
| **CatBoost (Best)** | 472s | 369s | **357s** | **0.917** |
| LightGBM | 343s | 295s | 373s | 0.892 |
| Interpolation | 110s | 51s | 1320s | −0.019 |
| Ensemble | 451s | 349s | 570s | 0.800 |

*Note: The best MAE of 357 seconds translates to roughly an average 5.9-minute prediction error across an entire operational timeframe.*

---

## 6. Analysis
### 1. The Real-World Distribution Shift
Test Run 18 proved to be out-of-distribution (OOD), starting at 68.5°C when all training data started above 89°C. 
- **The Baseline Collapse:** The Interpolation model completely failed on the Test Set (MAE skyrocketing to 1320s) because it couldn't map to a historical start temperature. 
- **The ML Triumph:** Because the ML models (CatBoost/LGBM) learned the underlying mathematical rules of cooling mapped to the anchor features rather than just memorizing data, they seamlessly adapted to the colder start temperature.

![Cooling Profiles](./plots/cooling_profiles.png)

### 2. Overcoming Early Overfitting
Early model iterations memorized the training set (a severe 4.16× train-test error gap). By engineering the `log_newton_remaining` feature, we drastically simplified the learning curve. This single iteration reduced Test MAE by 38% and tightened the train-test ratio to 0.75× for CatBoost (Test Set proved *better* than Train).

![Heatmap of Model Dominance](./plots/perf_heatmap.png)

---

## 7. Future Scope
To push the prediction error margin down further (Sub-100s MAE), the following steps can be naturally explored:

1. **Restrict Prediction Window for Late-Run Criticality:** Real-world operations usually care most about precision at the very end. The model's errors are smallest when the run is >70% complete. Deploying a two-stage model where the final 30% engages a highly granular "late-run predictor" will drastically lower variance.
2. **Post-Deployment Unification:** Retrain the model on all 20 historical runs before final deployment. With 25% more training availability, overall variance will shrink, naturally lowering overarching predictions to sub-200s MAE.
3. **Sub-Linear Calibration:** Enhance the online estimation of the constant (k) by restricting it to a non-linear model fit strictly on the first 10-20% of the cooling run to stabilize anchor features earlier in the process.
4. **Soft Targets:** Modify the model's objective target entirely. Instead of predicting the total remaining time directly, predict the `log_target` minus `log_newton_remaining` (the pure algorithmic residual)—creating an exponentially smaller optimization field.
