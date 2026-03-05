import preprocess as pp, numpy as np, pandas as pd
df = pp.load_and_engineer()

print("=== Test runs physics accuracy ===")
for rid in [15,16,17,19]:
    r = df[df['run_id']==rid]
    newton_mae = np.mean(np.abs(r['elapsed_time'] - r['newton_remaining']))
    anchor_corr = np.corrcoef(r['log_newton_remaining'], r['log_target'])[0,1]
    residual_std = r['residual_target'].std()
    k = r['k_estimate'].mean()
    print(f"Run {rid}: newton_MAE={newton_mae:.0f}s  anchor_corr={anchor_corr:.4f}  residual_std={residual_std:.4f}  k={k:.5f}")

print()
print("=== All runs: Newton MAE + residual std ===")
for rid in range(20):
    if rid == 18:
        continue
    r = df[df['run_id']==rid]
    newton_mae = np.mean(np.abs(r['elapsed_time'] - r['newton_remaining']))
    residual_std = r['residual_target'].std()
    k = r['k_estimate'].mean()
    split = "TRAIN" if rid <= 11 else ("VAL" if rid <= 14 else "TEST")
    print(f"Run {rid:2d} [{split:5s}]: newton_MAE={newton_mae:.0f}s  residual_std={residual_std:.4f}  k={k:.5f}")

print()
print("=== Run 19 residual distribution ===")
r19 = df[df['run_id']==19]
print("residual_target describe:")
print(r19['residual_target'].describe())
print("elapsed_time describe:")
print(r19['elapsed_time'].describe())
