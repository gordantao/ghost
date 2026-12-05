import numpy as np, pandas as pd
z = np.load("data/processed/bdb2023_2025.npz")
season = z["season"]
a = pd.read_csv("runs/heldout_eval_season/heldout_ade_plays.csv")
a["season"] = season[a.play]
print(a.groupby("season")[["ade_mean_k16", "ade_min_k16", "ade_min_k6", "static", "const_vel"]].mean().round(3))
c = pd.read_csv("runs/heldout_eval_season/heldout_calls.csv")
print("call accuracy", round((c.true == c.pred).mean(), 3), "always Cover-3", round((c.true == "Cover-3").mean(), 3))
f1 = []
for k in sorted(set(c.true)):
    tp = ((c.pred == k) & (c.true == k)).sum(); p = tp / max((c.pred == k).sum(), 1); r = tp / max((c.true == k).sum(), 1)
    f1.append(0 if p + r == 0 else 2 * p * r / (p + r))
print("macro-F1", round(np.mean(f1), 3))
