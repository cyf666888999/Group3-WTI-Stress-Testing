"""Figures for the HS baseline (Stage 3 appendix). Run after run_hs.py:
    python make_hs_figures.py --data data_out --out figs_hs
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import wti_eval as ev
from run_hs import simulate_hs, SEED

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data_out"); ap.add_argument("--out", default="figs_hs")
a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
df = ev.load_flagged(Path(a.data) / "wti_returns_flagged.csv")
tr = ev.train_returns(df)
rng = np.random.default_rng(SEED)
sim = {H: simulate_hs(tr, 10_000, H, rng) for H in (20, 10, 5)}
R = sim[20].sum(1)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# Figure 1: simulated 20-day return vs realised extremes
fig, ax = plt.subplots(1, 2, figsize=(9, 3.9))
for k, (name, rngp) in enumerate((("Crisis window (Mar-Jun 2020)", ev.CRISIS), ("2021-2025", ev.ROBUST))):
    w = ev.valid_windows(df, 20, rngp).sum(1)
    ax[k].hist(R, bins=80, color="#9aa7b4", density=True, label="HS simulated (10,000 paths)")
    ax[k].axvline(w.min(), color="#c0392b", lw=1.6, label=f"realised min {w.min():.2f}")
    ax[k].axvline(w.max(), color="#1f6f8b", lw=1.6, label=f"realised max {w.max():.2f}")
    ax[k].set_title(name); ax[k].set_xlabel("20-day log return R_20"); ax[k].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
ax[0].set_ylabel("density")
fig.tight_layout(); fig.savefig(out / "fig_B1_HS_R20.png", dpi=200); plt.close(fig)

# Figure 2: crisis daily returns vs training range
c = df.loc[ev.CRISIS[0]:ev.CRISIS[1]]; c = c[c["use"]]
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.axhspan(tr.min(), tr.max(), color="#dfe5ea", label=f"HS can only draw returns in [{tr.min():.3f}, {tr.max():.3f}]")
ax.plot(c.index, c["log_return"], color="#34495e", lw=0.9, marker="o", ms=2.5, label="realised daily log return")
out_r = c[(c["log_return"] < tr.min()) | (c["log_return"] > tr.max())]
ax.scatter(out_r.index, out_r["log_return"], color="#c0392b", s=14, zorder=3, label=f"outside training range ({len(out_r)} of {len(c)})")
ax.set_ylabel("daily log return"); ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
fig.tight_layout(); fig.savefig(out / "fig_B2_crisis_vs_range.png", dpi=200); plt.close(fig)

# Table: u_k and pass/fail (H = 20, p = 0.01), for the report appendix
res = ev.evaluate_model(sim, df)
rows = []
for per in ("crisis", "robust"):
    t = res["compare"][(per, 20, 0.01)]; t = t[t["criterion"]]
    for _, r in t.iterrows():
        rows.append({"period": per, "statistic": r["statistic"], "tail": r["tail"],
                     "realised extreme s_k": round(r["realised_extreme"], 4), "u_k": round(r["u_k"], 4),
                     "within [0.01, 0.99]": "yes" if r["in_band"] else "no"})
pd.DataFrame(rows).to_csv(out / "table_B2_HS_H20_p001.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
