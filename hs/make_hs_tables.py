"""Tables B1-B4 for the HS Stage 3 write-up -> figs_hs/hs_tables.json
    python make_hs_tables.py --data data_out --results results_hs --out figs_hs   (run run_hs.py first)"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import kurtosis
import wti_eval as ev
from run_hs import simulate_hs, SEED

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data_out"); ap.add_argument("--out", default="figs_hs"); ap.add_argument("--results", default="results_hs")
a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
df = ev.load_flagged(Path(a.data) / "wti_returns_flagged.csv")
tr = ev.train_returns(df)
sims_rng = np.random.default_rng(SEED)
sims = {H: simulate_hs(tr, 10_000, H, sims_rng) for H in (20, 10, 5)}   # same draw order as run_hs.py
res = ev.evaluate_model(sims, df)
f = lambda x, d=4: f"{x:.{d}f}"
T = {}
# B1 data splits (sample std with ddof = 1; bias-corrected sample excess kurtosis, same as pandas .kurt())
def _split(a, b):
    d = df.loc[a:b]; r = d.loc[d["use"], "log_return"].to_numpy()
    return [f"{len(r):,}", f"{r.std(ddof=1):.4f}", f"{kurtosis(r, bias=False):.2f}", f"{r.min():.3f}", f"{r.max():.3f}"]
T["B1_data"] = [["Training", "2000–2016"] + _split("2000-01-01", "2016-12-31"),
                ["Validation", "2017–2019"] + _split("2017-01-01", "2019-12-31"),
                ["Final fit", "2000–2019"] + _split("2000-01-01", "2019-12-31"),
                ["Crisis window", "2 Mar–30 Jun 2020"] + _split(*ev.CRISIS),
                ["Robustness", "2021–2025"] + _split(*ev.ROBUST)]
# B1 (HS comparison, Table B2 in the report)
rows = []
lab = {("R_H", "lower"): "Minimum R_20", ("MDD", "lower"): "Maximum MDD", ("R_H", "upper"): "Maximum R_20", ("MRU", "upper"): "Maximum MRU"}
for per, nm in (("crisis", "Crisis window"), ("robust", "2021–2025")):
    t = res["compare"][(per, 20, 0.01)]; t = t[t["criterion"]]
    for _, r in t.iterrows():
        rows.append([nm, lab[(r["statistic"], r["tail"])], r["tail"].capitalize(), f(r["realised_extreme"]), f(r["u_k"]), "yes" if r["in_band"] else "no"])
T["B1"] = rows
# B2
tp = pd.read_csv(Path(a.results) / "hs_tail_pass.csv")
T["B2"] = [["Crisis window" if r.period == "crisis" else "2021–2025", int(r.H), r.p, int(r.n_windows),
            "pass" if r.lower_tail_pass else "fail", "pass" if r.upper_tail_pass else "fail",
            "pass" if r.both_tails_pass else "fail"] for r in tp.itertuples()]
# B3 sensitivity, H = 20, p = 0.01
def variant(label, d_, crisis, fit=ev.TRAIN_FULL, sim=sims[20]):
    trv = ev.train_returns(d_, fit)
    w = ev.valid_windows(d_, 20, crisis)
    c = ev.compare(sim, w, ev.thresholds(trv, 0.01), 0.01); c = c[c["criterion"]]
    stt = ev.path_stats(w, ev.thresholds(trv, 0.01))
    u = c["u_k"].tolist(); p = ev.tail_pass(c)
    return [label, len(w), f(stt["R_H"].min(), 3), f(stt["R_H"].max(), 3),
            " / ".join(f"{x:.2f}" for x in u), "pass" if p["both_tails_pass"] else "fail"]
d2 = df.copy(); d2.loc["2020-04-22", "use"] = False
tr16 = ev.train_returns(df, ("2000-01-01", "2016-12-31"))
sim16 = simulate_hs(tr16, 10_000, 20, np.random.default_rng(SEED))
T["B3"] = [variant("Baseline (2 Mar–30 Jun 2020)", df, ev.CRISIS),
           variant("Crisis window ends 29 May", df, ("2020-03-02", "2020-05-29")),
           variant("22 April 2020 return excluded", d2, ev.CRISIS),
           variant("HS fitted on 2000–2016 only", df, ev.CRISIS, ("2000-01-01", "2016-12-31"), sim16)]
# B4 VaR / ES
v = res["var_es"]
rows = []
for H in (20, 10, 5):
    for p in (0.01, 0.05):
        lo = v[(v.H == H) & (v.p == p) & (v["tail"] == "lower")].iloc[0]; up = v[(v.H == H) & (v.p == p) & (v["tail"] == "upper")].iloc[0]
        rows.append([H, p, f(lo.VaR), f(lo.ES), f(up.VaR), f(up.ES)])
T["B4"] = rows
# numbers quoted in the text
R = sims[20].sum(1)
c = df.loc[ev.CRISIS[0]:ev.CRISIS[1]]; c = c[c["use"]]["log_return"]
T["facts"] = {"sim_min_R20": float(R.min()), "sim_max_R20": float(R.max()), "train_sd": float(tr.std(ddof=1)),
              "crisis_sd": float(c.std(ddof=1)), "sim_sd_R20": float(R.std())}
json.dump(T, open(out / "hs_tables.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(T, ensure_ascii=False, indent=1)[:2500])
