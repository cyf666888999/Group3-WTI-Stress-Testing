"""
run_hs.py  --  Group 3, IFTE0023   (Stage 2 Section 2.5 / Stage 3 experiments)
Standard Historical Simulation baseline:
    r~_h^(m) = r_{I_h^(m)},  I_h^(m) iid Uniform{1..N_train}
fitted on the eligible 2000-2019 returns; M = 10,000 paths for H = 20, 10, 5.

Run (after prepare_wti_data.py):
    python run_hs.py --data data_out --out results_hs
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import wti_eval as ev

M = 10_000
HORIZONS = (20, 10, 5)
SEED = 2026


def simulate_hs(train_r: np.ndarray, M: int, H: int, rng) -> np.ndarray:
    idx = rng.integers(0, len(train_r), size=(M, H))
    return train_r[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_out")
    ap.add_argument("--out", default="results_hs")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True, parents=True)

    df = ev.load_flagged(Path(a.data) / "wti_returns_flagged.csv")
    train_r = ev.train_returns(df)
    rng = np.random.default_rng(SEED)
    sims = {H: simulate_hs(train_r, M, H, rng) for H in HORIZONS}
    res = ev.evaluate_model(sims, df)

    rows = []
    for (period, H, p), c in res["compare"].items():
        c = c.copy(); c.insert(0, "p", p); c.insert(0, "H", H); c.insert(0, "period", period)
        rows.append(c)
    allc = pd.concat(rows)
    allc.to_csv(out / "hs_comparison_all.csv", index=False)
    res["var_es"].to_csv(out / "hs_var_es.csv", index=False)

    summ = [{"period": k[0], "H": k[1], "p": k[2], "n_windows": res["n_windows"][(k[0], k[1])], **v}
            for k, v in res["tail_pass"].items()]
    pd.DataFrame(summ).to_csv(out / "hs_tail_pass.csv", index=False)

    # realised crisis returns vs training range (Section 2.5 plan)
    crisis_r = df.loc[ev.CRISIS[0]:ev.CRISIS[1]]
    crisis_r = crisis_r.loc[crisis_r["use"], "log_return"]
    lo, hi = train_r.min(), train_r.max()
    extra = {
        "seed": SEED, "M": M, "N_train": int(len(train_r)),
        "train_min": float(lo), "train_max": float(hi),
        "crisis_n_returns": int(len(crisis_r)),
        "crisis_n_outside_train_range": int(((crisis_r < lo) | (crisis_r > hi)).sum()),
        "crisis_acf1_sq_realised": float(pd.Series(crisis_r.to_numpy() ** 2).autocorr(1)),
        "hs_sim_acf1_sq_mean_H20": float(np.mean(ev.path_stats(sims[20], ev.thresholds(train_r, .01))["acf1_sq"])),
        "crps_2021_2025_H20": res["crps"],
        "n_windows": {f"{k[0]}_H{k[1]}": v for k, v in res["n_windows"].items()},
        "hs_theory_var_R20": float(20 * train_r.var(ddof=1)),
        "hs_sim_var_R20": float(sims[20].sum(1).var(ddof=1)),
    }
    json.dump(extra, open(out / "hs_extra.json", "w"), indent=2)
    print(json.dumps(extra, indent=2))
    print(pd.DataFrame(summ).to_string(index=False))


if __name__ == "__main__":
    main()
