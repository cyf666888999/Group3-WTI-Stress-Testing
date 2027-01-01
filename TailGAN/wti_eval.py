"""
wti_eval.py  --  Group 3, IFTE0023
Shared evaluation code for Stage 2 Section 2.8 (use it for EVERY model:
HS, GARCH, Markov chain, Tail-GAN, so that all results are comparable).

Input convention
    sim_paths : np.ndarray (M, H)   simulated daily LOG returns (raw scale)
    The realised side is built from data_out/wti_returns_flagged.csv.

What it computes (Section 2.8)
  * per-path statistics: R_H, min / max daily return, MDD, MRU,
    lower/upper quantile-breach counts (thresholds from 2000-2019 returns),
    historical-bound breach counts, longest breach runs, ACF1 of squared returns
  * comparison rule: s_k = most extreme realised value over all valid windows
    (min for lower-tail return statistics, max for all other statistics);
    u_k = F_k(s_k) = share of simulated paths with statistic <= s_k
  * success at tail probability p:  p <= u_k <= 1-p  for
        lower tail: min R_H and max MDD      upper tail: max R_H and MRU
  * VaR_p / ES_p of R_H (supporting), both tails
  * mean daily CRPS of the model's pooled one-day marginal distribution
    against realised daily returns (e.g. 2021-2025)
"""
import numpy as np
import pandas as pd

TRAIN_FULL = ("2000-01-01", "2019-12-31")
CRISIS = ("2020-03-02", "2020-06-30")      # window C (Stage 2, Section 2.1)
ROBUST = ("2021-01-01", "2025-12-31")


# --------------------------------------------------------------------------
# realised data
# --------------------------------------------------------------------------
def load_flagged(path="data_out/wti_returns_flagged.csv") -> pd.DataFrame:
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def train_returns(df, rng=TRAIN_FULL) -> np.ndarray:
    d = df.loc[rng[0]:rng[1]]
    return d.loc[d["use"], "log_return"].to_numpy()


def valid_windows(df, H, rng) -> np.ndarray:
    """All windows of H CONSECUTIVE trading-day returns, every return usable
    (no excluded return / gap inside) and dated inside rng. Shape (n, H)."""
    d = df.loc[rng[0]:rng[1]]
    r = d["log_return"].to_numpy()
    ok = d["use"].to_numpy()
    out = [r[i:i + H] for i in range(len(d) - H + 1) if ok[i:i + H].all()]
    return np.asarray(out) if out else np.empty((0, H))


# --------------------------------------------------------------------------
# per-path statistics
# --------------------------------------------------------------------------
def _longest_run(b: np.ndarray) -> np.ndarray:
    """longest run of consecutive True along axis 1 for each row."""
    best = np.zeros(b.shape[0], dtype=int)
    cur = np.zeros(b.shape[0], dtype=int)
    for h in range(b.shape[1]):
        cur = np.where(b[:, h], cur + 1, 0)
        best = np.maximum(best, cur)
    return best


def path_stats(paths: np.ndarray, thr: dict) -> dict:
    """paths (n, H) -> dict of 1-D arrays (one value per path)."""
    n, H = paths.shape
    S = np.concatenate([np.zeros((n, 1)), np.cumsum(paths, axis=1)], axis=1)  # S_0..S_H
    run_max = np.maximum.accumulate(S, axis=1)
    run_min = np.minimum.accumulate(S, axis=1)
    mdd = (run_max - S).max(axis=1)           # max_{j<=h} (S_j - S_h)
    mru = (S - run_min).max(axis=1)           # max_{j<=h} (S_h - S_j)
    lo_q, hi_q = paths <= thr["q_lo"], paths >= thr["q_hi"]
    x, y = paths[:, :-1], paths[:, 1:]
    sq = paths ** 2
    a, b = sq[:, :-1], sq[:, 1:]
    am, bm = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    acf1 = (am * bm).sum(1) / np.sqrt((am ** 2).sum(1) * (bm ** 2).sum(1) + 1e-300)
    return {
        "R_H": S[:, -1],
        "min_daily": paths.min(1),
        "max_daily": paths.max(1),
        "MDD": mdd,
        "MRU": mru,
        "n_lower_q": lo_q.sum(1),
        "n_upper_q": hi_q.sum(1),
        "run_lower_q": _longest_run(lo_q),
        "run_upper_q": _longest_run(hi_q),
        "n_below_hist_min": (paths < thr["r_min"]).sum(1),
        "n_above_hist_max": (paths > thr["r_max"]).sum(1),
        "acf1_sq": acf1,
    }


def thresholds(train_r: np.ndarray, p: float) -> dict:
    return {"q_lo": float(np.quantile(train_r, p)), "q_hi": float(np.quantile(train_r, 1 - p)),
            "r_min": float(train_r.min()), "r_max": float(train_r.max())}


# (statistic, tail, extreme-of-realised: 'min' for lower-tail returns else 'max')
STAT_SPEC = [
    ("R_H", "lower", "min"), ("MDD", "lower", "max"),
    ("R_H", "upper", "max"), ("MRU", "upper", "max"),
    ("min_daily", "lower", "min"), ("max_daily", "upper", "max"),
    ("n_lower_q", "lower", "max"), ("run_lower_q", "lower", "max"),
    ("n_upper_q", "upper", "max"), ("run_upper_q", "upper", "max"),
    ("n_below_hist_min", "lower", "max"), ("n_above_hist_max", "upper", "max"),
    ("acf1_sq", "vol", "max"),
]
SUCCESS_STATS = {("R_H", "lower"), ("MDD", "lower"), ("R_H", "upper"), ("MRU", "upper")}


def compare(sim_paths, real_windows, thr, p) -> pd.DataFrame:
    """Comparison rule of Section 2.8. Returns one row per statistic."""
    sim = path_stats(sim_paths, thr)
    real = path_stats(real_windows, thr)
    rows = []
    for name, tail, ext in STAT_SPEC:
        rv = real[name]
        s = rv.min() if ext == "min" else rv.max()
        x = sim[name]
        u = float((x <= s).mean())            # descriptive percentile F_k(s_k)
        rows.append({"statistic": name, "tail": tail, "realised_extreme": float(s),
                     "extreme_type": ext, "u_k": u,
                     "share_equal": float((x == s).mean()),
                     "sim_median": float(np.median(x)),
                     "in_band": bool(p <= u <= 1 - p),
                     "criterion": (name, tail) in SUCCESS_STATS})
    return pd.DataFrame(rows)


def tail_pass(cmp_df) -> dict:
    c = cmp_df[cmp_df["criterion"]]
    lo = c[c["tail"] == "lower"]["in_band"].all()
    up = c[c["tail"] == "upper"]["in_band"].all()
    return {"lower_tail_pass": bool(lo), "upper_tail_pass": bool(up),
            "both_tails_pass": bool(lo and up)}


# --------------------------------------------------------------------------
# VaR / ES (supporting) and CRPS
# --------------------------------------------------------------------------
def var_es(R, p):
    """lower tail of R; for the upper tail pass -R."""
    q = np.quantile(R, p)
    return float(-q), float(-R[R <= q].mean())


def crps_pooled(sample: np.ndarray, y: np.ndarray) -> float:
    """Mean CRPS of the empirical distribution of `sample` (1-D) against each y.
    CRPS(F, y) = E|X-y| - 0.5 E|X-X'|, computed exactly from sorted samples."""
    x = np.sort(sample.ravel())
    n = x.size
    cs = np.concatenate([[0.0], np.cumsum(x)])
    # E|X - X'| = (2/n^2) * sum_i (2i - n - 1) x_(i)   (i = 1..n)
    i = np.arange(1, n + 1)
    gini = 2.0 * np.sum((2 * i - n - 1) * x) / n ** 2
    k = np.searchsorted(x, y, side="right")           # number of x <= y
    e_abs = (y * k - cs[k] + (cs[-1] - cs[k]) - y * (n - k)) / n
    return float(np.mean(e_abs - 0.5 * gini))


# --------------------------------------------------------------------------
# one call that does everything for a model
# --------------------------------------------------------------------------
def evaluate_model(sim_by_H: dict, df, p_list=(0.01, 0.05), crisis=CRISIS,
                   robust=ROBUST, crps_H=20) -> dict:
    """sim_by_H: {H: array (M, H)}. Returns dict of DataFrames / numbers."""
    train_r = train_returns(df)
    out = {"compare": {}, "tail_pass": {}, "var_es": [], "crps": None, "n_windows": {}}
    for H, sim in sim_by_H.items():
        for period, rng in (("crisis", crisis), ("robust", robust)):
            win = valid_windows(df, H, rng)
            out["n_windows"][(period, H)] = int(len(win))
            for p in p_list:
                thr = thresholds(train_r, p)
                cmp_df = compare(sim, win, thr, p)
                out["compare"][(period, H, p)] = cmp_df
                out["tail_pass"][(period, H, p)] = tail_pass(cmp_df)
        for p in p_list:
            R = sim.sum(1)
            for tail, x in (("lower", R), ("upper", -R)):
                v, e = var_es(x, p)
                out["var_es"].append({"H": H, "p": p, "tail": tail, "VaR": v, "ES": e})
    if crps_H in sim_by_H:
        y = df.loc[robust[0]:robust[1]]
        y = y.loc[y["use"], "log_return"].to_numpy()
        out["crps"] = crps_pooled(sim_by_H[crps_H], y)
    out["var_es"] = pd.DataFrame(out["var_es"])
    return out
