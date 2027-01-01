"""
prepare_wti_data.py  --  Group 3, IFTE0023
Single source of truth for WTI data cleaning, splitting and windowing.

Input : EIA 'Cushing, OK WTI Spot Price FOB': the raw EIA .xls download (sheet 'Data 1'),
        the group xlsx (sheet 'EIA Raw Data'), or a csv with Date,Price columns.
Output: ./data_out/
    wti_returns_flagged.csv   every return with flags (nothing is deleted)
    wti_returns_clean.csv     returns used for modelling + 'split' column
    split_<name>.csv          one file per split
    scaler.json               mean/std fitted on TRAIN only
    windows_<split>_L<L>.npy  sliding windows (optional, see --window-len)
    data_report.json / .txt   counts, ranges, leakage checks

Everything the group still has to AGREE ON is in CONFIG below.
Run:  python prepare_wti_data.py --input WTI_combined_research_data_1.xlsx
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# CONFIG  (edit only after the group has agreed; every change is logged)
# --------------------------------------------------------------------------
CONFIG = {
    "sample_start": "2000-01-04",   # first price used (Stage 1: 2000-2025)
    "sample_end": "2025-12-31",
    # time-based splits on the RETURN date (inclusive).
    # Agreed Dec 2026: train 2000-2016, validation 2017-2019 (tuning only).
    "splits": {
        "train":  ("2000-01-01", "2016-12-31"),
        "val":    ("2017-01-01", "2019-12-31"),
        "test_2020": ("2020-01-01", "2020-12-31"),
        "robust_2021_2025": ("2021-01-01", "2025-12-31"),
    },
    # After tuning on 'val', the final models are refitted on train+val.
    "train_full": ("2000-01-01", "2019-12-31"),
    # Crisis window C of Stage 2 (Section 2.1): 2 Mar - 30 Jun 2020.
    # Flagged in column 'in_crisis'. Sensitivity (E4): end on 2020-05-29.
    "crisis_window": ("2020-03-02", "2020-06-30"),
    # Returns that span >= this many missing WEEKDAYS (holidays included,
    # so 1-2 = holiday pairs such as Thanksgiving+Friday, tolerated) are treated as multi-day returns.
    "gap_max_missing_weekdays": 3,
    "gap_action": "exclude",        # "exclude" or "keep" (flag only)
}


def load_prices(path: Path) -> pd.Series:
    if path.suffix.lower() == ".xls":          # raw EIA download (sheet 'Data 1', 3 header rows)
        df = pd.read_excel(path, sheet_name="Data 1", header=None, engine="calamine").iloc[3:]
    elif path.suffix.lower() in (".xlsx", ".xlsm"):
        df = pd.read_excel(path, sheet_name="EIA Raw Data", header=None)
    else:
        df = pd.read_csv(path, header=None)
    df = df.iloc[:, :2]
    df.columns = ["Date", "Price"]
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date")
    assert not df["Date"].duplicated().any(), "duplicate dates in raw data"
    return df.set_index("Date")["Price"]


def build_returns(prices: pd.Series, cfg: dict) -> pd.DataFrame:
    p = prices.loc[cfg["sample_start"]:cfg["sample_end"]]
    df = pd.DataFrame({"price": p})
    df["prev_price"] = df["price"].shift(1)
    df["nonpositive"] = (df["price"] <= 0) | (df["prev_price"] <= 0)
    df["missing_price"] = df["price"].isna() | df["prev_price"].isna()
    # first observation has no previous price: no return, not an error
    df = df.iloc[1:].copy()
    ok = ~df["nonpositive"] & ~df["missing_price"]
    df["log_return"] = np.where(ok, np.log(df["price"] / df["prev_price"]), np.nan)

    prev_date = df.index.to_series().shift(1)
    prev_date.iloc[0] = prices.loc[:df.index[0]].index[-2]  # true previous obs
    df["missing_weekdays"] = [
        max(np.busday_count(a.date(), b.date()) - 1, 0)
        for a, b in zip(prev_date, df.index)
    ]
    df["gap_flag"] = df["missing_weekdays"] >= cfg["gap_max_missing_weekdays"]

    df["exclude_reason"] = ""
    df.loc[df["nonpositive"], "exclude_reason"] = "non-positive price"
    if cfg["gap_action"] == "exclude":
        m = df["gap_flag"] & (df["exclude_reason"] == "")
        df.loc[m, "exclude_reason"] = "multi-day gap"
    df["use"] = df["log_return"].notna() & (df["exclude_reason"] == "")

    df["split"] = "unassigned"
    for name, (a, b) in cfg["splits"].items():
        df.loc[a:b, "split"] = name
    # Years inside the final-refit sample (train_full) that are in neither
    # train nor val (e.g. 2017-2019 when val = 2014-2016): used ONLY for the
    # final refit, never for tuning. They must stay in the clean file.
    fa, fb = cfg["train_full"]
    gap = (df.index >= fa) & (df.index <= fb) & (df["split"] == "unassigned")
    df.loc[gap, "split"] = "refit_only"
    df["in_crisis"] = False
    if cfg["crisis_window"]:
        a, b = cfg["crisis_window"]
        df.loc[a:b, "in_crisis"] = True
    df.index.name = "Date"
    return df


def make_windows(df: pd.DataFrame, split: str, L: int, stride: int, scaler=None):
    """Sliding windows of L CONSECUTIVE usable returns inside one split.
    A window never crosses a split boundary, an excluded return or a gap."""
    d = df.reset_index()
    if split == "train_full":
        fa, fb = CONFIG["train_full"]
        inside = (d["Date"] >= fa) & (d["Date"] <= fb)
    else:
        inside = d["split"] == split
    ok = (inside & d["use"]).to_numpy()
    r = d["log_return"].to_numpy()
    if scaler is not None:
        r = (r - scaler["mean"]) / scaler["std"]
    out, i = [], 0
    while i + L <= len(d):
        if ok[i:i + L].all():
            out.append(r[i:i + L]); i += stride
        else:
            i += 1
    return np.asarray(out)[..., None] if out else np.empty((0, L, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="data_out")
    ap.add_argument("--window-len", type=int, default=0, help="e.g. 30; 0 = skip")
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True, parents=True)

    prices = load_prices(Path(a.input))
    df = build_returns(prices, CONFIG)
    df.to_csv(out / "wti_returns_flagged.csv")
    clean = df[df["use"] & (df["split"] != "unassigned")].copy()
    clean[["price", "log_return", "split", "in_crisis"]].to_csv(out / "wti_returns_clean.csv")
    for s in CONFIG["splits"]:
        clean[clean["split"] == s][["price", "log_return"]].to_csv(out / f"split_{s}.csv")

    tr = clean[clean["split"] == "train"]["log_return"]
    scaler = {"mean": float(tr.mean()), "std": float(tr.std()), "fit_on": "train only"}
    json.dump(scaler, open(out / "scaler.json", "w"), indent=2)
    fa, fb = CONFIG["train_full"]
    full = clean.loc[fa:fb]
    full[["price", "log_return"]].to_csv(out / "split_train_full.csv")
    scaler_full = {"mean": float(full["log_return"].mean()),
                   "std": float(full["log_return"].std()),
                   "fit_on": "train_full (final refit)"}
    json.dump(scaler_full, open(out / "scaler_full.json", "w"), indent=2)

    # ---------------- leakage / sanity checks ----------------
    ends = {s: clean[clean.split == s].index.max() for s in CONFIG["splits"]}
    starts = {s: clean[clean.split == s].index.min() for s in CONFIG["splits"]}
    order = list(CONFIG["splits"])
    for x, y in zip(order, order[1:]):
        assert ends[x] < starts[y], f"leakage: {x} overlaps {y}"
    assert not clean["log_return"].isna().any()
    assert (df.loc[df.price <= 0, "use"] == False).all()

    lo, hi = tr.min(), tr.max()
    rep = {"config": CONFIG, "scaler": scaler, "counts": {}, "ranges": {}}
    for s in CONFIG["splits"]:
        x = clean[clean.split == s]["log_return"]
        rep["counts"][s] = int(len(x))
        rep["ranges"][s] = {"start": str(starts[s].date()), "end": str(ends[s].date()),
                            "min": float(x.min()), "max": float(x.max()),
                            "std": float(x.std()), "kurtosis": float(x.kurt())}
    xf = clean.loc[fa:fb]["log_return"]
    rep["train_full"] = {"n": int(len(xf)), "std": float(xf.std()),
                         "kurtosis": float(xf.kurt()), "min": float(xf.min()),
                         "max": float(xf.max())}
    assert rep["train_full"]["n"] == int(((df["use"]) & (df.index >= fa) & (df.index <= fb)).sum()), \
        "train_full is missing usable returns (check split labels)"
    rep["excluded"] = df.loc[~df["use"] & (df["split"] != "unassigned"),
                             "exclude_reason"].value_counts().to_dict()
    rep["gap_flagged_by_split"] = df[df.gap_flag].groupby("split").size().to_dict()
    t20 = clean[clean.split == "test_2020"]["log_return"]
    rep["test2020_vs_train_range"] = {
        "train_min": float(lo), "train_max": float(hi),
        "n_below_train_min": int((t20 < lo).sum()),
        "n_above_train_max": int((t20 > hi).sum()),
        "std_ratio_2020_to_train": float(t20.std() / tr.std())}
    if CONFIG["crisis_window"]:
        a0, b0 = CONFIG["crisis_window"]
        cw = clean.loc[a0:b0]["log_return"]
        rep["crisis_window"] = {
            "n_returns": int(len(cw)), "std": float(cw.std()),
            "n_outside_train_range": int(((cw < lo) | (cw > hi)).sum()),
            "n_outside_train_range_in_2020": int(((t20 < lo) | (t20 > hi)).sum())}
    json.dump(rep, open(out / "data_report.json", "w"), indent=2, default=str)

    if a.window_len:
        for s in list(CONFIG["splits"]) + ["train_full"]:
            sc = scaler_full if s == "train_full" else scaler
            w = make_windows(df, s, a.window_len, a.stride, sc)
            np.save(out / f"windows_{s}_L{a.window_len}.npy", w)
            rep["counts"][f"windows_{s}"] = int(len(w))
        json.dump(rep, open(out / "data_report.json", "w"), indent=2, default=str)

    print(json.dumps(rep, indent=2, default=str))


if __name__ == "__main__":
    main()
