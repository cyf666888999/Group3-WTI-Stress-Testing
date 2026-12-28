# GARCH(1,1)-t benchmark for WTI daily log returns -- Group 3, IFTE0023
# Fits on 2000-2019, simulates H-day paths, and tests them on the 2020 crisis and 2021-2025.
# Five variants (V1-V5) then change one element each to explain why the benchmark fails.
# Input: data_out/wti_returns_flagged.csv and wti_eval.py (shared by all four models).
# Run from the garch folder, so that both are found.
# Output: tables in results_garch/, figures in results_garch/figures/.
import json, sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from matplotlib.lines import Line2D
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

import wti_eval as ev  # shared evaluation code

IN_NOTEBOOK = "ipykernel" in sys.modules
if not IN_NOTEBOOK:
    matplotlib.use("Agg")  # script: save the figures without opening windows

# ---------------- Settings ----------------
DATA_FILE = "data_out/wti_returns_flagged.csv"
OUT_DIR = Path("results_garch")
FIG_DIR = OUT_DIR / "figures"
M, SEED = 10_000, 2026          # number of simulated paths, random seed
N_DRAWS = 1_000                 # parameter draws in variant V5 (M / N_DRAWS paths each)
SCALE = 100.0                   # fit in percent for numerical stability
HORIZONS = (20, 10, 5)
P_LIST = (0.01, 0.05)
TRAIN, CRISIS, ROBUST = ev.TRAIN_FULL, ev.CRISIS, ev.ROBUST  # 2000-2019, 2 Mar-30 Jun 2020, 2021-2025

FIG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------- Evaluation functions ----------------
def returns(df, rng):
    """Usable log returns within a date range."""
    d = df.loc[rng[0]:rng[1]]
    return d.loc[d["use"], "log_return"]


def cum_paths(paths):
    """Cumulative log returns, starting from 0."""
    return np.concatenate([np.zeros((len(paths), 1)), np.cumsum(paths, axis=1)], axis=1)


def evaluate(sims, cases):
    """Compare simulations with the realised windows of each (period, H, data, dates) case."""
    tables, passes = [], []
    for period, H, data, dates in cases:
        win = ev.valid_windows(data, H, dates)
        for p in P_LIST:
            c = ev.compare(sims[H], win, ev.thresholds(train_r, p), p)
            passes.append({"period": period, "H": H, "p": p, "n_windows": len(win), **ev.tail_pass(c)})
            c.insert(0, "p", p); c.insert(0, "H", H); c.insert(0, "period", period)
            tables.append(c)
    return pd.concat(tables), pd.DataFrame(passes)


# ---------------- GARCH functions ----------------
def fit_garch(dist="t", o=0):
    """Fit GARCH(1,1) to the training returns; o=1 adds the GJR leverage term."""
    return arch_model(train_r * SCALE, mean="Constant", vol="GARCH", p=1, o=o, q=1,
                      dist=dist, rescale=False).fit(disp="off")


def unscale(params):
    """Convert estimates from percent back to raw returns and simplify their names."""
    units = {"mu": SCALE, "omega": SCALE ** 2}
    return {k.split("[")[0]: float(v / units.get(k, 1)) for k, v in params.items()}


def uncond_var(par):
    return par["omega"] / (1 - par["alpha"] - par["beta"] - par.get("gamma", 0) / 2)


def simulate_garch(par, M, H, rng, s2_start=None):
    """Simulate M paths of H days, by default from the unconditional variance.
    Parameters may be scalars or arrays of length M; without nu the shocks are normal."""
    mu, om, a, b, g = (par.get(k, 0) for k in ("mu", "omega", "alpha", "beta", "gamma"))
    if "nu" in par:
        nu = np.broadcast_to(par["nu"], M)[:, None]
        eta = rng.standard_t(nu, size=(M, H)) * np.sqrt((nu - 2) / nu)  # unit-variance t shocks
    else:
        eta = rng.standard_normal((M, H))
    sig2 = np.broadcast_to(uncond_var(par) if s2_start is None else s2_start, M)
    out = np.empty((M, H))
    for h in range(H):
        eps = np.sqrt(sig2) * eta[:, h]
        out[:, h] = mu + eps
        sig2 = om + (a + g * (eps < 0)) * eps ** 2 + b * sig2
    return out


# ---------------- Estimation and residual diagnostics ----------------
df = ev.load_flagged(DATA_FILE)
train = returns(df, TRAIN)
train_r = ev.train_returns(df)

res = fit_garch()
par, se = unscale(res.params), unscale(res.std_err)
persistence, nu = par["alpha"] + par["beta"], par["nu"]
assert par["omega"] > 0 and par["alpha"] >= 0 and par["beta"] >= 0
assert persistence < 1, "non-stationary fit"
assert nu > 2, "innovation variance undefined"
s2_bar = uncond_var(par)
(OUT_DIR / "garch_fit_summary.txt").write_text(str(res.summary()))

z = np.asarray(res.std_resid)
t_scale = np.sqrt((nu - 2) / nu)
sign_bias = stats.linregress((z[:-1] < 0).astype(float), z[1:] ** 2)
diag = {"ljungbox_z_lag10_p": float(acorr_ljungbox(z, lags=[10])["lb_pvalue"].iloc[0]),
        "ljungbox_z2_lag10_p": float(acorr_ljungbox(z ** 2, lags=[10])["lb_pvalue"].iloc[0]),
        "ks_t_p": float(stats.kstest(z / t_scale, "t", args=(nu,)).pvalue),
        "sign_bias_slope": float(sign_bias.slope), "sign_bias_p": float(sign_bias.pvalue),
        "std_resid_skew": float(stats.skew(z)),
        "std_resid_excess_kurt": float(stats.kurtosis(z))}

# ---------------- Simulation ----------------
rng = np.random.default_rng(SEED)
sims = {H: simulate_garch(par, M, H, rng) for H in HORIZONS}
sim20 = sims[20]
R20 = sim20.sum(1)
np.save(OUT_DIR / "garch_sim_H20.npy", sim20)

# ---------------- Evaluation: main periods, then crisis sensitivity checks ----------------
df_no22 = df.copy()
df_no22.loc["2020-04-22", "use"] = False
CRISIS_MAY = (CRISIS[0], "2020-05-29")
main = {"crisis": (df, CRISIS), "robust": (df, ROBUST)}
sensitivity = {"crisis_end_29may": (df, CRISIS_MAY),
               "crisis_no_22apr": (df_no22, CRISIS),
               "crisis_end_29may_no_22apr": (df_no22, CRISIS_MAY)}
cases = ([(name, H, *main[name]) for H in HORIZONS for name in main]
         + [(name, H, *v) for name, v in sensitivity.items() for H in HORIZONS])

allc, summ = evaluate(sims, cases)
n_windows = {f"{r.period}_H{r.H}": r.n_windows for r in summ.itertuples() if r.period in main}

risk = pd.DataFrame(
    [(H, p, tail, *ev.var_es(sign * sims[H].sum(1), p))
     for H in HORIZONS for p in P_LIST for tail, sign in (("lower", 1), ("upper", -1))],
    columns=["H", "p", "tail", "VaR", "ES"])

# CRPS on 2021-2025: GARCH vs historical simulation (HS)
hs20 = train_r[np.random.default_rng(SEED).integers(0, len(train_r), size=(M, 20))]
y_rob = returns(df, ROBUST).to_numpy()
crps_g, crps_hs = ev.crps_pooled(sim20, y_rob), ev.crps_pooled(hs20, y_rob)
summ["crps_le_hs"] = crps_g <= crps_hs
summ["success"] = summ["both_tails_pass"] & summ["crps_le_hs"]

# ---------------- Save and print results ----------------
crisis_r = returns(df, CRISIS).to_numpy()
lo, hi = train_r.min(), train_r.max()
extra = {
    "seed": SEED, "M": M, "N_train": len(train_r), "params": par, "std_err": se,
    "persistence_alpha_plus_beta": persistence,
    "half_life_days": float(np.log(0.5) / np.log(persistence)),
    "uncond_daily_vol": float(np.sqrt(s2_bar)),
    "train_daily_vol": float(train_r.std(ddof=1)),
    "loglik": float(res.loglikelihood), "aic": float(res.aic), "bic": float(res.bic),
    "residual_diagnostics": diag,
    "train_min": float(lo), "train_max": float(hi),
    "crisis_n_returns": len(crisis_r),
    "crisis_n_outside_train_range": int(((crisis_r < lo) | (crisis_r > hi)).sum()),
    "sim_share_days_below_train_min_H20": float((sim20 < lo).mean()),
    "sim_share_days_above_train_max_H20": float((sim20 > hi).mean()),
    "theory_var_R20": 20 * s2_bar, "sim_var_R20": float(R20.var(ddof=1)),
    "hs_var_R20": float(20 * train_r.var(ddof=1)),
    "sim_VaR01_lower_R20": float(-np.quantile(R20, .01)),
    "sim_VaR01_upper_R20": float(np.quantile(R20, .99)),
    "garch_sim_acf1_sq_mean_H20": float(ev.path_stats(sim20, ev.thresholds(train_r, .01))["acf1_sq"].mean()),
    "crisis_acf1_sq_realised": float(pd.Series(crisis_r ** 2).autocorr(1)),
    "crps_garch_2021_2025": crps_g, "crps_hs_2021_2025": crps_hs,
    "n_windows": n_windows,
}
allc.to_csv(OUT_DIR / "garch_comparison_all.csv", index=False)
summ.to_csv(OUT_DIR / "garch_tail_pass.csv", index=False)
risk.to_csv(OUT_DIR / "garch_var_es.csv", index=False)
(OUT_DIR / "garch_extra.json").write_text(json.dumps(extra, indent=2))

pd.set_option("display.width", 200)
print(res.summary())
print(json.dumps(extra, indent=2))
print(summ.to_string(index=False))
k = allc[(allc.period == "crisis") & (allc.H == 20) & (allc.p == 0.01)]
print("\nE1 (H = 20, p = 0.01, crisis C): percentile u_k of the realised extreme")
print(k[["statistic", "tail", "realised_extreme", "sim_median", "u_k", "in_band"]].to_string(index=False))
print("\nVaR / ES of R_H:")
print(risk.to_string(index=False))
print(f"\nResults saved to {OUT_DIR}/")

# ---------------- Seed check: is the 2021-2025 pass robust (H = 20, p = 0.01)? ----------------
seed_rows = []
for seed in range(50):
    sim = {20: simulate_garch(par, M, 20, np.random.default_rng(seed))}
    _, t = evaluate(sim, [("robust", 20, df, ROBUST)])
    seed_rows.append(t[t["p"] == 0.01].assign(seed=seed))
seed_check = pd.concat(seed_rows)
seed_check.to_csv(OUT_DIR / "garch_seed_check.csv", index=False)
print("\nSeed check, 2021-2025 (H = 20, p = 0.01): number of seeds 0-49 that pass")
print(seed_check[["lower_tail_pass", "upper_tail_pass", "both_tails_pass"]].sum().to_string())


# ---------------- Variants V1-V5: why does the benchmark fail? ----------------
res_n, res_g = fit_garch("normal"), fit_garch(o=1)

# V3: filter the variance from the end of 2019 to 28 Feb 2020 with fixed parameters (no look-ahead)
s2_feb = (res.conditional_volatility[-1] / SCALE) ** 2
shocks = returns(df, ("2020-01-01", "2020-02-28")).to_numpy() - par["mu"]
for eps in [res.resid[-1] / SCALE, *shocks]:
    s2_feb = par["omega"] + par["alpha"] * eps ** 2 + par["beta"] * s2_feb

# V4: highest in-sample variance (2008-09)
s2_max = (res.conditional_volatility.max() / SCALE) ** 2

# V5: draw parameters from the asymptotic normal distribution of the estimates, keep valid draws
cov = res.param_cov.to_numpy()
with np.errstate(all="ignore"):  # spurious matmul warnings on macOS
    draws = pd.DataFrame(np.random.default_rng(SEED + 1).multivariate_normal(
        res.params, (cov + cov.T) / 2, size=4 * N_DRAWS, method="cholesky"), columns=list(par))
draws = draws.query("omega > 0 and alpha >= 0 and beta >= 0 and alpha + beta < 1 and nu > 2.05")
assert len(draws) >= N_DRAWS, "too few valid parameter draws"
draws = draws[:N_DRAWS] / [SCALE, SCALE ** 2, 1, 1, 1]
par_unc = {k: np.repeat(draws[k].to_numpy(), M // N_DRAWS) for k in draws}

variants = {"V0  GARCH-t (benchmark)": (par, None),
            "V1  GARCH-Normal": (unscale(res_n.params), None),
            "V2  GJR-GARCH-t": (unscale(res_g.params), None),
            "V3  start at 28 Feb 2020 σ": (par, s2_feb),
            "V4  start at max σ (2008)": (par, s2_max),
            "V5  + parameter uncertainty": (par_unc, None)}
main_cases = [(name, H, *main[name]) for name in main for H in HORIZONS]
real20 = ev.valid_windows(df, 20, CRISIS).sum(1)
var_R20, uk_tables, pass_tables, key_rows = {}, [], [], []
for name, (par_v, s2_start) in variants.items():
    rng = np.random.default_rng(SEED)  # same shocks seed for every variant
    sims_v = {H: simulate_garch(par_v, M, H, rng, s2_start) for H in HORIZONS}
    uk_v, pass_v = evaluate(sims_v, main_cases)
    R = var_R20[name] = sims_v[20].sum(1)
    crps_v = ev.crps_pooled(sims_v[20], y_rob)
    uk_tables.append(uk_v.assign(variant=name))
    pass_tables.append(pass_v.assign(variant=name, crps=crps_v, crps_le_hs=crps_v <= crps_hs,
                                     success=pass_v["both_tails_pass"] & (crps_v <= crps_hs)))
    key_rows.append({
        "variant": name,
        "start_daily_vol": np.median(np.sqrt(uncond_var(par_v) if s2_start is None else s2_start)),
        "VaR01_lower_R20": -np.quantile(R, .01), "VaR01_upper_R20": np.quantile(R, .99),
        "P_R20_le_real_min": (R <= real20.min()).mean(),
        "P_R20_ge_real_max": (R >= real20.max()).mean(), "crps_2021_2025": crps_v})
uk_all, pass_all, key = pd.concat(uk_tables), pd.concat(pass_tables), pd.DataFrame(key_rows)
uk_all.to_csv(OUT_DIR / "ablation_uk_all.csv", index=False)
pass_all.to_csv(OUT_DIR / "ablation_tail_pass.csv", index=False)
key.to_csv(OUT_DIR / "ablation_key_numbers.csv", index=False)

print("\nVariants, H = 20:")
print(key.round(4).to_string(index=False))
print("\nVariants, u_k in crisis C (H = 20, p = 0.01; Report Table B15):")
k = uk_all.query("period == 'crisis' and H == 20 and p == 0.01 and criterion")
print(k.pivot(index="variant", columns=["statistic", "tail"], values="u_k").round(4).to_string())


# ---------------- Figures ----------------
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY = "#9c9c9c"
INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "semibold",
    "axes.titlelocation": "left", "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 1, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "legend.frameon": False, "legend.labelcolor": INK2,
    "lines.linewidth": 2, "lines.solid_capstyle": "round",
})


def save(fig, name):
    fig.savefig(FIG_DIR / name)
    if IN_NOTEBOOK:
        plt.show()
    plt.close(fig)


# ---- Presentation slide 1: daily log returns and in-sample GARCH conditional volatility ----
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True,
                               gridspec_kw={"height_ratios": [1.2, 1]})
use = df[df["use"]]
ax1.plot(use.index, use["log_return"], color=GRAY, lw=0.6)
for ax in (ax1, ax2):
    ax.axvspan(pd.Timestamp(CRISIS[0]), pd.Timestamp(CRISIS[1]), color=ORANGE, alpha=0.18, lw=0)
    ax.axvspan(pd.Timestamp(ROBUST[0]), pd.Timestamp(ROBUST[1]), color=AQUA, alpha=0.10, lw=0)
ax1.set_title("WTI daily log returns, 2000–2025")
ax1.set_ylabel("log return")
ax1.text(pd.Timestamp("2010-01-01"), ax1.get_ylim()[1] * 0.92, "fit sample 2000–2019",
         color=INK2, ha="center", va="top")
ax1.annotate("crisis C\n(Mar–Jun 2020)", xy=(pd.Timestamp("2020-05-01"), 0.33),
             xytext=(pd.Timestamp("2015-06-01"), 0.33), color=INK2, va="center",
             arrowprops=dict(arrowstyle="-", color=AXIS, lw=1))
ax1.text(pd.Timestamp("2023-07-01"), ax1.get_ylim()[1] * 0.92, "check\n2021–2025",
         color=INK2, ha="center", va="top")

ax2.plot(train.index, res.conditional_volatility / SCALE, color=BLUE, lw=1.2)
ax2.axhline(np.sqrt(s2_bar), color=INK2, lw=1)
ax2.text(pd.Timestamp("2021-03-01"), np.sqrt(s2_bar) * 1.06,
         f"unconditional σ̄ = {np.sqrt(s2_bar):.2%}", color=INK2, va="bottom")
ax2.set_title("GARCH(1,1)-t conditional volatility σ_t (in-sample)")
ax2.set_ylabel("daily σ_t")
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
fig.tight_layout()
save(fig, "fig1_returns_condvol.png")


# ---- Report Figure B7: fan chart of simulated 20-day cumulative returns vs realised crisis paths ----
H = 20
S_sim = cum_paths(sim20)
win = ev.valid_windows(df, H, CRISIS)
S_real = cum_paths(win)
h = np.arange(H + 1)
q = {k: np.quantile(S_sim, k, axis=0) for k in (.01, .05, .25, .5, .75, .95, .99)}

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.fill_between(h, q[.01], q[.99], color=BLUE, alpha=0.10, lw=0)
ax.fill_between(h, q[.05], q[.95], color=BLUE, alpha=0.16, lw=0)
ax.fill_between(h, q[.25], q[.75], color=BLUE, alpha=0.26, lw=0)
ax.plot(h, q[.5], color=BLUE)
for path in S_real:
    ax.plot(h, path, color=ORANGE, lw=0.8, alpha=0.45)
lo_i, hi_i = S_real[:, -1].argmin(), S_real[:, -1].argmax()
for i, lab in ((lo_i, "worst crisis window"), (hi_i, "best crisis window")):
    ax.plot(h, S_real[i], color=ORANGE, lw=2)
    ax.plot(H, S_real[i, -1], "o", ms=8, color=ORANGE, mec="white", mew=2)
    ax.annotate(f"{lab}\nR₂₀ = {S_real[i, -1]:+.2f}", (H, S_real[i, -1]),
                xytext=(8, 0), textcoords="offset points", va="center", color=INK)
ax.set_xlim(0, H + 5.5)
ax.set_xticks(range(0, H + 1, 5))
ax.set_title("Simulated 20-day cumulative log return vs crisis C (2020)")
ax.set_xlabel("trading day h")
ax.set_ylabel("cumulative log return S_h")
ax.legend(handles=[
    plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.48, lw=0),
    plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.25, lw=0),
    plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.10, lw=0),
    Line2D([], [], color=BLUE), Line2D([], [], color=ORANGE, lw=1.2)],
    labels=["GARCH 25–75% band", "GARCH 5–95% band", "GARCH 1–99% band", "GARCH median",
            f"realised crisis windows (n = {len(win)})"],
    loc="upper left")
fig.tight_layout()
save(fig, "fig2_fan_chart_crisis.png")


# ---- Report Figure B6: residual diagnostics: QQ plot vs the fitted t, and ACF of squared residuals ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
zz = np.sort(z)
pp_ = (np.arange(1, len(zz) + 1) - 0.5) / len(zz)
theo = stats.t.ppf(pp_, nu) * t_scale
ax1.plot(theo, zz, "o", ms=3.5, color=BLUE, alpha=0.6, mec="none")
lim = [min(theo.min(), zz.min()), max(theo.max(), zz.max())]
ax1.plot(lim, lim, color=INK2, lw=1)
ax1.set_title(f"QQ plot: standardised residuals vs t(ν = {nu:.2f})")
ax1.set_xlabel("theoretical quantile")
ax1.set_ylabel("sample quantile")

lags = np.arange(1, 21)
z2 = z ** 2
z2c = z2 - z2.mean()
acf = np.array([np.sum(z2c[:-k] * z2c[k:]) / np.sum(z2c ** 2) for k in lags])
band = 1.96 / np.sqrt(len(z2))
ax2.axhspan(-band, band, color=GRID, alpha=0.8, lw=0)
ax2.bar(lags, acf, width=0.5, color=BLUE)
ax2.axhline(0, color=AXIS, lw=1)
ax2.set_title("ACF of squared standardised residuals")
ax2.set_ylabel("autocorrelation")
ax2.set_xticks([1, 5, 10, 15, 20])
ax2.grid(axis="x", visible=False)
ax2.set_xlabel(f"lag      (Ljung–Box(10) on z²: p = {diag['ljungbox_z2_lag10_p']:.2f};  "
               f"grey band = ±1.96/√n)")
fig.tight_layout()
save(fig, "fig6_residual_diagnostics.png")


# ---- Report Figure B8: simulated R_20 range by variant vs realised crisis values ----
n_var = len(variants)
fig, ax = plt.subplots(figsize=(10, 4.6))
for i, R in enumerate(var_R20.values()):
    q = np.quantile(R, [.001, .01, .5, .99, .999])
    ax.plot(q[[0, 4]], [i, i], color=BLUE, lw=1.2)
    ax.plot(q[[1, 3]], [i, i], color=BLUE, lw=6, solid_capstyle="butt", alpha=0.55)
    ax.plot(q[2], i, "o", ms=8, color=BLUE, mec="white", mew=2)
ax.scatter(real20, np.full(len(real20), n_var), marker="|", s=110, color=ORANGE, lw=1.4)
for x, lab, ha, dx in ((real20.min(), "worst", "left", 6), (real20.max(), "best", "right", -6)):
    ax.axvline(x, color=ORANGE, lw=2)
    ax.annotate(f"{lab} crisis\nR₂₀ = {x:+.2f}", (x, -0.6), xytext=(dx, 0),
                textcoords="offset points", ha=ha, va="center", color=INK)
ax.set_yticks(range(n_var + 1))
ax.set_yticklabels([*variants, f"realised crisis R₂₀ (n = {len(real20)})"])
ax.set_ylim(n_var + 0.6, -1.0)
ax.set_xlim(-1.6, 1.6)
ax.set_xlabel("20-day cumulative log return R₂₀   (thick bar = 1–99%, thin line = 0.1–99.9%, dot = median)")
ax.set_title("Simulated R₂₀ range by GARCH variant vs the 2020 crisis", fontsize=11)
ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "fig7_ablation_R20_range.png")

print(f"4 figures saved to {FIG_DIR}/")
