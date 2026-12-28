# GARCH(1,1)-t benchmark - Group 3, WTI stress scenarios

Fits a GARCH(1,1) model with Student-t innovations on 2000-2019, simulates WTI return paths, and tests them
against the 2020 crisis window and 2021-2025 (experiments E1, E2 and E4). Five variants (V1-V5) then change one
element each to explain why the benchmark fails.

## Files

| File | What it is |
|---|---|
| `garch_benchmark.py` | All the code. Runs from top to bottom |
| `data_out/wti_returns_flagged.csv` | Shared group data: daily log returns, 5 Jan 2000 - 31 Dec 2025. `use` = False marks excluded returns |
| `wti_eval.py` | Shared evaluation code (periods, u_k, tail pass/fail, VaR and ES, CRPS) |
| `requirements.txt` | Python and library versions |
| `results_garch/` | All outputs (created again by each run) |

`data_out/wti_returns_flagged.csv` and `wti_eval.py` are exact copies of the files in the HS folder.
The data file is built from the raw EIA file by `prepare_wti_data.py` in that folder.

## How to run

1. Use Python 3.13 and open a terminal in this folder.
2. `pip install -r requirements.txt`
3. `python garch_benchmark.py`
4. The last line printed should be "4 figures saved to results_garch/figures/".

To run it in Google Colab instead: upload this folder as `garch.zip`, then run

```
!unzip -qo garch.zip
%cd garch
!pip install -q arch==9.0.0
!python garch_benchmark.py
```

Run time: under one minute on a CPU. No GPU is needed.
There is no hyperparameter tuning and there are no saved weights.

The saved results were produced in Google Colab on 28 December 2026 (Python 3.13.18). A second run on a Mac with
Python 3.9 and older library versions gave the same values for Tables B12-B15 at the precision shown in the report.
In `garch_fit_summary.txt`, the date and time change from run to run.

## Seeds and settings

| Setting | Value |
|---|---|
| Main seed | 2026: one generator, paths drawn in the order H = 20, 10, 5 |
| Variants V1-V5 | shocks use seed 2026 again for each variant |
| V5 parameter draws | seed 2027 (`SEED + 1`), 1,000 valid draws with 10 paths each |
| Seed check | seeds 0-49, for 2021-2025 at H = 20 and p = 0.01 |
| HS sample for the CRPS comparison | seed 2026 (same CRPS as in the HS folder, 0.012345) |
| Simulated paths | M = 10,000 for each of H = 20, 10, 5 |
| Fit period | 2000-2019 (4,604 eligible returns), maximum likelihood, constant mean |
| Starting variance | unconditional variance (V3: 28 February 2020; V4: 2008-09 peak) |
| Tail probabilities | p = 0.01 and 0.05 |
| Sensitivity (E4) | crisis window ends 29 May; 22 April 2020 return excluded |
| Variants | V1 Gaussian innovations; V2 GJR leverage term; V3 start at 28 Feb 2020 variance; V4 start at 2008-09 peak variance; V5 parameter uncertainty |

## Which output gives which table or figure

All files are in `results_garch/`.

| Report | Output |
|---|---|
| Table B12 (estimates) | `garch_extra.json` -> `params`, `std_err`, `half_life_days`, `uncond_daily_vol`, `loglik` |
| Table B13 (H = 20, p = 0.01) | `garch_comparison_all.csv`: `period` = crisis or robust, `H` = 20, `p` = 0.01, `criterion` = True |
| Table B14 (all settings) | `garch_tail_pass.csv`: `period` = crisis or robust |
| Table B15, rows 1-3 (E4) | `garch_comparison_all.csv`: `period` = crisis, crisis_end_29may, crisis_no_22apr; number of windows in `garch_tail_pass.csv` |
| Table B15, rows 4-8 (V1-V5) | `ablation_uk_all.csv`: `period` = crisis, `H` = 20, `p` = 0.01, `criterion` = True |
| Table B18, GARCH row | values from Tables B13-B14, `garch_var_es.csv` (VaR), `garch_extra.json` (CRPS), `garch_sim_H20.npy` (range of R_20) |
| Figure B6 (residuals) | `figures/fig6_residual_diagnostics.png` |
| Figure B7 (fan chart) | `figures/fig2_fan_chart_crisis.png` |
| Figure B8 (variants) | `figures/fig7_ablation_R20_range.png` |

In the CSV files, `robust` means 2021-2025.

Numbers quoted in the text of Section 4.4:

| Number | Output |
|---|---|
| Ljung-Box p = 0.89 and 0.36, sign-bias p = 0.003 | `garch_extra.json` -> `residual_diagnostics` |
| 0.0025% of simulated days below the 2000-2019 minimum | `garch_extra.json` -> `sim_share_days_below_train_min_H20` |
| 20-day returns from -0.72 to 0.53 | row sums of `garch_sim_H20.npy` (10,000 x 20 simulated daily returns) |
| Upper tail passes for 27 of 50 other seeds | `garch_seed_check.csv` |
| CRPS 0.01240 (GARCH) and 0.01235 (HS) | `garch_extra.json` |

`ablation_tail_pass.csv` and `ablation_key_numbers.csv` give further results for V1-V5.
`figures/fig1_returns_condvol.png` was used in the presentation, not in the report.
