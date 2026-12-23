# Historical Simulation (HS) baseline — Group 3, IFTE0023

Code, data and outputs for the HS baseline in Section 4 of the report
(Tables B1–B5, Figures B1–B2). Everything below runs from the raw EIA file.

## Data
- **Raw input:** `raw/EIA_WTI_daily_spot_prices.xls` — Cushing, OK WTI spot price FOB, daily,
  as downloaded from the U.S. Energy Information Administration
  (https://www.eia.gov/dnav/pet/hist/rwtcd.htm). The file covers 1986–2026; only 2000–2025 is used.
- **File the HS model reads:** `data_out/wti_returns_flagged.csv`
  (daily log returns, 5 Jan 2000 – 31 Dec 2025; column `use` = False for excluded returns,
  i.e. 20–21 April 2020, when the price was negative).
- **Periods** (defined in `wti_eval.py`): final fit 2000–2019 (4,604 returns);
  crisis window 2 March – 30 June 2020 (83 returns); out-of-sample check 2021–2025 (1,248 returns).
  HS has no parameters, so the 2000–2016 / 2017–2019 split is not used.

## Settings
- Random seed: **2026** (`SEED` in `run_hs.py`), one NumPy generator `default_rng(2026)`,
  paths drawn in the order H = 20, 10, 5.
- M = 10,000 simulated paths for each horizon H = 20, 10, 5.
- Evaluation: `wti_eval.evaluate_model` (shared by all four models), p = 0.01 and 0.05.

## How to run (Python 3.13; `pip install -r requirements.txt`)
```
python prepare_wti_data.py --input raw/EIA_WTI_daily_spot_prices.xls --window-len 20 --stride 1   # -> data_out/
python run_hs.py --data data_out --out results_hs                                                # -> results_hs/
python make_hs_figures.py --data data_out --out figs_hs                                          # -> Figures B1, B2
python make_hs_tables.py --data data_out --results results_hs --out figs_hs                      # -> Tables B1–B5 values
```
Run time: a few seconds in total.

## Files
| File | Purpose |
|---|---|
| `prepare_wti_data.py` | Raw EIA file → log returns, exclusion flags, splits, 20-day windows (`data_out/`) |
| `wti_eval.py` | Shared evaluation (Section 4.2): per-path statistics, u_k, tail pass/fail, VaR/ES, CRPS |
| `run_hs.py` | Simulates HS and evaluates it (`results_hs/`) |
| `make_hs_figures.py` | Figures B1 and B2 and the Table B2 values |
| `make_hs_tables.py` | Values of Tables B1–B5 (`figs_hs/hs_tables.json`) |

## Outputs and where they appear in the report
| Output | Report |
|---|---|
| `figs_hs/hs_tables.json` → `B1_data` | Table B1 (data splits; std with ddof = 1, bias-corrected excess kurtosis) |
| `results_hs/hs_comparison_all.csv`, `figs_hs/table_B2_HS_H20_p001.csv` | Table B2 |
| `results_hs/hs_tail_pass.csv` | Table B3 |
| `figs_hs/hs_tables.json` → `B3` | Table B4 (sensitivity, E4) |
| `results_hs/hs_var_es.csv` | Table B5 (VaR and ES) |
| `results_hs/hs_extra.json` | CRPS 2021–2025 (0.012345), 13 of 83 crisis returns outside the training range, ACF of squared returns |
| `figs_hs/fig_B1_HS_R20.png`, `figs_hs/fig_B2_crisis_vs_range.png` | Figures B1 and B2 |

Re-running the four commands reproduces all of these exactly (checked on 11 December 2026).
