# Markov chain regime model (benchmark) - Group 3, WTI stress scenarios

Simulates WTI return paths from a three-state (calm, normal, turbulent) Markov chain fitted on 2000-2019,
and tests them against the 2020 crisis window and 2021-2025 (experiments E1-E4).
With one state (K = 1) the model is Historical Simulation.

## Files

| File | What it is |
|---|---|
| `WTI_markov_chain_regime_model.ipynb` | All the code. Runs from top to bottom; saved with its outputs |
| `data/RWTCd.xls` | Raw EIA file: Cushing, OK WTI spot price, daily (series RWTC), as downloaded in October 2026 |
| `data_out/wti_returns_flagged.csv` | Shared group data. Used only in Check 3 |
| `wti_eval.py` | Shared evaluation code. Used only in Check 3 |
| `requirements.txt` | Library versions |
| `mc_results/` | All outputs (created again by each run) |

The model does not need a separate data script: section 3 of the notebook builds the returns from the raw EIA file
with the group's rules. Check 3 confirms that they are identical to the shared file (6,102 eligible returns, 2000-2025).

## How to run

1. Use Python 3.13 and open a terminal in this folder.
2. `pip install -r requirements.txt`
3. Either open the notebook in Jupyter and choose **Run > Run All Cells**, or run

   `jupyter nbconvert --to notebook --execute --inplace WTI_markov_chain_regime_model.ipynb`

4. Look for "CHECK 1", "CHECK 2" and "CHECK 3" in the output. All three must pass:
   - Check 1: the numbers of eligible returns match Table B1.
   - Check 2: with K = 1 the model reproduces HS, up to simulation noise.
   - Check 3: the returns and the evaluation results equal those from the shared file and `wti_eval.py`.

Run time: about 10 seconds on a 2-core CPU. No GPU is needed. There is no training and there are no saved weights.

## Seed and settings

| Setting | Value |
|---|---|
| Seed | 12345 (all horizons, the K = 1, 2, 3 ablation and all sensitivity variants) |
| Simulated paths | M = 10,000 for each of H = 20, 10, 5 |
| Fit period | 2000-2019 (4,604 eligible returns) |
| States | K = 3, from the realised volatility of the previous w = 20 eligible returns |
| Cut-offs | 50th and 90th percentiles of realised volatility (0.0198 and 0.0344) |
| Tail probabilities | p = 0.01 and 0.05 |
| Ablation (E3) | K = 1; K = 2 (cut-off at the 90th percentile); K = 3 |
| Sensitivity (E4) | crisis window ends 29 May; 22 April 2020 return excluded; w = 10; w = 60; tercile cut-offs |

## Which output gives which table or figure

Tables are in `mc_results/appendix_B/`, figures in `mc_results/`.

| Report | Output | Notebook section |
|---|---|---|
| Table B6 (fitted model) | `Table_B6_states.csv` | 5, 14 |
| Table B7 (E1 and 2021-2025, H = 20, p = 0.01) | `Table_B7_comparison.csv` | 8, 14 |
| Table B8 (E1 and E2, all settings) | `Table_B8_tail_results.csv` | 8, 14 |
| Table B9 (E3 ablation) | `Table_B9_ablation.csv` | 10, 14 |
| Table B10 (E4 sensitivity) | `Table_B10_sensitivity.csv` | 11, 14 |
| Table B11 (VaR and ES) | `Table_B11_var_es.csv` | 8, 14 |
| Figure B3 (states) | `fig_MC_states.png` | 4 |
| Figure B4 (simulated paths) | `fig_MC_paths_R20.png` | 7 |
| Figure B5 (ablation) | `fig_MC_E3_ablation.png` | 10 |
| Table B18, Markov chain row | values from Tables B7, B9 and B11 | 14 |
| Numbers quoted in the text of Section 4.4 | printed at the end of the notebook | 14 |

The other `mc_*.csv` files hold the same results unrounded. `fig_MC_transition.png` is not used in the report.
If the report's tables are renumbered, change `TABLE_NO` in section 14 of the notebook and this table.

## Data source

U.S. Energy Information Administration, *Cushing, OK WTI Spot Price FOB (Dollars per Barrel)*, daily, series RWTC:
https://www.eia.gov/dnav/pet/hist/RWTCD.htm. Use the included file to reproduce the results, because EIA can revise the series.
