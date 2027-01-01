# Tail-GAN (proposed model) — Group 3, IFTE0023

Code, data and outputs for the Tail-GAN part of Section 4 of the report
(Tables B16, B17, B19–B21, the Tail-GAN row of Table B18, and Figures B9–B10).
Everything below runs from the raw EIA file.

The model follows Cont, Cucuringu, Xu and Zhang (2026), *Tail-GAN: Learning to simulate tail risk scenarios*.
The code is adapted from the authors' implementation (https://github.com/chaozhang-ox/Tail-GAN);
comments in the notebook mark the differences.

## Data
- **Raw input:** `raw/EIA_WTI_daily_spot_prices.xls` — Cushing, OK WTI spot price FOB, daily,
  from the U.S. Energy Information Administration (https://www.eia.gov/dnav/pet/hist/rwtcd.htm).
- **Files the model reads** (made by the shared script `prepare_wti_data.py`):
  `data_out/wti_returns_flagged.csv` (daily log returns; `use` = False for excluded returns),
  `windows_train_L20.npy` and `windows_train_full_L20.npy` (standardised 20-day windows of 2000–2016 and 2000–2019),
  `scaler.json` and `scaler_full.json` (their mean and standard deviation).
- **Periods:** tuning fit 2000–2016; validation 2017–2019; final fit 2000–2019;
  crisis window 2 March – 30 June 2020; out-of-sample check 2021–2025.
  Data from 2020 onwards are never used for fitting or tuning.

## Settings
- **Seeds:** tuning **0, 1, 2**; final fits **0, 1, 2, 3, 4**. Each seed sets NumPy and PyTorch.
- **Tuning grid:** generator learning rate 1e-5, 3e-5, 1e-4, 3e-4 (discriminator: one tenth of it);
  250, 500, 1,000, 2,000, 3,000 and 5,000 iterations; criterion: mean Wasserstein-1 distance to the 2017–2019 daily returns.
  For the standard GAN loss (ablation E3) the grid also has 3e-6.
- **Selected:** 3e-5 and 1,000 iterations (Tail-GAN loss); 1e-5 and 1,000 iterations (standard GAN loss).
- **Loss:** joint VaR–ES score at 1% and 5% on 46 long and short strategies; batch size 1,000.
- M = 10,000 simulated paths per seed for H = 20; H = 10 and 5 use the first 10 and 5 days of the same paths.
- Evaluation: `wti_eval.py` (shared by all four models). The notebook has a copy of it and checks that both give identical results.

## How to run (Python 3.13; `pip install -r requirements.txt`)
```
python prepare_wti_data.py --input raw/EIA_WTI_daily_spot_prices.xls --window-len 20 --stride 1   # -> data_out/
jupyter nbconvert --to notebook --execute --inplace TailGAN.ipynb                                 # -> figs_tailgan/
```
Or open `TailGAN.ipynb` in Jupyter and run all cells.

`RUN_MODE` in the first code cell (or the environment variable `TAILGAN_RUN_MODE`) sets how much is computed:

| `RUN_MODE` | What it does | Run time (CPU) | Output |
|---|---|---|---|
| `"saved"` (default) | reads the stored fits in `results_*/` and makes all tables and figures | 1–2 minutes | `figs_tailgan/` |
| `"full"` | repeats everything: tuning, 15 final fits, evaluation, tables and figures | about 1–2.5 hours | `results_rerun/` |
| `"quick"` | tiny test that the code runs; its numbers are not results | about 1 minute | `results_quicktest/` |

No GPU is needed; all results were computed on a CPU.
The package versions differ from those of the HS folder, so please use a separate environment.

## Files
| File or folder | Purpose |
|---|---|
| `TailGAN.ipynb` | All Tail-GAN code from top to bottom: model, tuning, final fits, evaluation, tables and figures (outputs included) |
| `prepare_wti_data.py` | Shared: raw EIA file → `data_out/` |
| `wti_eval.py` | Shared evaluation (Section 4.2) |
| `results_tune/`, `results_tune_bce_ext/` | Stored tuning results: Tail-GAN loss, standard GAN loss |
| `results_tailgan/` | Stored final fits of the main model: paths, losses, generator weights, evaluation |
| `results_bce/`, `results_stage2/` | The same for the two ablations: standard GAN loss, Stage 2 strategies only |
| `figs_tailgan/` | Tables and figures of the report |

## Outputs and where they appear in the report
| Output | Report |
|---|---|
| `figs_tailgan/table_B16_tailgan_H20_p001.csv` | Table B16 |
| `figs_tailgan/table_B17_tail_pass_counts.csv` | Table B17 |
| `figs_tailgan/table_B18_tailgan_row.csv` | Table B18, Tail-GAN row |
| `figs_tailgan/table_B19_ablation.csv` | Table B19 (E3) |
| `figs_tailgan/table_B20_path_diagnostics.csv` | Table B20 |
| `figs_tailgan/table_B21_sensitivity.csv` | Table B21 (E4) |
| `figs_tailgan/fig_B9_tailgan_R20.png`, `figs_tailgan/fig_B10_E3_ablation.png` | Figures B9 and B10 |
| `figs_tailgan/text_numbers.json` | Section 4.4 text: selected settings, W1, days outside the 2000–2019 range, CRPS by seed |

## Reproducibility
- **Exact:** the default `"saved"` mode reproduces the tables and figures from the stored simulated paths.
- **Retraining:** GAN training magnifies tiny floating-point differences, so `"full"` gives slightly different numbers on another
  processor or with another number of threads, even with the same seeds and package versions. The same computer gives the same numbers each time.
  We repeated all 15 final fits on a second machine (1 January 2027). The conclusions were the same: no seed passes either tail in
  the crisis window (largest u for the minimum 20-day return 0.0015, against 0.0013 in the report), and every seed has a higher CRPS than HS.
  Some counts moved by one seed: in 2021–2025 (H = 20, p = 0.01) both tails passed for 5 of 5 seeds instead of 4 of 5 for the main model,
  and for 0 of 5 instead of 1 of 5 with the Stage 2 strategies only. This is why the fitted generators and paths of the report are stored here.
- The full tuning grid was not repeated in that check; only the selected learning rate was (seeds 0–2, up to 1,000 iterations; mean W1 at 1,000 iterations 0.00216 both times).

## AI assistance
Claude (Anthropic), a large language model, was used as a coding assistant for this folder: to help write, combine, comment,
debug and test the Tail-GAN notebook, and to draft this README. The numbers in the tables and figures are computed by the code.
