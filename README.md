# Can Pre-Crisis Data Generate 2020-Level Stress Scenarios for WTI Crude Oil?

Group 3 · IFTE0023 Quantitative Methods and Machine Learning in Finance · UCL Institute of Finance & Technology

This repository contains the code, data and outputs for our group project. We test whether models fitted only on
WTI crude oil returns from before a crisis can generate 20-day stress scenarios as severe as the held-out
2020 oil-market crisis, in both the lower tail (crash) and the upper tail (rebound).

We compare four models, from simple to complex, on the same data and with the same evaluation code:

| Folder | Model | Role | Author |
|---|---|---|---|
| [`hs/`](hs/) | Historical Simulation (HS) | Benchmark 1 | Yufei Cheng |
| [`markov_chain/`](markov_chain/) | Markov chain regime model (calm, normal, turbulent states) | Benchmark 2 | Kaan Kurtkaya |
| [`garch/`](garch/) | GARCH(1,1) with Student-t innovations | Benchmark 3 | Yihuan Wu |
| [`TailGAN/`](TailGAN/) | Tail-GAN with a joint VaR–ES loss | Proposed model | Jingkun Yu |

Each folder is self-contained: it has its own README, `requirements.txt`, input data and saved outputs, and can be
run on its own.

## Repository structure

```
Group3-WTI-Stress-Testing/
├── README.md            this file
├── requirements.txt     combined library list
├── hs/                  Historical Simulation + shared data pipeline (prepare_wti_data.py, wti_eval.py)
├── markov_chain/        Markov chain regime model (Jupyter notebook)
├── garch/               GARCH(1,1)-t
└── TailGAN/             Tail-GAN (Jupyter notebook, stored fits)
```

## Data

- **Source:** U.S. Energy Information Administration (EIA), *Cushing, OK WTI Spot Price FOB (Dollars per Barrel)*,
  daily, series RWTC: https://www.eia.gov/dnav/pet/hist/rwtcd.htm. The raw file is included in each folder,
  because EIA can revise the series.
- **Returns:** daily log returns, 2000–2025. The returns of 20 and 21 April 2020 are excluded because the price on
  20 April 2020 was negative (−$36.98). A price change spanning three or more missing weekdays is not treated as a
  daily return.
- **Periods:**

| Set | Period | Eligible returns | Use |
|---|---|---|---|
| Training | 2000–2016 | 3,855 | Tail-GAN tuning only |
| Validation | 2017–2019 | 749 | Tail-GAN tuning only |
| Final fit | 2000–2019 | 4,604 | All four models |
| Crisis window | 2 March – 30 June 2020 | 83 | Main test (never used for fitting or tuning) |
| Out-of-sample check | 2021–2025 | 1,248 | Robustness and CRPS |

**Shared pipeline.** One script, `hs/prepare_wti_data.py`, builds all data files from the raw EIA file
(`data_out/wti_returns_flagged.csv`), and `wti_eval.py` is the shared evaluation code used by every model.
The Markov chain notebook rebuilds the returns itself and checks that they are identical to the shared file
(its "Check 3").

## Evaluation

Each model simulates M = 10,000 paths of H = 20 trading days (H = 10 and 5 for robustness). For each statistic
(minimum 20-day return, maximum drawdown, maximum 20-day return, maximum run-up), *u* is the share of simulated
paths at or below the most extreme realised value. A tail passes if both of its statistics have
0.01 ≤ *u* ≤ 0.99. A model succeeds only if both tails pass in the crisis window and its mean CRPS over
2021–2025 is no higher than that of HS. Full definitions are in Section 4.2 of the report.

## Main results (H = 20, p = 0.01)

| Model | Crisis window | 2021–2025 (lower / upper) | Simulated 20-day return range | CRPS 2021–2025 | Succeeds |
|---|---|---|---|---|---|
| HS | fail | pass / fail | −0.45 / 0.52 | 0.01235 | no |
| Markov chain (K = 3) | fail | pass / fail | −0.63 / 0.54 | 0.01235 | no |
| GARCH(1,1)-t | fail | pass / pass | −0.72 / 0.53 | 0.01240 | no |
| Tail-GAN (5 seeds) | fail (0 of 5) | both pass for 4 of 5 seeds | −1.66 to −0.38 / 0.72 to 1.63 | 0.01245 (mean) | no |

The realised crisis extremes are −1.20 and +1.29. No model reaches them under our criteria (Table B18 of the report).

## How to reproduce

All code was run with **Python 3.13 on a CPU** (no GPU needed unless stated in a model's README).

```bash
git clone https://github.com/cyf666888999/Group3-WTI-Stress-Testing.git
cd Group3-WTI-Stress-Testing
```

Then follow the README in each folder:

| Model | Commands | Run time |
|---|---|---|
| HS | `cd hs`, `pip install -r requirements.txt`, then the four commands in [`hs/README.md`](hs/README.md) | a few seconds |
| Markov chain | `cd markov_chain`, `pip install -r requirements.txt`, then run the notebook (see [`markov_chain/README.md`](markov_chain/README.md)) | about 10 seconds |
| GARCH(1,1) | `cd garch`, `pip install -r requirements.txt`, then `python garch_benchmark.py` (see [`garch/README.md`](garch/README.md)) | under one minute |
| Tail-GAN | `cd TailGAN`, `pip install -r requirements.txt`, then run `TailGAN.ipynb` (see [`TailGAN/README.md`](TailGAN/README.md)) | 1–2 minutes from the stored fits; about 1–2.5 hours to retrain everything |

The folders were run with slightly different library versions, so the safest way is to install each folder's own
`requirements.txt` in a separate virtual environment. The top-level `requirements.txt` lists every library used by
any folder, without fixed versions.

## Where each table and figure comes from

| Report (Appendix B) | Folder |
|---|---|
| Table B1, Tables B2–B5, Figures B1–B2 | `hs/` |
| Tables B6–B11, Figures B3–B5 | `markov_chain/` |
| Tables B12–B15, Figures B6–B8 | `garch/` |
| Tables B16–B17, B19–B21, Figures B9–B10 | `TailGAN/` |
| Table B18 (comparison) | values taken from the four folders |

Each folder's README lists which output file produces which table or figure.

## Random seeds

| Model | Seed |
|---|---|
| HS | 2026 |
| Markov chain | 12345 |
| GARCH(1,1) | 2026 (2027 for the parameter-uncertainty variant) |
| Tail-GAN | 0–4 (five final runs); 0–2 for tuning |

## Team

Kaan Kurtkaya, Yufei Cheng, Yihuan Wu and Jingkun Yu (Group 3). Each member's contribution is described at the
end of the report.
