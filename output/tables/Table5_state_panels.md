**Table 5. DMVA on two non-housing US state panels (deployment unit = state).**

| Metric                                             | Cigar: cigarette sales per capita   | Produc: gross state product   |
|:---------------------------------------------------|:------------------------------------|:------------------------------|
| Deployment units G / records n                     | 46 states / 1,380                   | 48 states / 816               |
| Years; split for LOGO + future                     | 1963–1992; 1985                     | 1970–1986; 1983               |
| Random 5-fold R² (MAPE)                            | 0.66 (8.6%)                         | 0.99 (4.9%)                   |
| LOGO R²: pooled / mean of units                    | 0.13 / −3.17                        | 0.95 / −0.30                  |
| Failing units (full-period LOGO)                   | 27/46                               | 12/48                         |
| Median MAE reduction by oracle level correction    | 27.3%                               | 31.0%                         |
| Median within-unit Spearman ρ                      | 0.78                                | 0.94                          |
| Probe vs later bias: r                             | 0.81                                | 0.73                          |
| AUROC for failure: probe / AOA                     | 0.86 / 0.23                         | 0.84 / 0.52                   |
| Gate at Phase-A τ: correct / missed / false alarm  | τ = 10%: 34 / 12 / 0                | τ = 15%: 39 / 6 / 3           |
| MAPE, k = 10: uncalibrated → level / EB / weighted | 22.5% → 17.5% / 17.3% / 18.1%       | 10.2% → 7.9% / 7.9% / 6.4%    |
| Method selected in Phase A (nested LOGO)           | EB shrinkage (46/46)                | Weighted retraining (48/48)   |
| DMVA Phase A time (s)                              | 16.3                                | 15.2                          |

Note. LightGBM (300 trees, 31 leaves, minimum leaf size 10). Failure: R²_g ≤ 0 or MAPE ≥ MAPE⁰_g under full-period LOGO. Probe: the 10 most recent pre-split observations of the held-out state; calibration MAPE is evaluated on the post-split years. Oracle level correction removes each state's mean error. τ chosen by nested LOGO from 10%–50% (miss cost = 2 × false-alarm cost); the modal τ is shown. Median |probe bias| of failing states: Cigar 13.5%, Produc 15.1%.
