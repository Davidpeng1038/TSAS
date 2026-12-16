**Table 2. Performance of LightGBM under validation designs that do and do not match the deployment unit.**

| Validation design                           | Taiwan R²   | Taiwan MAPE   | California R²   | California MAPE   |
|:--------------------------------------------|:------------|:--------------|:----------------|:------------------|
| Random five-fold                            | 0.87        | 13.6%         | 0.77            | 18.4%             |
| Location-grouped five-fold                  | 0.86        | 14.4%         | —               | —                 |
| Spatial-block five-fold                     | 0.82        | 16.1%         | 0.73            | 20.6%             |
| Temporal holdout (final 20%)                | 0.80        | 17.1%         | —               | —                 |
| Rolling origin (2018–2026)                  | 0.84        | 15.4%         | —               | —                 |
| Leave-one-city-out                          | −0.25       | 30.4%         | —               | —                 |
| Leave-one-group-out (station area / county) | 0.34        | 28.0%         | −0.26           | 37.5%             |
| Leave-one-group-out + future period         | 0.25        | 29.9%         | —               | —                 |

Note. Taiwan: full feature set F0, 2 seed(s); test set = final 20% of date-sorted transactions (n = 59,819; from 2023-04-11), spatial blocks ≈ 1 km. California: 30 held-out counties (≥ 120 block groups), blocks ≈ 10 km (0.1°). Leave-one-group-out rows are pooled over all held-out units (Taiwan: test-set transactions). Unit means: Taiwan R² = −0.53, MAPE = 35.3% (full period); California R² = −0.69, MAPE = 32.6%. Unit medians of LOGO R²: Taiwan 0.018, California −0.15. Failing units: Taiwan 12/26, California 17/30.
