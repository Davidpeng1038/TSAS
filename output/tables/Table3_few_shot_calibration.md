**Table 3. Few-shot local calibration under leave-one-station-area-out + future holdout (Taiwan; MAPE / R², macro-average across 26 station areas).**

| Method                       | k = 0        | k = 10       | k = 30       | k = 100      | k = 300      |
|:-----------------------------|:-------------|:-------------|:-------------|:-------------|:-------------|
| Level shift                  | 31.9 / −0.77 | 21.8 / 0.08  | 21.2 / 0.12  | 21.1 / 0.11  | 20.6 / 0.17  |
| EB shrinkage                 | 31.9 / −0.77 | 21.3 / 0.12  | 21.0 / 0.13  | 21.0 / 0.12  | 20.6 / 0.18  |
| Weighted retraining (w = 10) | 31.9 / −0.77 | 21.2 / 0.11  | 19.6 / 0.22  | 18.7 / 0.24  | 18.1 / 0.27  |
| GPBoost (untuned)^a          | 54.7 / −3.89 | 34.4 / −1.38 | 31.3 / −0.80 | 30.1 / −0.70 | 32.5 / −1.32 |
| F3 multiplicative correction | 37.8 / −1.60 | 20.1 / 0.14  | 20.0 / 0.10  | 20.0 / 0.10  | 19.8 / 0.15  |
| Local mean                   | 44.1 / −1.68 | 27.3 / −0.28 | 27.0 / −0.29 | 26.9 / −0.26 | 27.2 / −0.31 |

Note. Models trained on the other 25 station areas' pre-split transactions (before 2023-04-11), calibrated with the k most recent pre-split local transactions (stations with fewer pre-split transactions use all of them; Keelung has 227) and evaluated on all post-split local transactions. Oracle level correction: 20.6 / 0.32. Local mean at k = 0: mean unit price of the training station areas. Weighted retraining at k = 30 lowers macro MAPE by 12.3 pp [8.1, 17.0] (station-level bootstrap, 10,000 resamples); MAPE of the 12 failing station areas: 27.5%–73.9% → 11.7%–30.5%. ^a GPBoost reuses the LightGBM hyperparameters with a standardized target and the station as random intercept.
