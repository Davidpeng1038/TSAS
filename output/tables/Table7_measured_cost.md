**Table 7. Measured cost of validation procedures: wall-clock seconds (learner fits in parentheses) and peak resident memory.**

| Learner               |       n |   G | Random 5-fold   | Spatial-block 5-fold   | LOGO       | DMVA Phase A   | DMVA Phase B (per unit)   | Peak RSS (MB)   |
|:----------------------|--------:|----:|:----------------|:-----------------------|:-----------|:---------------|:--------------------------|:----------------|
| LightGBM              |  10,000 |  26 | 2.7 (5)         | 2.4 (5)                | 7.9 (26)   | 18.1 (53)      | 0.25 (1)                  | 159–168         |
| LightGBM              |  30,000 |  26 | 2.6 (5)         | 2.7 (5)                | 12.8 (26)  | 25.6 (53)      | 0.44 (1)                  | 164–178         |
| LightGBM              | 100,000 |  26 | 5.5 (5)         | 5.9 (5)                | 25.9 (26)  | 55.8 (53)      | 0.99 (1)                  | 193–212         |
| LightGBM              | 300,000 |  26 | 13.1 (5)        | 12.2 (5)               | 65.4 (26)  | 170.2 (53)     | 2.46 (1)                  | 256–304         |
| LightGBM              | 100,000 |  10 | 5.7 (5)         | 5.7 (5)                | 10.9 (10)  | 25.3 (21)      | 1.05 (1)                  | 192–208         |
| LightGBM              | 100,000 |  50 | 6.2 (5)         | 6.2 (5)                | 50.5 (50)  | 117.8 (101)    | 1.04 (1)                  | 192–213         |
| LightGBM              | 100,000 | 100 | 5.4 (5)         | 5.2 (5)                | 92.2 (100) | 220.7 (201)    | 0.87 (1)                  | 192–214         |
| Random forest         |  30,000 |  26 | 43.7 (5)        | 44.2 (5)               | 298.5 (26) | 597.6 (53)     | 11.61 (1)                 | 340–592         |
| LightGBM, Taiwan data | 299,093 |  26 | 12.2 (5)        | 13.9 (5)               | 67.8 (26)  | 230.8 (53)     | 2.22 (1)                  | 336–359         |

Note. Synthetic grouped data from Eq. (3) (10 features, Friedman #1 mechanism, group intercepts σ_α = 1.3 SD(f), Dirichlet group sizes); LightGBM with 300 trees and 31 leaves; random forest with 200 trees, minimum leaf size 5, half of the features per split. DMVA Phase A = LOGO, error decomposition, AOA (k-d tree, 5,000 reference points), three calibration methods (level shift, EB shrinkage, weighted retraining), probe design and the final model. Phase B = gate, weighted retraining and validation for one unseen unit. Peak RSS = range across the five procedures (fresh process each). Taiwan row: F0; LOGO full period, Phase A with LOGO + future, Phase B deploys Yilan with the rule frozen on the other 25 areas. One run per cell on 2 CPU cores.
