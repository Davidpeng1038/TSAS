**Table 6. Theoretical cost of validation procedures (histogram gradient boosting learner).**

| Procedure               | Learner fits     | Time                           | Peak memory   | Question answered                              |
|:------------------------|:-----------------|:-------------------------------|:--------------|:-----------------------------------------------|
| Random K-fold CV        | K                | O(KTnd)                        | O(nd + TL)    | Interpolation within the sampled distribution  |
| Spatial-block K-fold CV | K                | O(KTnd + n)                    | O(nd + TL)    | Interpolation beyond the autocorrelation range |
| kNNDM [35]              | K                | O(KTnd + n log n)              | O(nd + TL)    | Map accuracy matched to prediction distances   |
| NNDM [44]               | n                | O(n²Td)                        | O(nd + TL)    | Same, leave-one-out                            |
| LOGO                    | G                | O(GTnd)                        | O(nd + TL)    | Transfer to unseen units                       |
| DMVA Phase A            | (1 + |M_r|)G + 1 | O((1 + |M_r|)GTnd + Gnd log n) | O(nd + TL)    | Transfer, failure mode and frozen gate rule Θ  |
| DMVA Phase B (per unit) | 0 or 1           | O(kT log L + kd log n) + C_cal | O(nd + TL)    | Release / Observe / Calibrate for unit h       |
| Monitoring (per check)  | 0                | O(n_mon T log L)               | O(n_mon)      | Level drift and structural shift               |

Note. n = records, d = features, G = groups, K = folds, T = trees, L = leaves per tree, k = probe size, |M_r| = candidate calibration methods that refit the learner (weighted retraining, GPBoost); C_cal = O(k) for level shift and EB shrinkage, O(Tnd) for weighted retraining. AOA uses a k-d tree [4]. For a random forest replace Tnd by Tnd log n.
