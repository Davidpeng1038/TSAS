**Table 1. Positioning of DMVA relative to the area of applicability and distance-matched cross-validation.**

| Criterion                                          | AOA [41]                                                      | NNDM / kNNDM [35, 44]                                      | DMVA (this study)                                                 |
|:---------------------------------------------------|:--------------------------------------------------------------|:-----------------------------------------------------------|:------------------------------------------------------------------|
| Question answered                                  | Is a prediction location inside the training predictor space? | What map accuracy is expected at the prediction distances? | Should unit h be released, observed or calibrated?                |
| Assessment unit                                    | Prediction location                                           | Prediction location, via nearest-neighbour distances       | Deployment unit (station area, county, state)                     |
| Labels needed from the target                      | None                                                          | None                                                       | k probe labels + m validation labels                              |
| Shift addressed                                    | Covariate shift in P(x)                                       | Distance mismatch between CV and prediction                | Level shift in P(y|x); covariate flag (B2); structural shift (B7) |
| Unit-level failure detection in this study (AUROC) | 0.23–0.71                                                     | kNNDM: 0.37 (California)                                   | Probe: 0.84–0.98                                                  |
| Learner fits                                       | 0 beyond the model                                            | K (kNNDM); n (NNDM)                                        | (1 + |M_r|)G + 1 in Phase A; 0 or 1 per unit                      |

Note. AUROC row computed in this run (range over Taiwan, California and the state panels); falls back to the published values if an engine has not been run.
