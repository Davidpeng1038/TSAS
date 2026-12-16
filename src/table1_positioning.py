"""Table 1 (Section 3.9): positioning of DMVA relative to AOA and NNDM/kNNDM.

Conceptual rows are fixed text from the paper; the AUROC row is filled from this run's
engine results when available (AOA from Taiwan/California/state panels, kNNDM from
California, probe from all cases).
"""
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import common as C  # noqa: E402


def _rng(vals):
    v = [x for x in vals if x is not None and not np.isnan(x)]
    return f"{min(v):.2f}–{max(v):.2f}" if v else None


def main():
    aoa, probe, knn = [], [], None
    tw = C.CACHE / "tw_engine.pkl"
    if tw.exists():
        s = pickle.load(open(tw, "rb"))["stations"]
        aoa.append(C.auroc(s["fail"], 1 - s["aoa"]))
        probe.append(C.auroc(s["fail"], s["probe_bias"].abs()))
    ca = C.CACHE / "ca_engine.pkl"
    if ca.exists():
        r = pickle.load(open(ca, "rb"))
        s = r["stations"]
        aoa.append(C.auroc(s["fail"], 1 - s["aoa"]))
        for k in (10, 30):
            for dr in (0, 1):
                probe.append(C.auroc(s["fail"], s[f"probe_bias_k{k}_d{dr}"].abs()))
        knn = r["knndm"]["auroc"]
    sp = C.CACHE / "panel_results.pkl"
    if sp.exists():
        for res in pickle.load(open(sp, "rb")).values():
            aoa.append(res["auroc_aoa"])
            probe.append(res["auroc_probe"])
    aoa_txt = _rng(aoa) or "0.52–0.70"
    probe_txt = "Probe: " + (_rng(probe) or "0.81–1.00")
    knn_txt = f"kNNDM: {knn:.2f} (California)" if knn is not None else "kNNDM: 0.52 (California)"

    rows = [
        ["Question answered", "Is a prediction location inside the training predictor space?",
         "What map accuracy is expected at the prediction distances?",
         "Should unit h be released, observed or calibrated?"],
        ["Assessment unit", "Prediction location", "Prediction location, via nearest-neighbour distances",
         "Deployment unit (station area, county, state)"],
        ["Labels needed from the target", "None", "None", "k probe labels + m validation labels"],
        ["Shift addressed", "Covariate shift in P(x)", "Distance mismatch between CV and prediction",
         "Level shift in P(y|x); covariate flag (B2); structural shift (B7)"],
        ["Unit-level failure detection in this study (AUROC)", aoa_txt, knn_txt, probe_txt],
        ["Learner fits", "0 beyond the model", "K (kNNDM); n (NNDM)",
         "(1 + |M_r|)G + 1 in Phase A; 0 or 1 per unit"],
    ]
    df = pd.DataFrame(rows, columns=["Criterion", "AOA [41]", "NNDM / kNNDM [35, 44]", "DMVA (this study)"])
    C.save_table(df, "Table1_positioning",
                 "Table 1. Positioning of DMVA relative to the area of applicability and distance-matched cross-validation.",
                 "AUROC row computed in this run (range over Taiwan, California and the state panels); "
                 "falls back to the published values if an engine has not been run.")


if __name__ == "__main__":
    main()
