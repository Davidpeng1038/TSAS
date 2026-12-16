"""Table 2 (Section 4.1): LightGBM under validation designs that do and do not match the
deployment unit (Taiwan and California)."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import common as C  # noqa: E402
import engine_california  # noqa: E402
import engine_taiwan  # noqa: E402

ORDER = ["Random five-fold", "Location-grouped five-fold", "Spatial-block five-fold",
         "Temporal holdout (final 20%)", "Rolling origin (2018–2026)", "Leave-one-city-out",
         "Leave-one-group-out (station area / county)", "Leave-one-group-out + future period"]
PAPER = {  # published values, for the comparison file
    "Random five-fold": (0.87, 0.137, 0.78, 0.182), "Location-grouped five-fold": (0.86, 0.145, None, None),
    "Spatial-block five-fold": (0.81, 0.166, 0.75, 0.197), "Temporal holdout (final 20%)": (0.80, 0.170, None, None),
    "Rolling origin (2018–2026)": (0.84, 0.152, None, None), "Leave-one-city-out": (-0.25, 0.301, None, None),
    "Leave-one-group-out (station area / county)": (0.35, 0.281, -0.38, 0.393),
    "Leave-one-group-out + future period": (0.23, 0.302, None, None)}


def main():
    tw = engine_taiwan.run()
    ca = engine_california.run()
    y, test = tw["y"], tw["test"]
    rows, cmp_rows = [], []
    for name in ORDER:
        r2s, mps = [], []
        for seed in tw["seeds"]:
            p = tw["designs"][seed][name]
            m = test & ~np.isnan(p)
            r2s.append(C.r2(y[m], p[m]))
            mps.append(C.mape(y[m], p[m]))
        tr2, tmp = np.mean(r2s), np.mean(mps)
        cr2, cmp_ = ca["designs"].get(name, (np.nan, np.nan))
        rows.append([name, C.fmt(tr2), C.fmt_pct(tmp), C.fmt(cr2), C.fmt_pct(cmp_)])
        pv = PAPER[name]
        cmp_rows.append([name, tr2, pv[0], tmp, pv[1], cr2, pv[2], cmp_, pv[3]])
    df = pd.DataFrame(rows, columns=["Validation design", "Taiwan R²", "Taiwan MAPE", "California R²", "California MAPE"])

    st, cs = tw["stations"], ca["stations"]
    note = (f"Taiwan: full feature set F0, {len(tw['seeds'])} seed(s); test set = final 20% of date-sorted "
            f"transactions (n = {int(test.sum()):,}; from {C.SPLIT_DATE.date()}), spatial blocks ≈ 1 km. "
            f"California: {len(ca['counties'])} held-out counties (≥ 120 block groups), blocks ≈ 10 km (0.1°). "
            f"Leave-one-group-out rows are pooled over all held-out units (Taiwan: test-set transactions). "
            f"Unit means: Taiwan R² = {C.fmt(st['R2'].mean())}, MAPE = {C.fmt_pct(st['MAPE'].mean())} "
            f"(full period); California R² = {C.fmt(cs['R2'].mean())}, MAPE = {C.fmt_pct(cs['MAPE'].mean())}. "
            f"Unit medians of LOGO R²: Taiwan {C.fmt(st['R2'].median(), 3)}, California {C.fmt(cs['R2'].median())}. "
            f"Failing units: Taiwan {int(st['fail'].sum())}/{len(st)}, California {int(cs['fail'].sum())}/{len(cs)}.")
    C.save_table(df, "Table2_validation_designs",
                 "Table 2. Performance of LightGBM under validation designs that do and do not match the deployment unit.",
                 note)
    cmp_df = pd.DataFrame(cmp_rows, columns=["Validation design", "TW R² (run)", "TW R² (paper)", "TW MAPE (run)",
                                             "TW MAPE (paper)", "CA R² (run)", "CA R² (paper)", "CA MAPE (run)",
                                             "CA MAPE (paper)"])
    cmp_df.round(4).to_csv(C.TAB / "Table2_vs_paper.csv", index=False)
    # supporting per-unit tables (Tables S14a / S6 analogues)
    st.round(4).to_csv(C.TAB / "Table2_support_taiwan_by_station.csv")
    cs.round(4).to_csv(C.TAB / "Table2_support_california_by_county.csv")


if __name__ == "__main__":
    main()
