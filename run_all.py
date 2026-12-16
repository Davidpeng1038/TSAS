"""Reproduce the figures and tables of
"DMVA: A Spatial Algorithm for Auditing Geographic Transferability in GeoAI Deployment".

    python run_all.py            # full run (about 1.5-2 h on 2 cores)
    python run_all.py --quick    # smaller grid, one seed (about 30-40 min)
    python run_all.py --only T3  # one output (Fig1 Fig2 T1 T2 T3 T4 T5 Fig3 T8)
    python run_all.py --fresh    # ignore cached learner fits in output/cache

Inputs:  data/*.csv (+ data/california_counties.geojson)
Outputs: output/figures/*.png|pdf, output/tables/*.csv|md, output/cache/ (intermediate fits)

Order follows the paper:
  3.2 Figure 1 | 3.8 Figure 2 | 3.9 Table 1 | 4.1 Table 2 | 4.5 Table 3 | 4.7 Table 4 |
  4.8 Table 5 | 4.9 Figure 3, Table 6, Table 7 | 5 Table 8
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--fresh", action="store_true")
ap.add_argument("--only", nargs="*")
ap.add_argument("--jobs", type=int, default=2, help="threads per learner fit")
args, _ = ap.parse_known_args()
os.environ["DMVA_QUICK"] = "1" if args.quick else "0"
os.environ["DMVA_NJOBS"] = str(args.jobs)
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))   # see src/common.py
if args.fresh and (ROOT / "output" / "cache").exists():
    shutil.rmtree(ROOT / "output" / "cache")

import common as C  # noqa: E402  (reads the environment above)

STEPS = [
    ("Fig1", "3.2  Limits of Label-Free Diagnostics -> Figure 1", "fig1_taxonomy"),
    ("Fig2", "3.8  System Architecture and Computational Complexity -> Figure 2", "fig2_architecture"),
    ("T1", "3.9  How DMVA Differs from AOA and NNDM/kNNDM -> Table 1", "table1_positioning"),
    ("T2", "4.1  Validation Design -> Table 2", "table2_validation"),
    ("T3", "4.5  Few-Shot Calibration and Competing Methods -> Table 3", "table3_calibration"),
    ("T4", "4.7  Summary of Robustness Analyses -> Table 4", "table4_robustness"),
    ("T5", "4.8  Non-Housing Tasks: US State Panels -> Table 5", "table5_state_panels"),
    ("Fig3", "4.9  Computational Efficiency -> Figure 3, Table 6, Table 7", "fig3_table6_table7"),
    ("T8", "5.   Discussion -> Table 8", "table8_instantiation"),
]


def main():
    t0 = time.time()
    print(f"DMVA reproduction  ({'quick' if C.QUICK else 'full'} mode, {C.N_JOBS} threads per fit)")
    print("\n[0] Data preparation")
    C.prepare_taiwan(force=args.fresh)
    C.prepare_california(force=args.fresh)
    need_engines = not args.only or any(k in args.only for k in ("T1", "T2", "T3", "T4"))
    if need_engines:
        import engine_california
        import engine_taiwan
        print("\n[0] Shared learner fits (cached in output/cache)")
        engine_taiwan.run()
        engine_california.run()
    if not args.only or "T1" in args.only:
        # Table 1's AUROC row also uses the state panels; compute them first if needed.
        if not (C.CACHE / "panel_results.pkl").exists():
            import table5_state_panels
            print("\n[0] State panels (needed for Table 1)")
            table5_state_panels.main()
    for i, (key, title, mod) in enumerate(STEPS, 1):
        if args.only and key not in args.only:
            continue
        print(f"\n[{i}] {title}")
        s = time.time()
        __import__(mod).main()
        print(f"    done in {time.time() - s:.0f}s")
    print(f"\nAll done in {(time.time() - t0) / 60:.1f} min. Results in {ROOT / 'output'}")


if __name__ == "__main__":
    main()
