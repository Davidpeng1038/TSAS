# DMVA reproduction: figures and tables

Code for the figures and tables of *DMVA: A Spatial Algorithm for Auditing Geographic Transferability in GeoAI Deployment* (ACM TSAS manuscript V2.1).

## Run

```bash
pip install numpy pandas scipy scikit-learn matplotlib lightgbm gpboost tabulate
python run_all.py            # full run, ≈ 1.5–2 h on 2 CPU cores
python run_all.py --quick    # 1 seed, smaller benchmark grid, ≈ 30–40 min
python run_all.py --only T3 T4    # selected outputs (Fig1 Fig2 T1 T2 T3 T4 T5 Fig3 T8)
python run_all.py --fresh    # discard cached fits in output/cache and recompute
```

### Windows / Spyder

- In Spyder, open `run_all.py` and press Run (F5), or use *Run > Configuration per file > Command line options* for `--quick` / `--only ...`.
  From an Anaconda Prompt: `cd <folder>` and `python run_all.py`.
- Section 4.9 runs each benchmark cell as a separate `python` process. On Windows the peak memory is read through `psutil` (included in Anaconda).
- `LOKY_MAX_CPU_COUNT` is set automatically. Without it, the scikit-learn KMeans call in the kNNDM step (Table 4) launches `wmic` to count physical cores. Newer Windows versions no longer ship `wmic`, so this prints a long, harmless `subprocess ... CreateProcess` traceback.

Run only one job at a time. LightGBM uses all cores (`--jobs`), so parallel runs slow each other down and distort the Section 4.9 timings.

## Order (as in the paper)

| Section | Output | Script |
|---|---|---|
| 3.2 Limits of Label-Free Diagnostics | Figure 1 | `src/fig1_taxonomy.py` |
| 3.8 System Architecture and Computational Complexity | Figure 2 | `src/fig2_architecture.py` |
| 3.9 DMVA vs AOA and NNDM/kNNDM | Table 1 | `src/table1_positioning.py` |
| 4.1 Validation Design | Table 2 | `src/table2_validation.py` |
| 4.5 Few-Shot Calibration and Competing Methods | Table 3 | `src/table3_calibration.py` |
| 4.7 Summary of Robustness Analyses | Table 4 | `src/table4_robustness.py` |
| 4.8 Non-Housing Tasks: US State Panels | Table 5 | `src/table5_state_panels.py` |
| 4.9 Computational Efficiency | Figure 3, Table 6, Table 7 | `src/fig3_table6_table7.py` (+ `src/bench_cell.py`) |
| 5 Discussion | Table 8 | `src/table8_instantiation.py` |

Shared code: `src/common.py` (data cleaning, learner, Eqs. 1–5, AOA, gate, calibration), `src/engine_taiwan.py` and `src/engine_california.py` (the LOGO fits that Tables 1–4 share, cached in `output/cache/`).

## data/

| File | Content |
|---|---|
| `taiwan_housing_raw.csv` | Actual-price registration transactions (raw, 303,607 rows) |
| `taiwan_housing_clean.csv` | Generated: 299,093 transactions in 26 station areas after the Section 3.7 filters |
| `taiwan_shops_density.csv` | Commercial density in 500/1000/1500 m buffers |
| `taiwan_ridership_{tra,thsr,mrt}.csv` | Monthly station ridership (not used in these outputs) |
| `california_housing.csv`, `california_counties.geojson` | 1990 block groups; county polygons (plotly/datasets, FIPS 06) |
| `california_clean.csv` | Generated: 19,448 block groups with county |
| `us_cigar.csv`, `us_produc.csv` | plm::Cigar and plm::Produc (via Rdatasets) |

Corrections made while cleaning the Taiwan file (Supplementary S2):
- In the four metro-only station areas (Fu Jen University, Daan Forest Park, Wenxin Forest Park, Central Park), the rows have an extra total-area column after `Floor` and no `Station Distance`. They are realigned and the distance is recomputed (haversine).
- Hub coordinates for Keelung, Yilan, Hualien, Taitung, Pingtung, Tainan (HSR) and Miaoli (HSR) are wrong in the raw file. They are replaced by the station locations and the distance recomputed.
- With these corrections the filters give exactly 299,093 transactions, the count in the paper.

## output/

- `figures/`: Figure1–3 as PNG (300 dpi) and PDF
- `tables/`: Table1–8 as CSV + Markdown, plus `*_support_*.csv` per-unit detail, `Table2_vs_paper.csv` and `Figure3_scaling_stats.*`
- `cache/`: intermediate fits and the benchmark log (`benchmark_results.jsonl`), so a re-run is fast. Delete it or use `--fresh` to recompute.
- `run_log.txt`: log of the last full run

## Choices not fully specified in the manuscript

- Location-grouped CV groups by rounded transaction coordinates. Spatial blocks are ≈ 1 km (Taiwan) and 0.1° (California).
- AOA uses all numeric predictors, weighted by LightGBM gain. Adversarial validation (Taiwan) uses object-level features, because station-level density alone separates every station perfectly.
- B2 flag: probe AOA share < 90 % or > 20 % of probe prices above the training 99th percentile.
- California counties: point-in-polygon on generalised county boundaries. This gives 30 counties with ≥ 120 block groups; the paper has 29.
- Probe-design k_eff (Table 4) uses an empirical within-county correlogram of relative errors.
- Synthetic benchmark data (Table 7): Friedman #1, σ_α = 1.3 SD(f), Dirichlet(2) group sizes with at least 60 records per group, groups placed in a 200 km square.
