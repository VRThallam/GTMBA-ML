# GTMBA-ML: Gap-Filled Daily Downwelling Radiation Across the Global Tropical Moored Buoy Array (2000–2023)

[![Data: 2000-2023](https://img.shields.io/badge/Coverage-2000--2023-1f5a8a)]()
[![Completeness: 100%](https://img.shields.io/badge/Completeness-100%25-2e7d32)]()
[![Moorings: 86 SWR / 32 LWR](https://img.shields.io/badge/Moorings-86%20SWR%20%7C%2032%20LWR-2a7b6f)]()

Continuous, quality-flagged daily **downwelling shortwave radiation (SWR)** and **downwelling longwave radiation (LWR)** records across **86 tropical moored buoy stations** of the Global Tropical Moored Buoy Array (**GTMBA**: PIRATA, RAMA, and TAO/TRITON), reconstructed using collocated NASA **CERES** (`1° × 1°`) satellite proxies and leak-free machine learning (ML).

**Jump to:** [Workflow](#workflow) · [Stations & Gaps](#stations--data-availability) · [Quick Start](#quick-start-python) · [Model Performance](#model-performance-jan-2022jun-2023) · [Example Moorings](#example-station-reconstructions) · [Coverage Table](#dataset-coverage-summary) · [Column Dictionary](#column-dictionary-all-csv-files) · [Repo Structure](#repository-structure) · [Citation](#data-sources--citation)

---

## Workflow

![Multi-scale ML gap-filling workflow infographic](docs/figures/workflow_infographic.png)

*End-to-end leak-free pipeline: GTMBA buoy collation, NASA CERES `1° × 1°` multi-scale predictors (daily, monthly, and monthly climatology), strict chronological splitting (`2000–2021` train / untouched `Jan 2022–Jun 2023` test), 11-model benchmarking, and continuous daily reconstruction.*

---

## Stations & Data Availability

![GTMBA data availability and geographical mooring map](docs/figures/stations_and_availability.png)

*Data completeness during `2000–2023` before gap-filling for **(a)** LWR (`32` moorings, `84,884` station-days) and **(b)** SWR (`86` moorings, `373,763` station-days), alongside **(c)** the geographic distribution of all 86 non-overlapping GTMBA moorings across PIRATA (20), RAMA (29), and TAO/TRITON (37). After gap-filling, completeness reaches **100.00%** with `0` skipped calendar dates and `0` NaNs between each mooring's first and last deployment date.*

---

## Quick Start (Python)

Load either the combined global file or any single mooring directly from GitHub:

```python
import pandas as pd

# Example: PIRATA mooring at 12°N, 23°W (LWR)
url = "https://raw.githubusercontent.com/VRThallam/GTMBA-ML/main/GTMBA_Gapfilled_Dataset/data/stations/LWR/PIRATA/LWR_12N_23W.csv"
df = pd.read_csv(url, parse_dates=["DATE"])

# Filter by quality flag
obs_only = df[df["FLAG"] == 0]   # Original GTMBA in situ observations
imputed  = df[df["FLAG"] == 1]   # ML gap-filled days from CERES proxy

# Ready-to-use continuous daily time series
lw_continuous = df.set_index("DATE")["GAPFILLED"]
```

For bulk downloads, browse [`GTMBA_Gapfilled_Dataset/data/`](GTMBA_Gapfilled_Dataset/data/).

---

## Model Performance (Jan 2022–Jun 2023)

All models were trained strictly on **`2000–2021`** (`n = 58,963` LWR; `n = 284,985` SWR) with **0 overlapping keys** and evaluated once on untouched **`January 2022–June 2023`** (`n = 3,923` LWR; `n = 9,745` SWR). All 3-fold out-of-fold (OOF) stacking meta-learners and scalers were fit strictly inside `2000–2021`.

| Band | Selected Production Model | Predictors (`+CAF`) | Bias (W m⁻²) | MAE (W m⁻²) | RMSE (W m⁻²) | *R*² | CERES Baseline RMSE / *R*² |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **LWR** | **`EML`** (3-fold OOF non-negative Ridge blend of `KNN`, `RFR`, `ExtraTrees`, `HistGBR`, `XGBoost`, `LightGBM`) | `YEAR, MON, LAT, LON, CAFC, CAFM, CAFD, LWC, LWM, LWD` | **-0.06** | **5.79** | **8.54** | **0.760** | 11.25 / 0.583 |
| **SWR** | **`HistGBR`** (`HistGradientBoostingRegressor`) | `YEAR, MON, LAT, LON, CAFC, CAFM, CAFD, SWC, SWM, SWD` | **-3.18** | **17.03** | **23.22** | **0.833** | 25.42 / 0.800 |

![Global 11-model benchmark heatmaps](docs/figures/global_benchmark_heatmaps.png)

*Unified out-of-time (`Jan 2022–Jun 2023`) comparison of **R²** (top) and **RMSE** (bottom) across all 11 models with (`+CAF`) and without (`-CAF`) cloud area fraction.*

![Global vs regional and CAF comparison](docs/figures/global_vs_regional_caf.png)

*Direct comparison across **SW vs. LW**, **`+CAF` vs. `-CAF`**, and **Global vs. Regional** models relative to raw CERES in PIRATA, RAMA, and TRITON.*

### Key Takeaways
- **LWR:** Global `EML (+CAF)` cuts RMSE by **24.1%** (and dynamic `mean + 2 SD` outlier filtering drops XGBoost `+CAF` further to **`6.90 W m⁻²`, *R*² = `0.839`**).
- **SWR:** Global `HistGBR (+CAF)` cuts RMSE by **8.7%**, with minimal sensitivity to filtering (`≤ 0.38 W m⁻²`).
- **Feature screening:** Day-of-month (`DAY`), CERES surface albedo, and target-derived daily GTMBA buoy climatology did not improve out-of-time skill and were excluded from the final production models.
- **Production `EML` OOF weights (LWR, fitted on 2000–2023 observed data):** `LightGBM: 0.5813`, `XGBoost: 0.1712`, `KNN: 0.1574`, `ExtraTrees: 0.1123`.

---

## Example Station Reconstructions

![Station-level reconstructions comparing In-situ, CERES, Global Stack, and Regional HistGBR](docs/figures/station_examples.png)

*Daily `2022–2023` comparisons at the best-sampled mooring in each basin. At **PIRATA 12°N, 23°W** (`n = 545`), ML strongly corrects Saharan-dust-era satellite offsets — lowering LWR RMSE from `21.2` (CERES) to **`8.4–8.6 W m⁻²`** and SWR RMSE from `41.0` to **`26.5–26.9 W m⁻²`**.*

---

## Dataset Coverage Summary

| Band | Basin | Stations | Date Range | Total Rows | Observed (`FLAG=0`) | ML Gap-Filled (`FLAG=1`) | Before (%) | After (%) |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **LWR** | Global | 32 | 2000-04-24 to 2023-06-30 | 84,884 | 62,886 | 21,998 | 74.08% | **100.00%** |
| **LWR** | PIRATA | 7 | 2006-06-10 to 2023-06-30 | 31,142 | 25,463 | 5,679 | 81.76% | **100.00%** |
| **LWR** | RAMA | 6 | 2004-10-23 to 2023-06-30 | 18,101 | 12,054 | 6,047 | 66.59% | **100.00%** |
| **LWR** | TRITON | 19 | 2000-04-24 to 2023-06-30 | 35,641 | 25,369 | 10,272 | 71.18% | **100.00%** |
| **SWR** | Global | 86 | 2000-03-01 to 2023-06-30 | 373,763 | 294,730 | 79,033 | 78.85% | **100.00%** |
| **SWR** | PIRATA | 20 | 2000-03-01 to 2023-06-30 | 129,668 | 109,885 | 19,783 | 84.74% | **100.00%** |
| **SWR** | RAMA | 29 | 2001-10-27 to 2023-06-30 | 98,796 | 71,188 | 27,608 | 72.06% | **100.00%** |
| **SWR** | TRITON | 37 | 2000-03-01 to 2023-06-30 | 145,299 | 113,657 | 31,642 | 78.22% | **100.00%** |

Non-overlapping basin definitions (`0–360°E`): **RAMA** (`40°E–115°E`), **TRITON** (`120°E–270°E`), **PIRATA** (Atlantic longitudes).

---

## Column Dictionary (All CSV Files)

| Column | Type | Units | Description |
| :--- | :--- | :--- | :--- |
| `DATE` | string | `YYYY-MM-DD` | Calendar timestamp |
| `DAY`, `MONTH`, `YEAR` | int | — | Day, month, and year |
| `LAT`, `LON` | float | °N, °E (0–360) | Mooring coordinates |
| `BASIN` | string | — | `PIRATA`, `RAMA`, or `TRITON` |
| `SATELLITE` | float | W m⁻² | Original daily CERES downwelling flux (`LWD` or `SWD`) |
| `GTMBA` | float | W m⁻² | Original in situ GTMBA buoy flux (`LWO` or `SWO`; blank/NaN where missing) |
| `ML` | float | W m⁻² | Continuous ML prediction for every station-day |
| `GAPFILLED` | float | W m⁻² | Final continuous flux (**exact `GTMBA` where observed; `ML` where missing**) |
| `FLAG` | int | — | **`0`** = Original GTMBA observation, **`1`** = ML gap-filled from CERES proxy |

---

## Repository Structure

```text
GTMBA-ML/
├── README.md                              # Data portal & visual guide (this page)
├── docs/figures/                          # Figures displayed on the landing page
├── GTMBA_Gapfilled_Dataset/               # Final leak-free gap-filled product (2000–2023)
│   ├── README.md                          # Dataset-specific notes
│   ├── generate_gapfilled_dataset.py      # Reproducible generation script
│   ├── metadata/
│   │   └── gapfilling_summary.csv         # Per-band & per-basin completeness table
│   └── data/
│       ├── global/                        # Combined global LWR (5.2 MB) & SWR (23.8 MB)
│       ├── regional/                      # Basin-merged PIRATA, RAMA & TRITON CSVs
│       └── stations/
│           ├── LWR/{PIRATA,RAMA,TRITON}/  # 32 individual files (e.g., LWR_12N_23W.csv)
│           └── SWR/{PIRATA,RAMA,TRITON}/  # 86 individual files (e.g., SWR_0N_156E.csv)
└── *.py / *.ipynb / *.c                   # Earlier exploratory model scripts
```

Station filenames use geographic hemisphere notation (`N`/`S` latitude, `E`/`W` longitude), e.g., `LWR_12N_23W.csv`, `SWR_0N_156E.csv`, `LWR_8S_67E.csv`.

---

## Reproducing the Dataset

Requires Python 3.10+ with `numpy`, `pandas`, `scikit-learn`, `xgboost`, and `lightgbm`:

```bash
cd GTMBA_Gapfilled_Dataset
python generate_gapfilled_dataset.py
```

---

## Data Sources & Citation

- **GTMBA buoy observations:** NOAA/PMEL, JAMSTEC, IRD, Météo-France, and INCOIS (TAO/TRITON, PIRATA, and RAMA arrays).
- **CERES satellite radiation & cloud area fraction:** NASA Langley Research Center Atmospheric Science Data Center (ASDC).
- **Citation:** Venugopal Thandlam, Venkatramana Kaagita, Teena Davis, Hasibur Rahaman, and Anna Rutgersson — *Multi-scale machine learning imputation of daily downwelling shortwave and longwave radiation across the Global Tropical Moored Buoy Array using CERES satellite observations* (manuscript DOI to be added upon publication).
