# GTMBA-ML: Gap-Filled Daily Downwelling Radiation Across the Global Tropical Moored Buoy Array (2000–2023)

Continuous, quality-flagged daily **downwelling shortwave radiation (SWR)** and **downwelling longwave radiation (LWR)** datasets across **86 tropical moored buoy stations** of the Global Tropical Moored Buoy Array (**GTMBA**: PIRATA, RAMA, and TAO/TRITON), reconstructed using collocated NASA **CERES** (`1° × 1°`) satellite proxies and leak-free machine learning (ML).

- **Direct data download:** [`GTMBA_Gapfilled_Dataset/data/`](GTMBA_Gapfilled_Dataset/data/)
- **Temporal span:** Each mooring runs continuously day-by-day from its first deployment date through **`2023-06-30`** (`0` skipped calendar dates, `0` NaNs in `GAPFILLED`, `0` pre-deployment padding)
- **Completeness:** **74.08% → 100.00%** for LWR (`84,884` station-days across `32` moorings) and **78.85% → 100.00%** for SWR (`373,763` station-days across `86` moorings)

---

## Quick Start (Python)

```python
import pandas as pd

# Load global or a single station (e.g., PIRATA 12°N, 23°W)
url = "https://raw.githubusercontent.com/VRThallam/GTMBA-ML/main/GTMBA_Gapfilled_Dataset/data/stations/LWR/PIRATA/LWR_12N_23W.csv"
df = pd.read_csv(url, parse_dates=["DATE"])

# Original observations only (FLAG == 0) vs ML-imputed days (FLAG == 1)
obs_only = df[df["FLAG"] == 0]
imputed = df[df["FLAG"] == 1]

# Continuous gap-filled series (GTMBA where observed, ML where missing)
series = df.set_index("DATE")["GAPFILLED"]
```

---

## Best Models & Validation Summary (Untouched Jan 2022–Jun 2023 Test Set)

All models were trained strictly on **`2000–2021`** (`n = 58,963` LWR; `n = 284,985` SWR) with **0 overlapping keys** and evaluated once on untouched **`January 2022–June 2023`** (`n = 3,923` LWR; `n = 9,745` SWR). All 3-fold out-of-fold (OOF) stacking meta-learners and scalers were fit strictly inside `2000–2021`.

| Band | Selected Model | Predictors (`+CAF`) | Bias (W m⁻²) | MAE (W m⁻²) | RMSE (W m⁻²) | *R*² | CERES Baseline RMSE / *R*² |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **LWR** | **`EML`** (3-fold OOF non-negative Ridge blend of `KNN`, `RFR`, `ExtraTrees`, `HistGBR`, `XGBoost`, `LightGBM`) | `YEAR, MON, LAT, LON, CAFC, CAFM, CAFD, LWC, LWM, LWD` | **-0.06** | **5.79** | **8.54** | **0.760** | 11.25 / 0.583 |
| **SWR** | **`HistGBR`** (`HistGradientBoostingRegressor`) | `YEAR, MON, LAT, LON, CAFC, CAFM, CAFD, SWC, SWM, SWD` | **-3.18** | **17.03** | **23.22** | **0.833** | 25.42 / 0.800 |

- **Key scientific findings:**
  - Global **LWR** RMSE drops **24.1%** (unfiltered) and up to **38.7%** (`6.90 W m⁻²`, *R*² = `0.839`, XGBoost `+CAF`) after dynamic `station mean + 2 SD` outlier filtering.
  - Global **SWR** RMSE drops **8.7%** relative to raw CERES, with minimal difference between filtered and unfiltered training (`≤ 0.38 W m⁻²`).
  - Including day-of-month (`DAY`), CERES surface albedo, or target-derived daily buoy climatology yielded no out-of-time improvement and was excluded from the final production models.
  - Final production `EML` OOF weights fitted on all observed `2000–2023` LWR records: `LightGBM: 0.5813`, `XGBoost: 0.1712`, `KNN: 0.1574`, `ExtraTrees: 0.1123`.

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

Non-overlapping basin definitions by longitude (`0–360°E`): **RAMA** (`40°E–115°E`), **TRITON** (`120°E–270°E`), **PIRATA** (Atlantic longitudes).

---

## Column Dictionary (All CSV Files)

| Column | Type | Units | Description |
| :--- | :--- | :--- | :--- |
| `DATE` | string | `YYYY-MM-DD` | Calendar timestamp |
| `DAY`, `MONTH`, `YEAR` | int | — | Calendar day, month, and year |
| `LAT`, `LON` | float | °N, °E (0–360) | Mooring coordinates |
| `BASIN` | string | — | `PIRATA`, `RAMA`, or `TRITON` |
| `SATELLITE` | float | W m⁻² | Original daily CERES downwelling flux (`LWD` or `SWD`) |
| `GTMBA` | float | W m⁻² | Original in situ GTMBA buoy flux (`LWO` or `SWO`; blank/NaN where missing) |
| `ML` | float | W m⁻² | Continuous ML prediction for every station-day |
| `GAPFILLED` | float | W m⁻² | Final gap-filled flux (**exact `GTMBA` where observed; `ML` where missing**) |
| `FLAG` | int | — | **`0`** = Original GTMBA observation, **`1`** = ML gap-filled from CERES proxy |

---

## Repository Structure

```text
GTMBA-ML/
├── README.md                              # Overview, quick start, and data guide (this file)
├── GTMBA_Gapfilled_Dataset/               # Final leak-free gap-filled product (2000–2023)
│   ├── README.md                          # Dataset-specific documentation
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

Station filenames use geographic hemisphere labels: `N`/`S` latitude and `E`/`W` longitude (e.g., `LWR_12N_23W.csv`, `SWR_0N_156E.csv`, `LWR_8S_67E.csv`).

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
- **Manuscript & dataset citation:** Venugopal Thandlam, Venkatramana Kaagita, Teena Davis, Hasibur Rahaman, and Anna Rutgersson — *Multi-scale machine learning imputation of daily downwelling shortwave and longwave radiation across the Global Tropical Moored Buoy Array using CERES satellite observations* (manuscript DOI to be added upon publication).
