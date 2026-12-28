# Gap-Filled Daily GTMBA Downwelling Radiation Dataset (2000–2023)

Continuous daily surface downwelling shortwave radiation (**SWR**) and longwave radiation (**LWR**) records across **86 moorings** of the Global Tropical Moored Buoy Array (**GTMBA**: PIRATA, RAMA, and TAO/TRITON), gap-filled using collocated NASA CERES satellite predictors (`1° × 1°`) and the top-performing leak-free machine learning models from our benchmark.

## Models Used (Strict Out-of-Time Jan 2022–Jun 2023 Validation)

| Band | Best Model | Predictors (`+CAF`) | RMSE (W m⁻²) | *R*² | Bias (W m⁻²) | CERES Baseline RMSE / *R*² |
| :--- | :--- | :--- | ---: | ---: | ---: | :---: |
| **LWR** | **`EML`** (3-fold OOF non-negative Ridge blend of `KNN`, `RFR`, `ExtraTrees`, `HistGBR`, `XGBoost`, `LightGBM`) | `YEAR, MON, LAT, LON, CAFC, CAFM, CAFD, LWC, LWM, LWD` | **8.54** | **0.760** | **-0.06** | 11.25 / 0.583 |
| **SWR** | **`HistGBR`** (`HistGradientBoostingRegressor`) | `YEAR, MON, LAT, LON, CAFC, CAFM, CAFD, SWC, SWM, SWD` | **23.22** | **0.833** | **-3.18** | 25.42 / 0.800 |

`EML` out-of-fold weights fitted on all observed 2000–2023 LWR data: `LightGBM: 0.5813`, `XGBoost: 0.1712`, `KNN: 0.1574`, `ExtraTrees: 0.1123`.

## Gap-Filling Coverage Summary

| Band | Basin | Date Range | Total Rows | Observed (`Flag=0`) | Gap-Filled (`Flag=1`) | Before (%) | After (%) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **LWR** | Global | 2000-04-24 to 2023-06-30 | 84,884 | 62,886 | 21,998 | 74.08% | **100.00%** |
| **LWR** | PIRATA | 2006-06-10 to 2023-06-30 | 31,142 | 25,463 | 5,679 | 81.76% | **100.00%** |
| **LWR** | RAMA | 2004-10-23 to 2023-06-30 | 18,101 | 12,054 | 6,047 | 66.59% | **100.00%** |
| **LWR** | TRITON | 2000-04-24 to 2023-06-30 | 35,641 | 25,369 | 10,272 | 71.18% | **100.00%** |
| **SWR** | Global | 2000-03-01 to 2023-06-30 | 373,763 | 294,730 | 79,033 | 78.85% | **100.00%** |
| **SWR** | PIRATA | 2000-03-01 to 2023-06-30 | 129,668 | 109,885 | 19,783 | 84.74% | **100.00%** |
| **SWR** | RAMA | 2001-10-27 to 2023-06-30 | 98,796 | 71,188 | 27,608 | 72.06% | **100.00%** |
| **SWR** | TRITON | 2000-03-01 to 2023-06-30 | 145,299 | 113,657 | 31,642 | 78.22% | **100.00%** |

## Folder Structure

```text
GTMBA_Gapfilled_Dataset/
├── README.md
├── generate_gapfilled_dataset.py
├── metadata/
│   └── gapfilling_summary.csv
└── data/
    ├── global/
    │   ├── GTMBA_LWR_gapfilled_global_2000_2023.csv
    │   └── GTMBA_SWR_gapfilled_global_2000_2023.csv
    ├── regional/
    │   ├── GTMBA_LWR_gapfilled_PIRATA_2000_2023.csv
    │   ├── GTMBA_LWR_gapfilled_RAMA_2000_2023.csv
    │   ├── GTMBA_LWR_gapfilled_TRITON_2000_2023.csv
    │   ├── GTMBA_SWR_gapfilled_PIRATA_2000_2023.csv
    │   ├── GTMBA_SWR_gapfilled_RAMA_2000_2023.csv
    │   └── GTMBA_SWR_gapfilled_TRITON_2000_2023.csv
    └── stations/
        ├── LWR/
        │   ├── PIRATA/  # 7 files
        │   ├── RAMA/    # 6 files
        │   └── TRITON/  # 19 files
        └── SWR/
            ├── PIRATA/  # 20 files
            ├── RAMA/    # 29 files
            └── TRITON/  # 37 files
```

## Column Dictionary

| Column | Description |
| :--- | :--- |
| `DATE` | Calendar timestamp (`YYYY-MM-DD`) |
| `DAY`, `MONTH`, `YEAR` | Day, month, and year |
| `LAT`, `LON` | Mooring latitude (°N) and longitude (0–360°E) |
| `BASIN` | Non-overlapping GTMBA network (`PIRATA`, `RAMA`, `TRITON`) |
| `SATELLITE` | Original daily CERES downwelling radiation (`LWD` / `SWD`, W m⁻²) |
| `GTMBA` | Original in situ GTMBA buoy observation (`LWO` / `SWO`, W m⁻²; NaN where missing) |
| `ML` | Continuous ML prediction for every station-day (`EML +CAF` for LWR; `HistGBR +CAF` for SWR; W m⁻²) |
| `GAPFILLED` | Final continuous series (exact `GTMBA` where observed; `ML` where `GTMBA` is missing; W m⁻²) |
| `FLAG` | Quality flag: `0` = Original GTMBA observation, `1` = ML gap-filled |

## Reproducing

Run inside the `ML` conda environment (`xgboost`, `lightgbm`, `scikit-learn`, `pandas`, `numpy`):

```bash
python generate_gapfilled_dataset.py
```

## Citation

Please cite the accompanying manuscript (DOI/link to be added upon publication) along with the primary GTMBA (NOAA/PMEL, JAMSTEC, IRD, Météo-France, INCOIS) and NASA CERES data providers.
