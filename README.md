# Nigeria Weather Forecasting Model

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)
![Domain](https://img.shields.io/badge/Domain-Climate%20%26%20Weather%20Forecasting-green.svg)
![Framework](https://img.shields.io/badge/Framework-PyTorch-red.svg)
![License](https://img.shields.io/badge/License-MIT-brightgreen.svg)

An end-to-end **spatio-temporal data processing and deep learning pipeline** developed to forecast daily minimum ($T_{min}$) and maximum ($T_{max}$) temperatures across Nigeria, with a focused multi-location empirical study on **Southwest Nigeria** (Lagos, Ogun, Oyo, and Osun states).

The project combines historical climate reanalysis data from **ERA5**, topographical elevation information derived from Digital Elevation Models (**DEM**), and Recurrent Neural Networks (**LSTM**) built with **PyTorch** to evaluate time-series and geospatial weather forecasting performance.

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Key Contributions](#key-contributions)
- [Pipeline Architecture](#pipeline-architecture)
- [Repository Structure](#repository-structure)
- [Tech Stack](#tech-stack)
- [Dataset and Study Area](#dataset-and-study-area)
- [Getting Started & Installation](#getting-started--installation)
  - [Prerequisites](#prerequisites)
  - [Environment Setup](#environment-setup)
  - [CDS API Credentials Configuration](#cds-api-credentials-configuration)
- [Execution Workflow](#execution-workflow)
- [Model Architecture & Experiments](#model-architecture--experiments)
- [Model Performance & Metrics](#model-performance--metrics)
- [Key Findings](#key-findings)
- [Limitations and Future Improvements](#limitations-and-future-improvements)
- [License](#license)

---

## Project Overview

Accurate temperature forecasting is vital for agricultural planning, disaster risk reduction, energy demand forecasting, and environmental management. This repository provides a modular, reproducible workflow for processing multi-decadal reanalysis datasets and building deep learning models for local and regional temperature predictions.

### Core Objectives
1. **Automated Climate Ingestion:** Programmatically download and extract ERA5 climate variables and topographical DEM data via Copernicus CDS API.
2. **Spatio-Temporal Data Pipeline:** Clean, resample, normalize, and split 10+ years (2015–2024) of daily continuous spatial-temporal grids.
3. **Deep Learning Benchmarking:** Compare a baseline **Temperature-Only LSTM** sequence model against a **Geospatial LSTM** integrating static location metadata (latitude, longitude, elevation) and cyclical temporal features.
4. **Baseline Comparison:** Benchmark deep learning models against traditional statistical baselines, including **Persistence** ($T_{t} = T_{t-1}$) and **Day-of-Year Climatology**.

---

## Key Contributions

- **Multi-Year Data Pipeline:** Automated ingestion and merging of 10 years (3,653 days) of hourly ERA5 climate data resampled to daily aggregates across 456 active grid points.
- **Geospatial Integration:** Combined static physical properties (latitude, longitude, digital elevation model height) with temporal features.
- **Cyclical Temporal Encoding:** Engineered sine and cosine transformations of the day-of-year to capture intra-annual seasonality.
- **PyTorch Sequence Models:** Built custom LSTM architectures for single-step next-day multi-target temperature forecasting.
- **Rigorous Evaluation:** Comprehensive error analysis using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and relative Skill Score percentages against reference baselines.

---

## Pipeline Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│ 1. ERA5 & DEM DATA ACQUISITION                              │
│    Retrieves ERA5 reanalysis & Shuttle Radar Topography     │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. MULTI-YEAR DATA INTEGRATION                              │
│    Concatenates yearly NetCDF / GRIB files into single series│
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. DAILY PREPROCESSING & AGGREGATION                        │
│    Calculates daily Tmin / Tmax, unit conversion & scaling  │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. CHRONOLOGICAL DATA PARTITIONING                          │
│    Splits series sequentially into Train / Val / Test sets   │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. FEATURE ENGINEERING & SLIDING WINDOW PREPARATION         │
│    Creates sequence tensors (lookback = 7 days)             │
└──────────────────────────────┬──────────────────────────────┘
                               │
            ┌──────────────────┴──────────────────┐
            ▼                                     ▼
┌───────────────────────────────┐ ┌───────────────────────────────┐
│ BASELINE TEMPERATURE LSTM     │ │ GEOSPATIAL MULTI-INPUT LSTM   │
│ - Tmin & Tmax historical sequence│ │ - Tmin & Tmax sequence       │
│                               │ │ - Cyclical Day-of-Year (sin/cos)│
│                               │ │ - Lat, Lon & DEM Elevation   │
└───────────┬───────────────────┘ └───────────────┬───────────────┘
            └───────────────────┬─────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────┐
│ 6. EVALUATION & SKILL SCORE ANALYSIS                        │
│    Computes MAE, RMSE, Spatial Error Maps & Baselines       │
└─────────────────────────────────────────────────────────────┘
```

---

## Repository Structure

```text
.
├── Baseline_LSTM.ipynb
│   └── Implementation of the temperature-only temporal LSTM baseline.
├── Chronologically_Splitting_Data.ipynb
│   └── Time-series split strategy to avoid data leakage across train/val/test splits.
├── Combine_Yearly_Files.ipynb
│   └── Script for merging raw annual NetCDF climate files into a single unified dataset.
├── Daily_Temperature_Preprocessing.ipynb
│   └── Daily minimum/maximum extraction, missing value interpolation, and unit conversion.
├── ERA5_And_DEM_Dataset_Download.ipynb
│   └── Ingestion pipeline for downloading ERA5 reanalysis and DEM topographical data.
├── Geospatial_Model.ipynb
│   └── Architecture definition, ablation studies, and training for the Geospatial LSTM.
├── Models_Data_Preparation.ipynb
│   └── Sequence generator using sliding windows (7, 14, 30 days) and feature scaling.
├── Southwest_Nigeria_Temperature_Project_Documentation.ipynb
│   └── Complete end-to-end documentation, performance charts, and analysis summary.
└── README.md
    └── Repository architecture, instructions, and experimental findings.
```

---

## Tech Stack

| Category | Technical Tools & Frameworks |
| :--- | :--- |
| **Language** | Python 3.8+ |
| **Deep Learning** | PyTorch, TorchVision |
| **Data Ingestion** | `cdsapi`, `xarray`, `netCDF4`, `h5netcdf` |
| **Data Manipulation** | `pandas`, `numpy`, `scipy` |
| **Machine Learning & Evaluation** | `scikit-learn` |
| **Geospatial Processing** | `geopandas`, `rasterio`, `shapely`, `cartopy` |
| **Visualization** | `matplotlib`, `seaborn` |
| **Environment** | Jupyter Notebooks, Google Colab (Tesla T4 GPU) |

---

## Dataset and Study Area

Due to memory (RAM) and training time constraints in standard Google Colab environments, the primary study area focuses on **Southwest Nigeria**, capturing key urban and agricultural zones across Lagos, Ogun, Oyo, and Osun states.

### Dataset Summary

| Feature | Value / Specification |
| :--- | :--- |
| **Primary Data Source** | ERA5 Hourly Reanalysis (ECMWF) + SRTM DEM |
| **Temporal Range** | 2015 – 2024 (10 Years) |
| **Temporal Resolution** | Daily Aggregation ($T_{min}$ & $T_{max}$) |
| **Total Days** | 3,653 days |
| **Active Grid Cells** | 456 spatial grid locations |
| **Predictor Variables** | $T_{min}$, $T_{max}$, $\sin(\text{DoY})$, $\cos(\text{DoY})$, Latitude, Longitude, Elevation |
| **Target Variables** | Next-Day $T_{min}$ and $T_{max}$ ($t + 1$) |

---

## Getting Started & Installation

### Prerequisites

- **Python 3.8** or higher
- **pip** package manager
- An active account on the [Copernicus Climate Data Store (CDS)](https://cds.climate.copernicus.eu/) for downloading raw ERA5 data.

### Environment Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/fawaztanigbola/Nigeria-Weather-ForeCasting-Model.git
   cd Nigeria-Weather-ForeCasting-Model
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # On macOS/Linux
   python3 -m venv venv
   source venv/bin/activate

   # On Windows
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install the required dependencies:**
   ```bash
   pip install --upgrade pip
   pip install torch torchvision numpy pandas xarray netCDF4 cdsapi scikit-learn matplotlib seaborn geopandas rasterio
   ```

4. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook
   ```

### CDS API Credentials Configuration

To execute `ERA5_And_DEM_Dataset_Download.ipynb`, configure your Copernicus API key:

1. Register at [Copernicus CDS](https://cds.climate.copernicus.eu/).
2. Copy your User ID (`UID`) and API Key from your profile page.
3. Create a file named `.cdsapirc` in your home directory (`~/.cdsapirc` on Linux/macOS or `%USERPROFILE%\.cdsapirc` on Windows):
   ```text
   url: https://cds.climate.copernicus.eu/api/v2
   key: <YOUR-UID>:<YOUR-API-KEY>
   ```

---

## Execution Workflow

To reproduce the project workflow end-to-end, execute the notebooks in the following sequential order:

```bash
# Workflow Execution Sequence
1. ERA5_And_DEM_Dataset_Download.ipynb       # Downloads netCDF ERA5 and DEM files
2. Combine_Yearly_Files.ipynb                # Merges individual yearly netCDF datasets
3. Daily_Temperature_Preprocessing.ipynb    # Aggregates hourly data to daily Tmin/Tmax
4. Chronologically_Splitting_Data.ipynb      # Performs chronological Train/Val/Test split
5. Models_Data_Preparation.ipynb             # Normalizes data & generates sliding windows
6. Baseline_LSTM.ipynb                       # Trains temperature-only baseline model
7. Geospatial_Model.ipynb                    # Trains spatio-temporal LSTM model
8. Southwest_Nigeria_Temperature_Project_Documentation.ipynb # Generates final metrics
```

---

## Model Architecture & Experiments

### 1. Temperature-only Baseline LSTM
- **Inputs:** Historical sequence of previous 7 days of $T_{min}$ and $T_{max}$.
- **Architecture:** 1 LSTM layer (Hidden size = 64), linear output layer targeting next-day $T_{min}$ and $T_{max}$.
- **Optimization:** Adam optimizer, MSE Loss, Early Stopping based on validation loss.

### 2. Geospatial LSTM
- **Inputs:**
  - **Dynamic Features (7-day window):** $T_{min}$, $T_{max}$, $\sin(\text{day\_of\_year})$, $\cos(\text{day\_of\_year})$.
  - **Static Features:** Normalized Latitude, Longitude, and DEM Elevation.
- **Architecture:** The 7-day temporal window is processed by an LSTM layer. The final LSTM hidden state is concatenated with the static spatial features before passing through a dense multi-layer perceptron head.

```text
Sequence Input (7 x 4) ───► [ LSTM Layer (64) ] ───┐
                                                  ├───► [ Dense Head ] ───► [ Tmin(t+1), Tmax(t+1) ]
Static Features (Lat/Lon/Elev) ───────────────────┘
```

---

## Model Performance & Metrics

Models were evaluated on unseen chronological test sets using **Mean Absolute Error (MAE)** and **Root Mean Squared Error (RMSE)** in degrees Celsius (°C).

### Absolute Error Metrics

| Model Architecture | Target Variable | MAE (°C) | RMSE (°C) |
| :--- | :--- | :---: | :---: |
| **Baseline LSTM** | Min Temperature ($T_{min}$) | **0.502** | **0.690** |
| **Baseline LSTM** | Max Temperature ($T_{max}$) | **0.988** | **1.324** |
| **Geospatial LSTM** | Min Temperature ($T_{min}$) | 0.535 | 0.707 |
| **Geospatial LSTM** | Max Temperature ($T_{max}$) | 1.021 | 1.346 |

---

### Forecast Skill Relative to Reference Baselines

Skill score reflects the relative error reduction percentage achieved by the model compared to a baseline method:

$$\text{Skill Score} = \left(1 - \frac{\text{Error}_{\text{Model}}}{\text{Error}_{\text{Reference}}}\right) \times 100$$

#### 1. Improvement over Persistence Baseline ($T_t = T_{t-1}$)

| Model | Target Variable | MAE Error Reduction | RMSE Error Reduction |
| :--- | :--- | :---: | :---: |
| **Baseline LSTM** | $T_{min}$ | **12.85%** | **11.31%** |
| **Baseline LSTM** | $T_{max}$ | **11.55%** | **16.94%** |
| **Geospatial LSTM** | $T_{min}$ | 8.23% | 9.24% |
| **Geospatial LSTM** | $T_{max}$ | 10.75% | 17.73% |

#### 2. Geospatial LSTM Improvement over Day-of-Year Climatology

| Target Variable | MAE Error Reduction | RMSE Error Reduction |
| :--- | :---: | :---: |
| Min Temperature ($T_{min}$) | **41.34%** | **41.43%** |
| Max Temperature ($T_{max}$) | **25.91%** | **22.24%** |

---

## Key Findings

1. **Recurrent Modeling Efficacy:** Deep learning sequence models significantly outperform simple persistence and day-of-year climatology baselines across both metrics.
2. **Optimal Lookback Window:** Empirical validation demonstrated that a **7-day lookback window** offered optimal performance compared to longer 14-day or 30-day windows.
3. **Spatial Feature Ablation:** Adding static point features (lat, lon, elevation) directly via vector concatenation did not outperform the pure temporal baseline. This suggests that spatial information may require explicit spatial graph convolutions (GNNs) or Convolutional LSTMs (ConvLSTMs) to capture spatial autocorrelation effectively.
4. **Predictive Variance:** Predicting daily maximum temperature ($T_{max}$) consistently exhibited higher variance and error bounds (~0.98°C MAE) compared to daily minimum temperature ($T_{min}$) (~0.50°C MAE).

---

## Limitations and Future Improvements

- **Geographical Scope:** Currently limited to Southwest Nigeria due to computational resource constraints on free-tier environments.
- **Static Feature Integration:** Concatenating static spatial metadata directly into dense layers provided limited predictive leverage; future iterations will explore **Graph Neural Networks (GNNs)** and **ConvLSTM architectures**.
- **Exogenous Meteorological Variables:** The pipeline currently relies primarily on historical temperature. Incorporating precipitation, solar radiation, humidity, and wind speed from ERA5 would likely enhance $T_{max}$ accuracy.
- **Model Synchronization:** Standardizing cross-validation splits and scaling scripts across all experimental notebooks to allow direct, uniform benchmarking.

---

## License

This project is licensed under the [MIT License](LICENSE). Feel free to use, modify, and distribute the code for research or commercial applications.