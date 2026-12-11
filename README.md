# Nigeria Weather Forecasting Model

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)
![Domain](https://img.shields.io/badge/Domain-Climate%20%26%20Weather%20Forecasting-green.svg)
![Framework](https://img.shields.io/badge/Framework-PyTorch-red.svg)
![License](https://img.shields.io/badge/License-MIT-brightgreen.svg)

An end-to-end **spatio-temporal data processing and deep learning pipeline** developed to forecast daily minimum ($T_{\text{min}}$) and maximum ($T_{\text{max}}$) temperatures across Southwest Nigeria (Lagos, Ogun, Oyo, and Osun). 

The repository integrates historical climate reanalysis from **ERA5**, Digital Elevation Models (DEM) topographical data, and Recurrent Neural Networks (LSTM) implemented in **PyTorch** to evaluate multi-location daily temperature predictions.

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Key Contributions](#-key-contributions)
- [Tech Stack](#-tech-stack)
- [Repository Structure & Workflow](#-repository-structure--workflow)
- [Pipeline Architecture](#-pipeline-architecture)
- [Dataset & Study Area](#-dataset--study-area)
- [Getting Started](#-getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation & Setup](#installation--setup)
  - [Notebook Execution Order](#notebook-execution-order)
- [Model Architecture & Development](#-model-architecture--development)
- [Model Performance & Evaluation](#-model-performance--evaluation)
- [Key Findings](#-key-findings)
- [Limitations & Future Roadmap](#-limitations--future-roadmap)
- [License](#-license)

---

## 🔍 Project Overview

Temperature forecasting is crucial for agricultural planning, extreme weather warnings, energy demand management, and environmental monitoring. This project demonstrates how deep learning architectures can handle meteorological time-series combined with spatial metadata.

Beginning with a country-wide modeling scope across Nigeria, the project adjusted its operational study boundary to **Southwest Nigeria** (456 usable grid cells across 4 states) to optimize memory footprint and training throughput within resource-constrained environments (such as Google Colab free GPU instances) while preserving complex spatial dynamics.

### Primary Objectives
1. **Data Ingestion & Synthesis:** Aggregate ten years (2015–2024) of daily ERA5 reanalysis data and merge with DEM topographical layers.
2. **Feature Engineering:** Design temporal sliding-window sequences and cyclical seasonal encoders (day-of-year sine/cosine transforms).
3. **Deep Learning Benchmarking:** Compare a baseline temporal-only LSTM model against a geospatial multi-modal LSTM incorporating static spatial coordinates (latitude, longitude, elevation).
4. **Validation & Skill Evaluation:** Assess predictive accuracy against persistence ($T_{t+1} = T_t$) and day-of-year climatology reference baselines.

---

## ✨ Key Contributions

- **10-Year Climate Data Pipeline:** Multi-year ingestion, cleaning, and spatial aggregation of daily ERA5 reanalysis parameters ($T_{\text{min}}$, $T_{\text{max}}$).
- **Geospatial & Topographical Fusion:** Integration of high-resolution Digital Elevation Models (DEM) with latitude and longitude grid coordinates.
- **PyTorch Spatio-Temporal LSTM:** Flexible PyTorch models supporting temporal sliding windows combined with dense spatial feature concatenation heads.
- **Ablation & Hyperparameter Studies:** Empirical testing of input sequence lengths (7, 14, and 30 days), network depth, and spatial feature influence.
- **Forecast Skill Metric Analysis:** Robust skill score metrics measuring percentage error reductions over standard meteorological benchmarks.

---

## 🛠 Tech Stack

| Category | Technologies / Libraries |
| :--- | :--- |
| **Language** | Python 3.8+ |
| **Deep Learning Framework** | PyTorch |
| **Data Ingestion & Climate IO** | `cdsapi`, `xarray`, `netCDF4` |
| **Data Processing & Analytics** | `pandas`, `numpy`, `scipy`, `scikit-learn` |
| **Geospatial Tools** | `geopandas`, `rasterio`, `shapely` |
| **Visualization** | `matplotlib`, `seaborn` |
| **Environment** | Jupyter Notebooks / Google Colab |

---

## 📁 Repository Structure & Workflow

The codebase is organized into sequential Jupyter Notebooks, moving from raw climate data extraction to final spatial error evaluation:

```text
.
├── ERA5_And_DEM_Dataset_Download.ipynb       # 1. Download ERA5 climate data & DEM elevation
├── Combine_Yearly_Files.ipynb                # 2. Merge multi-year NetCDF/GRIB datasets (2015-2024)
├── Daily_Temperature_Preprocessing.ipynb     # 3. Clean, aggregate daily Tmin/Tmax, handle missing values
├── Models_Data_Preparation.ipynb             # 4. Feature scaling, cyclic encoding, sliding windows
├── Chronologically_Splitting_Data.ipynb      # 5. Chronological train/validation/test dataset splits
├── Baseline_LSTM.ipynb                       # 6. Train & evaluate Temperature-only Baseline LSTM
├── Geospatial_Model.ipynb                    # 7. Train & evaluate Geospatial LSTM with spatial features
├── Southwest_Nigeria_Temperature_Project_Documentation.ipynb # 8. Consolidated report & spatial error analysis
└── README.md                                 # Project documentation
```

---

## 🏗 Pipeline Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│ 1. DATA ACQUISITION & INTEGRATION                           │
│ ERA5 Daily Climate Reanalysis + DEM Elevation (2015–2024)   │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. PREPROCESSING & FEATURE ENGINEERING                       │
│ Data cleaning, MinMaxScaler, Cyclical DOY Encoding (Sin/Cos) │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. SLIDING WINDOW & CHRONOLOGICAL SPLITTING                 │
│ 7-day sequence construction; Train / Val / Test partitions  │
└──────────────────────────────┬──────────────────────────────┘
                               │
           ┌───────────────────┴───────────────────┐
           ▼                                       ▼
┌───────────────────────────┐           ┌───────────────────────────┐
│ 4a. BASELINE LSTM MODEL   │           │ 4b. GEOSPATIAL LSTM MODEL │
│ Inputs: Tmin, Tmax        │           │ Inputs: Tmin, Tmax,       │
│ Targets: Tmin_t+1, Tmax_t+1│           │ DOY, Lat, Lon, Elevation  │
└──────────┬────────────────┘           └──────────┬────────────────┘
           └───────────────────┬───────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. MODEL EVALUATION & BENCHMARKING                          │
│ MAE / RMSE metrics, Persistence & Climatology Skill Scores  │
└─────────────────────────────────────────────────────────────┘
```

---

## 🌍 Dataset & Study Area

Due to the memory footprint of raw climate grid arrays, the study area focuses on **Southwest Nigeria**, capturing diverse coastal and inland atmospheric dynamics across **Lagos, Ogun, Oyo, and Osun**.

### Dataset Specifications

| Metric / Parameter | Value |
| :--- | :--- |
| **Data Source** | ECMWF ERA5 Reanalysis + DEM |
| **Temporal Range** | January 1, 2015 – December 31, 2024 |
| **Temporal Resolution** | Daily ($T_{\text{min}}$, $T_{\text{max}}$) |
| **Total Daily Timesteps** | 3,653 days |
| **Usable Spatial Grid Cells** | 456 cells ($0.25^\circ \times 0.25^\circ$ grid) |
| **Target Features** | Next-day Minimum ($T_{\text{min}}$) & Maximum ($T_{\text{max}}$) Temperature |
| **Auxiliary Input Features** | Day-of-Year (Sin/Cos), Latitude, Longitude, Elevation |

---

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.8 or higher installed along with a GPU-enabled environment (optional, but recommended for model training).

- Python `>= 3.8`
- Jupyter Notebook / JupyterLab or Google Colab account
- ECMWF Copernicus Data Store (CDS) API key (if re-running the dataset download notebook)

### Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/fawaztanigbola/Nigeria-Weather-ForeCasting-Model.git
   cd Nigeria-Weather-ForeCasting-Model
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install required dependencies:**
   ```bash
   pip install --upgrade pip
   pip install torch pandas numpy scipy scikit-learn xarray netcdf4 cdsapi geopandas rasterio shapely matplotlib seaborn jupyter
   ```

4. **Register Jupyter Kernel:**
   ```bash
   python -m ipykernel install --user --name=nigeria-weather --display-name "Python (Nigeria Weather)"
   ```

### Notebook Execution Order

To reproduce the workflow from scratch:

1. Run `ERA5_And_DEM_Dataset_Download.ipynb` to retrieve raw ERA5 NetCDF files and elevation grids.
2. Run `Combine_Yearly_Files.ipynb` to merge yearly NetCDF datasets into a unified dataframe/dataset.
3. Run `Daily_Temperature_Preprocessing.ipynb` to compute daily metrics and perform spatial clipping.
4. Run `Models_Data_Preparation.ipynb` to build sliding sequences and encode temporal features.
5. Run `Chronologically_Splitting_Data.ipynb` to create reproducible chronological train/val/test split files.
6. Run `Baseline_LSTM.ipynb` to train the reference sequence model.
7. Run `Geospatial_Model.ipynb` to train the spatio-temporal architecture.
8. Review `Southwest_Nigeria_Temperature_Project_Documentation.ipynb` for comparative plots and spatial analysis.

---

## 🧠 Model Architecture & Development

### 1. Temperature-Only Baseline LSTM
- **Architecture:** Single-layer PyTorch LSTM module (Hidden dim: 64) followed by a Linear projection head.
- **Inputs:** Historical sequence of $T_{\text{min}}$ and $T_{\text{max}}$ over a 7-day lookback window ($7 \times 2$).
- **Loss & Optimizer:** Mean Squared Error (MSE) loss with Adam optimizer. Early stopping monitored on validation loss.

### 2. Geospatial LSTM
- **Architecture:** PyTorch multi-modal architecture. The temporal sequence (7 days of $T_{\text{min}}$, $T_{\text{max}}$, $\sin(\text{DOY})$, $\cos(\text{DOY})$) passes through an LSTM layer. The final hidden state is concatenated with static spatial features ($\text{latitude}, \text{longitude}, \text{elevation}$) before passing through fully connected projection layers.
- **Experiments Conducted:**
  - *Sequence Window Length:* Evaluated 7, 14, and 30 days. The 7-day lookback yielded the lowest validation loss.
  - *Ablation Studies:* Tested model performance with and without static spatial inputs.

---

## 📊 Model Performance & Evaluation

Models were evaluated using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) in degrees Celsius (°C) on held-out chronological test sets.

### Error Metrics Summary

| Model Architecture | Target Variable | Test MAE (°C) | Test RMSE (°C) |
| :--- | :--- | ---: | ---: |
| **Baseline LSTM** | $T_{\text{min}}$ | **0.502** | **0.690** |
| | $T_{\text{max}}$ | **0.988** | **1.324** |
| **Geospatial LSTM** | $T_{\text{min}}$ | 0.535 | 0.707 |
| | $T_{\text{max}}$ | 1.021 | 1.346 |

### Forecast Skill Score Relative to Reference Models

Forecast Skill Score measures percentage error reduction over reference baselines:
$$\text{Skill Score} = \left(1 - \frac{\text{Model Error}}{\text{Reference Error}}\right) \times 100\%$$

#### Baseline LSTM vs. Persistence Forecast ($T_{t+1} = T_t$)

| Target | MAE Error Reduction | RMSE Error Reduction |
| :--- | ---: | ---: |
| **$T_{\text{min}}$** | **12.85%** | **11.31%** |
| **$T_{\text{max}}$** | **11.55%** | **16.94%** |

#### Geospatial LSTM vs. Reference Benchmarks

| Reference Baseline | Target | MAE Error Reduction | RMSE Error Reduction |
| :--- | :--- | ---: | ---: |
| **Persistence** | $T_{\text{min}}$ | 8.23% | 9.24% |
| | $T_{\text{max}}$ | 10.75% | 17.73% |
| **DOY Climatology** | $T_{\text{min}}$ | **41.34%** | **41.43%** |
| | $T_{\text{max}}$ | **25.91%** | **22.24%** |

---

## 💡 Key Findings

1. **Deep Learning Superiority over Simple Baselines:** Both LSTM variants significantly beat naive persistence and day-of-year climatology baselines.
2. **Optimal Lookback Window:** A 7-day historical window provided optimal performance; extending windows to 14 or 30 days increased model complexity without improving test generalization.
3. **Static Spatial Features Insight:** Adding static geographical coordinates ($\text{lat}, \text{lon}, \text{elevation}$) to a localized region did not automatically improve numerical test metrics over the temporal-only baseline, highlighting the dominant role of localized temporal autocorrelation in short-term daily temperature prediction.
4. **$T_{\text{min}}$ vs. $T_{\text{max}}$ Predictability:** Minimum daily temperature ($T_{\text{min}}$) achieved significantly lower forecasting errors ($\approx 0.50^\circ\text{C}$ MAE) compared to maximum daily temperature ($\approx 0.99^\circ\text{C}$ MAE), reflecting higher variance in afternoon solar irradiance and convective cloud cover influencing $T_{\text{max}}$.

---

## ⚠️ Limitations & Future Roadmap

- **Spatial Boundary Expansion:** Scaling the framework to cover all geographical zones of Nigeria using distributed cloud training or spatial grid tiling.
- **Dynamic Meteorological Inputs:** Incorporating additional dynamic variables (e.g., relative humidity, solar radiation, soil moisture, precipitation, wind speed) from ERA5.
- **Advanced Spatio-Temporal Architectures:** Exploring ConvLSTM, Graph Neural Networks (GNNs), or Spatio-Temporal Transformers to explicitly model cross-grid spatial interactions.
- **Unified Benchmark Partitioning:** Aligning exact cross-model scaling and data partitions for strict direct head-to-head ablation testing.

---

## 📜 License

This project is licensed under the [MIT License](LICENSE).