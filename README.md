# Nigeria Weather Forecasting Model

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)
![Domain](https://img.shields.io/badge/Domain-Climate%20%26%20Weather%20Forecasting-green.svg)
![Framework](https://img.shields.io/badge/Framework-PyTorch-red.svg)
![License](https://img.shields.io/badge/License-MIT-brightgreen.svg)

An end-to-end **spatio-temporal data processing and deep learning project** developed to analyze and forecast daily temperature dynamics across Nigeria, featuring a focused regional implementation covering Southwest Nigeria (Lagos, Ogun, Oyo, and Osun states).

The system integrates historical climate reanalysis data from **ECMWF ERA5**, topographical elevation from **Digital Elevation Models (DEM)**, and **Recurrent Neural Networks (LSTM)** in PyTorch to perform multi-location temperature prediction across high-resolution spatial grid points.

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Key Features \& Contributions](#-key-features--contributions)
- [Pipeline Architecture](#-pipeline-architecture)
- [Tech Stack](#-tech-stack)
- [Repository Structure \& Workflow](#-repository-structure--workflow)
- [Getting Started \& Installation](#-getting-started--installation)
- [Usage Guide](#-usage-guide)
- [Dataset \& Study Area](#-dataset--study-area)
- [Model Architecture \& Experiments](#-model-architecture--experiments)
- [Model Performance \& Results](#-model-performance--results)
- [Key Findings](#-key-findings)
- [Limitations \& Future Work](#-limitations--future-work)
- [License](#-license)

---

## 📌 Project Overview

Temperature forecasting is essential for climate resilience, agricultural scheduling, disaster risk management, and regional energy planning. This repository presents an applied deep learning research workflow that models historical meteorological and topographical features to forecast daily minimum ($T_{\text{min}}$) and maximum ($T_{\text{max}}$) temperatures.

### Core Objectives:
1. **Automated Climate Data Retrieval:** Ingest 10 years (2015–2024) of gridded daily ERA5 climate reanalysis and topographical elevation datasets.
2. **Spatio-Temporal Pipeline:** Clean, normalize, and transform multi-dimensional NetCDF/GRIB data into chronological sliding-window tensor sequences.
3. **Deep Learning Benchmarking:** Implement and compare a baseline temporal Recurrent Neural Network against a Geospatial LSTM enriched with topographical elevation and cyclic seasonal features.
4. **Spatial Skill Scoring:** Benchmark deep learning models against persistence and day-of-year climatology baselines.

---

## ✨ Key Features & Contributions

- **10-Year Multi-Grid Reanalysis Processing:** Scalable pipeline handling daily temperature observations across 456 grid cells.
- **Topographical & Cyclical Feature Fusion:** Integration of latitude, longitude, DEM elevation, alongside cyclic day-of-year transformations ($\sin / \cos$).
- **Chronological Sequence Modeling:** Sliding window generator preventing temporal data leakage during train/validation/test splits.
- **Comparative Baseline vs. Geospatial Models:** Detailed ablation study measuring the marginal benefit of adding static spatial vectors to temporal LSTMs.
- **Reference Benchmarking:** Evaluation against naive Persistence and Climatology references using MAE, RMSE, and Skill Score percentage improvements.

---

## 📐 Pipeline Architecture

The sequential end-to-end workflow from raw NetCDF climate files to final spatial error evaluation:

```text
┌─────────────────────────────────────────────────────────┐
│ ERA5 AND DEM DATA ACQUISITION                           │
│ ERA5 daily temperature (Tmin/Tmax) & DEM elevation data │
└────────────────────────────┬────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────┐
│ MULTI-YEAR DATA INTEGRATION & PREPROCESSING             │
│ Concatenate 2015–2024 yearly NetCDF/zarr files          │
│ Imputation, quality checks, and range verification      │
└────────────────────────────┬────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────┐
│ FEATURE ENGINEERING & SEQUENCE GENERATION               │
│ Sliding window transformation (7-day lookback)         │
│ Sine/Cosine day-of-year encoding + spatial normalization│
└────────────────────────────┬────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────┐
│ CHRONOLOGICAL DATA PARTITIONING                         │
│ Train / Validation / Test temporal splits               │
└────────────────────────────┬────────────────────────────┘
                             │
              ┌──────────────┴──────────────┐
              ▼                             ▼
┌───────────────────────────┐ ┌───────────────────────────┐
│ BASELINE TEMP-ONLY LSTM   │ │ GEOSPATIAL LSTM           │
│ Inputs: Tmin/Tmax sequence│ │ Inputs: Temp sequence +   │
│ Target: Next-day Tmin/Tmax│ │ Lat/Lon/Elev + Cyclical   │
└─────────────┬─────────────┘ └─────────────┬─────────────┘
              └──────────────┬──────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────┐
│ EVALUATION & BENCHMARKING                               │
│ MAE / RMSE vs. Persistence & Climatology references     │
│ Spatial error visualization across grid points          │
└─────────────────────────────────────────────────────────┘
```

---

## 🛠 Tech Stack

| Domain | Tools / Libraries |
| :--- | :--- |
| **Language** | Python 3.8+ |
| **Climate & Geospatial Data** | ECMWF ERA5 Reanalysis, DEM Elevation Data |
| **Data Retrieval & NetCDF** | `cdsapi`, `xarray`, `netCDF4`, `zarr` |
| **Data Processing & Math** | `pandas`, `numpy`, `scipy` |
| **Deep Learning Framework** | PyTorch (`torch`) |
| **Machine Learning Tools** | `scikit-learn` |
| **Spatial Vector & Raster** | `geopandas`, `rasterio`, `shapely` |
| **Data Visualization** | `matplotlib`, `seaborn` |
| **Execution Environment** | Jupyter Notebook, Google Colab (Tesla T4 GPU) |

---

## 📁 Repository Structure & Workflow

```text
.
├── ERA5_And_DEM_Dataset_Download.ipynb            # Step 1: Download ERA5 climate & DEM datasets
├── Combine_Yearly_Files.ipynb                     # Step 2: Merge annual NetCDF datasets into one series
├── Daily_Temperature_Preprocessing.ipynb         # Step 3: Data cleaning, scaling, and quality control
├── Models_Data_Preparation.ipynb                  # Step 4: Sliding-window creation and feature engineering
├── Chronologically_Splitting_Data.ipynb           # Step 5: Chronological train/val/test data splits
├── Baseline_LSTM.ipynb                            # Step 6: Train/evaluate baseline temperature-only LSTM
├── Geospatial_Model.ipynb                         # Step 7: Train/evaluate Geospatial LSTM with spatial features
├── Southwest_Nigeria_Temperature_Project_Documentation.ipynb # Full consolidated project report & analytics
└── README.md                                      # Project documentation
```

---

## 🚀 Getting Started & Installation

### Prerequisites

- Python 3.8 or higher
- `pip` package manager
- (Optional) NVIDIA GPU with CUDA support for accelerated PyTorch training
- ECMWF CDS API credentials (only required if re-downloading raw ERA5 datasets)

### Installation Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/fawaztanigbola/Nigeria-Weather-ForeCasting-Model.git
   cd Nigeria-Weather-ForeCasting-Model
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # On Linux/macOS
   python3 -m venv venv
   source venv/bin/activate

   # On Windows
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install torch pandas numpy xarray netCDF4 cdsapi geopandas rasterio shapely scikit-learn matplotlib seaborn jupyter
   ```

4. **Configure Copernicus CDS API (Optional for data ingestion):**
   Create a `~/.cdsapirc` file with your ECMWF Copernicus Climate Data Store credentials:
   ```text
   url: https://cds.climate.copernicus.eu/api/v2
   key: <YOUR-UID>:<YOUR-API-KEY>
   ```

---

## 💻 Usage Guide

### Executing Notebooks in Order

The project is structured modularly. Follow this notebook execution order:

1. **Data Download & Merging:**
   Run `ERA5_And_DEM_Dataset_Download.ipynb` followed by `Combine_Yearly_Files.ipynb` to gather raw NetCDF files.

2. **Preprocessing & Sequence Generation:**
   Execute `Daily_Temperature_Preprocessing.ipynb`, `Models_Data_Preparation.ipynb`, and `Chronologically_Splitting_Data.ipynb` to generate the sequence tensors.

3. **Model Training & Evaluation:**
   - Run `Baseline_LSTM.ipynb` for the temperature-only baseline.
   - Run `Geospatial_Model.ipynb` for the spatial ablation experiments.
   - Open `Southwest_Nigeria_Temperature_Project_Documentation.ipynb` for comparative charts and error distributions.

### Python Quickstart: Data Windowing & Model Architecture

Below is an abstract snippet demonstrating how the 7-day lookback sequence is passed into the PyTorch LSTM model:

```python
import torch
import torch.nn as nn

class GeospatialLSTM(nn.Module):
    def __init__(self, temporal_features=4, spatial_features=3, hidden_dim=64, output_dim=2):
        super(GeospatialLSTM, self).__init__()
        # LSTM processes daily temporal sequence
        self.lstm = nn.LSTM(input_size=temporal_features, hidden_size=hidden_dim, batch_first=True)
        # Linear layer combines final LSTM state + static spatial features (lat, lon, elevation)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim + spatial_features, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim)
        )

    def forward(self, temporal_seq, spatial_vec):
        # temporal_seq shape: (batch_size, seq_len, temporal_features)
        # spatial_vec shape: (batch_size, spatial_features)
        _, (h_n, _) = self.lstm(temporal_seq)
        last_hidden = h_n[-1] # Extract last hidden state
        combined = torch.cat((last_hidden, spatial_vec), dim=1)
        predictions = self.fc(combined)
        return predictions # Predicts [Tmin_next, Tmax_next]
```

---

## 🌍 Dataset & Study Area

To manage Google Colab GPU memory constraints and accelerate experimentation cycles while retaining multi-location spatial dynamics, the primary experimental evaluation focused on **Southwest Nigeria** (spanning Lagos, Ogun, Oyo, and Osun).

### Dataset Specifications

| Metric / Parameter | Value |
| :--- | :--- |
| **Primary Climate Source** | ECMWF ERA5 Reanalysis |
| **Elevation Source** | Digital Elevation Model (DEM) |
| **Temporal Span** | 2015–2024 (10 Years, 3,653 daily steps) |
| **Temporal Resolution** | Daily |
| **Regional Spatial Cells** | 456 active grid points |
| **Predictive Targets** | Daily $T_{\text{min}}$ and $T_{\text{max}}$ (°C) |
| **Geospatial Features** | Latitude, Longitude, DEM Elevation |
| **Temporal Features** | 7-day lookback window, Day-of-Year ($\sin / \cos$) |

---

## 🔬 Model Architecture & Experiments

Two core PyTorch model variations were designed and evaluated:

### 1. Temperature-Only Baseline LSTM
- **Inputs:** Past 7 days of $T_{\text{min}}$ and $T_{\text{max}}$.
- **Structure:** 1-layer LSTM (Hidden size = 64) $\rightarrow$ Fully Connected Layer $\rightarrow$ Targets ($T_{\text{min, t+1}}, T_{\text{max, t+1}}$).
- **Optimization:** Adam Optimizer, Mean Squared Error (MSE) Loss, Early Stopping on Validation Loss.

### 2. Geospatial LSTM
- **Temporal Inputs:** $T_{\text{min}}$, $T_{\text{max}}$, $\sin(\text{DoY})$, $\cos(\text{DoY})$.
- **Static Spatial Inputs:** Latitude, Longitude, Elevation.
- **Structure:** Sequence processed via LSTM; final hidden vector concatenated with static spatial features before passing through feedforward head.

### Experimental Ablation Summary

| Experiment Dimension | Configurations Tested | Optimal Selection |
| :--- | :--- | :--- |
| **Lookback Window** | 7, 14, 30 days | **7-day lookback** (best validation score) |
| **LSTM Layers / Dropout** | 1 vs. 2 layers; 0.0 vs. 0.2 dropout | **1 layer, 0.0 dropout** |
| **Geospatial Ablation** | With vs. Without Lat/Lon/Elev | Temporal features dominate local grid predictions |

---

## 📊 Model Performance & Results

Models were evaluated on out-of-sample chronological test sets using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) in degrees Celsius (°C).

### Model Error Metrics

| Model Architecture | Target Variable | MAE (°C) | RMSE (°C) |
| :--- | :--- | ---: | ---: |
| **Baseline LSTM (Temp Only)** | $T_{\text{min}}$ | **0.502** | **0.690** |
| | $T_{\text{max}}$ | **0.988** | **1.324** |
| **Geospatial LSTM** | $T_{\text{min}}$ | 0.535 | 0.707 |
| | $T_{\text{max}}$ | 1.021 | 1.346 |

---

### Forecast Skill Assessment

Skill scores measure relative error reduction over standard baselines:

$$\text{Skill Score} = \left(1 - \frac{\text{Model Error}}{\text{Reference Error}}\right) \times 100$$

#### Baseline LSTM vs. Naive Persistence Baseline

| Target Variable | MAE Error Reduction (%) | RMSE Error Reduction (%) |
| :--- | ---: | ---: |
| $T_{\text{min}}$ | **12.85%** | **11.31%** |
| $T_{\text{max}}$ | **11.55%** | **16.94%** |

#### Geospatial LSTM vs. Day-of-Year Climatology Baseline

| Target Variable | MAE Error Reduction (%) | RMSE Error Reduction (%) |
| :--- | ---: | ---: |
| $T_{\text{min}}$ | **41.34%** | **41.43%** |
| $T_{\text{max}}$ | **25.91%** | **22.24%** |

---

## 💡 Key Findings

1. **Recurrent Modeling Outperforms Persistence & Climatology:** Both deep learning architectures consistently achieved lower error rates than naive persistence and seasonal climatology baselines.
2. **Optimal Temporal History:** A 7-day sliding lookback window provided sufficient short-term autoregressive context. Extending lookback to 14 or 30 days added computational overhead without improving validation performance.
3. **Role of Static Geospatial Vectors:** Incorporating static latitude, longitude, and elevation did not significantly enhance next-day performance over purely temporal signals in this regional configuration. The short-term local temperature sequence implicitly encapsulates much of the local microclimatic state.
4. **Predictability Differential:** Minimum temperature ($T_{\text{min}}$) was predicted with higher accuracy (MAE ~0.50°C) than maximum temperature ($T_{\text{max}}$) (MAE ~0.99°C), reflecting higher daytime convective variability and solar irradiance influences on daily maximums.

---

## ⚠️ Limitations & Future Work

- **Computational Scope:** Training across the entire country of Nigeria requires distributed GPU memory and multi-node batching. Expanding back to full national scale remains an area for future work.
- **Feature Diversity:** Current models rely primarily on historical temperature and topography. Integrating additional dynamic atmospheric variables (e.g., relative humidity, solar radiation, cloud cover, wind speed) could improve $T_{\text{max}}$ predictions.
- **Advanced Spatial Architectures:** Future iterations could incorporate Graph Neural Networks (GNNs) or Convolutional LSTMs (ConvLSTM) to explicitly model spatial interactions between neighboring grid cells.

---

## 📄 License

This project is open-source and released under the [MIT License](LICENSE).