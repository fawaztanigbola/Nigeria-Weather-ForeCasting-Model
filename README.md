# Nigeria Weather Forecasting Model

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)
![Domain](https://img.shields.io/badge/Domain-Climate%20%26%20Weather%20Forecasting-green.svg)
![Framework](https://img.shields.io/badge/Framework-PyTorch-red.svg)
![License](https://img.shields.io/badge/License-MIT-brightgreen.svg)

An end-to-end **spatio-temporal data processing and deep learning pipeline** developed to investigate and forecast daily temperature patterns across Nigeria, with a focused regional implementation covering **Southwest Nigeria (Lagos, Ogun, Oyo, and Osun)**.

The project integrates historical climate reanalysis data from **ERA5**, topographical elevation data derived from Digital Elevation Models (DEM), and Recurrent Neural Networks (LSTM) in PyTorch to model multi-location daily minimum ($T_{min}$) and maximum ($T_{max}$) temperatures.

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [Tech Stack](#-tech-stack)
- [Getting Started & Installation](#-getting-started--installation)
  - [Prerequisites](#prerequisites)
  - [Environment Setup](#environment-setup)
  - [Copernicus Climate Data Store (CDS) API Configuration](#copernicus-climate-data-store-cds-api-configuration)
- [Execution & Workflow Guide](#-execution--workflow-guide)
- [Pipeline Architecture](#-pipeline-architecture)
- [Dataset and Study Area](#-dataset-and-study-area)
- [Model Architecture & Development](#-model-architecture--development)
- [Model Performance & Evaluation](#-model-performance--evaluation)
- [Key Findings](#-key-findings)
- [Limitations & Future Work](#-limitations--future-work)
- [License](#-license)

---

## 🌡️ Project Overview

Accurate temperature forecasting is vital for climate adaptation, agricultural planning, environmental monitoring, and regional resource management. 

This repository provides a modular, notebook-driven deep learning framework designed to process raw climate reanalysis data and train spatio-temporal LSTM models. The workflow addresses common spatial computing constraints (such as Google Colab RAM limits) by scaling down nationwide coverage to a high-density sub-region while maintaining rigorous temporal validation protocols.

---

## 💡 Key Features

- **Multi-Year Climate Ingestion:** Automated pipelines to download, aggregate, and process 10 years (2015–2024) of daily ERA5 reanalysis data.
- **Geospatial Feature Engineering:** Merging spatial metadata (Latitude, Longitude, Elevation) and cyclical day-of-year embeddings ($\sin$/$\cos$) alongside temporal observations.
- **PyTorch Deep Learning Models:**
  - **Baseline LSTM:** Pure temporal model using historical 7-day temperature sequences.
  - **Geospatial LSTM:** Spatio-temporal model incorporating static geographic attributes and cyclical seasonality.
- **Chronological Data Partitioning:** Strict time-series splitting to avoid spatial-temporal data leakage.
- **Comparative Benchmarking:** Evaluation against persistence (naïve) and day-of-year climatology reference baselines.

---

## 🛠️ Tech Stack

| Domain | Tools / Libraries |
| :--- | :--- |
| **Language** | Python 3.8+ |
| **Deep Learning** | PyTorch |
| **Climate & Geospatial Data** | ERA5 Reanalysis, DEM, `cdsapi`, `xarray`, `netCDF4`, `geopandas`, `rasterio`, `shapely` |
| **Data Manipulation & Science** | `pandas`, `numpy`, `scipy`, `scikit-learn` |
| **Visualization** | `matplotlib`, `seaborn` |
| **Environment** | Jupyter Notebook, Google Colab (NVIDIA Tesla T4 GPU support) |

---

## 🚀 Getting Started & Installation

### Prerequisites

- **Python**: Version 3.8 or higher
- **Jupyter Environment**: JupyterLab, Jupyter Notebook, or Google Colab
- **Copernicus CDS Account**: Required for running the raw ERA5 dataset download notebook.

### Environment Setup

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/fawaztanigbola/Nigeria-Weather-ForeCasting-Model.git
   cd Nigeria-Weather-ForeCasting-Model
   ```

2. **Create and Activate a Virtual Environment:**
   ```bash
   # On macOS/Linux
   python3 -m venv venv
   source venv/bin/activate

   # On Windows
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install --upgrade pip
   pip install torch xarray netCDF4 cdsapi pandas numpy scipy scikit-learn geopandas rasterio shapely matplotlib seaborn jupyterlab
   ```

### Copernicus Climate Data Store (CDS) API Configuration

To run `ERA5_And_DEM_Dataset_Download.ipynb`, configure your CDS API credentials:

1. Register an account at [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/).
2. Retrieve your `$UID` and `$API_KEY`.
3. Create a `.cdsapirc` file in your home directory (`~/.cdsapirc` on Linux/macOS or `%USERPROFILE%\.cdsapirc` on Windows):
   ```text
   url: https://cds.climate.copernicus.eu/api/v2
   key: <YOUR-UID>:<YOUR-API-KEY>
   ```

---

## 🔄 Execution & Workflow Guide

The project is structured as a step-by-step Jupyter Notebook pipeline. Execute the notebooks in the following order:

```text
1. ERA5_And_DEM_Dataset_Download.ipynb
   └── Downloads raw netCDF files for ERA5 temperature and DEM elevation data.

2. Combine_Yearly_Files.ipynb
   └── Merges individual yearly netCDF dataset files into a consolidated time-series.

3. Daily_Temperature_Preprocessing.ipynb
   └── Converts Kelvin to Celsius, handles missing values, and aggregates daily metrics.

4. Chronologically_Splitting_Data.ipynb
   └── Performs chronological data partitioning for training, validation, and testing.

5. Models_Data_Preparation.ipynb
   └── Generates sliding-window temporal sequences (7/14/30 days) and scales features.

6. Baseline_LSTM.ipynb
   └── Trains and evaluates the temperature-only PyTorch baseline model.

7. Geospatial_Model.ipynb
   └── Trains and evaluates the spatio-temporal LSTM model with static spatial features.

8. Southwest_Nigeria_Temperature_Project_Documentation.ipynb
   └── Synthesizes project documentation, consolidated metrics, and analysis plots.
```

---

## 🏗️ Pipeline Architecture

```text
┌──────────────────────────────────────────────┐
│ ERA5 & DEM DATA ACQUISITION                  │
│ Historical temperature and elevation data    │
└──────────────────────┬───────────────────────┘
                       ▼
┌──────────────────────────────────────────────┐
│ MULTI-YEAR DATA INTEGRATION                  │
│ Concatenating yearly netCDF datasets         │
└──────────────────────┬───────────────────────┘
                       ▼
┌──────────────────────────────────────────────┐
│ DAILY PREPROCESSING & SCALING                │
│ Cleaning, unit conversion (°C), scaling      │
└──────────────────────┬───────────────────────┘
                       ▼
┌──────────────────────────────────────────────┐
│ SLIDING WINDOW SEQUENCE PREPARATION          │
│ Feature engineering & temporal sequences     │
└──────────────────────┬───────────────────────┘
                       ▼
┌──────────────────────────────────────────────┐
│ CHRONOLOGICAL DATA PARTITIONING              │
│ Train / Validation / Test Splits             │
└──────────────────────┬───────────────────────┘
                       ▼
             ┌─────────┴─────────┐
             ▼                   ▼
┌────────────────────┐  ┌──────────────────────┐
│ BASELINE LSTM      │  │ GEOSPATIAL LSTM      │
│ Sequence history:  │  │ Sequence history +   │
│ Tmin, Tmax         │  │ Lat, Lon, Elev, DOY  │
└─────────┬──────────┘  └──────────┬───────────┘
          └────────────┬───────────┘
                       ▼
┌──────────────────────────────────────────────┐
│ MODEL EVALUATION & ERROR ANALYSIS            │
│ MAE, RMSE, Skill Score vs Persistence/Climat │
└──────────────────────────────────────────────┘
```

---

## 🗺️ Dataset and Study Area

To ensure practical training times and memory management under free Google Colab compute limits, the primary study area focuses on **Southwest Nigeria**:

* **States Covered:** Lagos, Ogun, Oyo, Osun
* **Study Period:** 2015–2024 (10 years, 3,653 daily steps)
* **Usable Grid Cells:** 456 grid locations
* **Target Variables:** Daily Minimum ($T_{min}$) & Daily Maximum ($T_{max}$) Temperatures
* **Spatial Features:** Latitude, Longitude, Topographical Elevation (DEM)

---

## 🔬 Model Architecture & Development

### 1. Temperature-only Baseline LSTM
- **Inputs:** Historical 7-day sequences of $T_{min}$ and $T_{max}$.
- **Target:** Next-day $T_{min}$ and $T_{max}$.
- **Architecture:** Single-layer LSTM (Hidden dimension: 64) followed by a Linear Dense output layer.
- **Optimizer & Loss:** Adam Optimizer, Mean Squared Error (MSE) loss with early stopping.

### 2. Geospatial LSTM
- **Temporal Inputs:** $T_{min}$, $T_{max}$, Day-of-Year Sine ($\sin$), Day-of-Year Cosine ($\cos$).
- **Static Spatial Inputs:** Latitude, Longitude, Elevation.
- **Architecture:** Temporal sequence fed through LSTM, final hidden state concatenated with static geographic attributes prior to the final prediction head.

---

## 📊 Model Performance & Evaluation

Evaluated on unseen test partitions using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) in °C.

### Performance Summary

| Model | Target | MAE (°C) | RMSE (°C) |
| :--- | :--- | ---: | ---: |
| **Baseline LSTM** | $T_{min}$ | 0.502 | 0.690 |
| **Baseline LSTM** | $T_{max}$ | 0.988 | 1.324 |
| **Geospatial LSTM** | $T_{min}$ | 0.535 | 0.707 |
| **Geospatial LSTM** | $T_{max}$ | 1.021 | 1.346 |

### Forecast Skill Improvement over Baselines

$$\text{Skill Score} = \left(1 - \frac{\text{Model Error}}{\text{Reference Error}}\right) \times 100$$

* **Baseline LSTM vs. Persistence (Naïve):**
  * $T_{min}$ MAE Error Reduction: **12.85%** | RMSE: **11.31%**
  * $T_{max}$ MAE Error Reduction: **11.55%** | RMSE: **16.94%**

* **Geospatial LSTM vs. Day-of-Year Climatology:**
  * $T_{min}$ MAE Error Reduction: **41.34%** | RMSE: **41.43%**
  * $T_{max}$ MAE Error Reduction: **25.91%** | RMSE: **22.24%**

---

## 📌 Key Findings

1. **Recurrent Models Outperform Naïve Baselines:** Both LSTM variants demonstrated substantial error reductions compared to persistence and climatology baselines.
2. **Optimal Sequence Window:** A 7-day historical lookback window yielded better validation convergence than longer 14-day or 30-day windows.
3. **Static Feature Sensitivity:** Simply concatenating static geographic coordinates (Lat/Lon/Elev) into dense layers did not automatically improve numerical test metrics compared to pure temporal LSTMs. Advanced spatial encoding mechanisms (e.g., Graph Neural Networks or Convolutional LSTMs) are recommended for future spatial modeling.

---

## ⚠️ Limitations & Future Work

- **Compute Boundaries:** Sub-regional slicing (Southwest Nigeria) was implemented due to memory constraints during full nationwide spatial sequence training.
- **Spatial Embeddings:** Future iterations will explore ConvLSTM or Graph Convolutional Networks (GCN) to better capture spatial dependencies across neighboring grid locations.
- **Additional Variables:** Integrating humidity, solar radiation, wind speed, and precipitation variables could improve temperature extreme predictions.

---

## 📜 License

This project is licensed under the [MIT License](LICENSE).