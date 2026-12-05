# Nigeria Weather Forecasting Model

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)
![Domain](https://img.shields.io/badge/Domain-Climate%20%26%20Weather%20Forecasting-green.svg)
![Framework](https://img.shields.io/badge/Framework-PyTorch-red.svg)
![License](https://img.shields.io/badge/License-MIT-brightgreen.svg)

An end-to-end **spatio-temporal data processing and deep learning project** developed to investigate and forecast daily temperature patterns ($T_{min}$ and $T_{max}$) across Nigeria, featuring a focused regional implementation covering Southwest Nigeria (Lagos, Ogun, Oyo, and Osun states).

The project integrates historical climate reanalysis data from **ERA5**, topographical elevation data derived from Digital Elevation Models (DEM), and Recurrent Neural Networks (LSTM) in PyTorch to explore multi-location temporal and geospatial temperature forecasting.

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Key Features & Contributions](#-key-features--contributions)
- [Pipeline Architecture](#-pipeline-architecture)
- [Repository Structure & Notebook Workflow](#-repository-structure--notebook-workflow)
- [Tech Stack](#-tech-stack)
- [Dataset and Study Area](#-dataset-and-study-area)
- [Getting Started & Installation](#-getting-started--installation)
  - [Prerequisites](#prerequisites)
  - [Environment Setup](#environment-setup)
  - [CDS API Configuration](#cds-api-configuration)
  - [Running the Workflow](#running-the-workflow)
- [Model Development](#-model-development)
  - [1. Baseline LSTM (Temperature-only)](#1-baseline-lstm-temperature-only)
  - [2. Geospatial LSTM (Temporal + Spatial Features)](#2-geospatial-lstm-temporal--spatial-features)
- [Model Performance & Benchmarking](#-model-performance--benchmarking)
- [Key Findings](#-key-findings)
- [Limitations & Future Work](#-limitations--future-work)
- [License](#-license)

---

## 🔍 Project Overview

Temperature forecasting plays an essential role in climate analysis, agricultural planning, renewable energy optimization, and environmental policy. This repository provides a complete applied workflow for acquiring, processing, spatializing, modeling, and benchmarking daily minimum ($T_{min}$) and maximum ($T_{max}$) temperatures using deep learning techniques.

The project addresses challenges in processing multi-gigabyte spatio-temporal datasets within resource-constrained environments (such as Google Colab free tier) by implementing a modular pipeline and strategically focusing fine-grained spatial modeling on Southwest Nigeria.

---

## ✨ Key Features & Contributions

- **Multi-Year Climate Data Engineering:** Automated pipeline to retrieve and homogenize 10 years (2015–2024) of daily ERA5 reanalysis temperature data.
- **Geospatial Feature Integration:** Combined static topographical elevation (DEM) with spatial coordinates (latitude and longitude) and continuous climate observations.
- **Temporal Sequence Construction:** Custom sliding-window sequence generators with cyclical day-of-year encoding (sine/cosine transforms) to capture seasonal periodicity.
- **PyTorch LSTM Architectures:** Designed and trained baseline and hybrid geospatial Long Short-Term Memory networks for multi-output next-day temperature prediction.
- **Rigorous Benchmarking:** Evaluated deep learning models against traditional baseline reference methods (Persistence Forecast and Day-of-Year Climatology).
- **Spatial Error & Ablation Analysis:** Evaluated spatial error distributions and feature ablation tests to analyze the impact of static geographic variables.

---

## 🏗️ Pipeline Architecture

The processing and modeling pipeline is divided into distinct, reproducible modules:

```text
┌────────────────────────────────────────────────────────┐
│ 1. ERA5 Climate & DEM Data Acquisition                │
│    (CDS API download, Copernicus DEM ingestion)        │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│ 2. Multi-Year Dataset Integration                      │
│    (Combining yearly NetCDF/GRIB files 2015-2024)      │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│ 3. Daily Temperature Preprocessing                     │
│    (Kelvin-to-Celsius conversion, Tmin/Tmax, scaling)  │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│ 4. Sequence & Feature Engineering                      │
│    (Sliding window generation, DOY sine/cosine)        │
└───────────────────────────┬────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│ 5. Chronological Data Partitioning                     │
│    (Train / Validation / Test temporal splits)          │
└───────────────────────────┬────────────────────────────┘
                            ▼
             ┌──────────────┴──────────────┐
             ▼                             ▼
┌──────────────────────────┐  ┌──────────────────────────┐
│ Temperature-Only LSTM    │  │ Geospatial LSTM          │
│ Baseline Model           │  │ Spatial + Temporal Model │
└────────────┬─────────────┘  └────────────┬─────────────┘
             └──────────────┬──────────────┘
                            ▼
┌────────────────────────────────────────────────────────┐
│ 6. Model Evaluation & Benchmarking                     │
│    (MAE, RMSE, Skill Score vs Climatology & Persistence)│
└────────────────────────────────────────────────────────┘
```

---

## 📁 Repository Structure & Notebook Workflow

The repository contains modular Jupyter Notebooks designed to be executed sequentially:

```text
├── ERA5_And_DEM_Dataset_Download.ipynb
│   └── Step 1: Downloads historical ERA5 reanalysis temperature and DEM elevation data via CDS API.
│
├── Combine_Yearly_Files.ipynb
│   └── Step 2: Merges yearly NetCDF climate files into a consolidated time-series dataset (2015–2024).
│
├── Daily_Temperature_Preprocessing.ipynb
│   └── Step 3: Cleans dataset, handles missing observations, extracts Tmin/Tmax, and normalizes variables.
│
├── Models_Data_Preparation.ipynb
│   └── Step 4: Constructs sliding temporal sequences (7/14/30 days) and cyclical temporal features.
│
├── Chronologically_Splitting_Data.ipynb
│   └── Step 5: Partitions dataset chronologically to prevent temporal data leakage during training.
│
├── Baseline_LSTM.ipynb
│   └── Step 6a: Trains and evaluates the temperature-only baseline PyTorch LSTM model.
│
├── Geospatial_Model.ipynb
│   └── Step 6b: Trains the Geospatial LSTM model, combining static spatial features with dynamic temporal inputs.
│
├── Southwest_Nigeria_Temperature_Project_Documentation.ipynb
│   └── Comprehensive documentation, benchmarking visualizer, error spatial map, and project summary.
│
└── README.md
    └── Repository technical documentation and reference manual.
```

---

## 💻 Tech Stack

| Domain | Technologies / Libraries |
| :--- | :--- |
| **Language** | Python 3.8+ |
| **Deep Learning** | PyTorch, CUDA |
| **Climate & Geospatial Data** | ERA5 Reanalysis, Copernicus DEM, `cdsapi`, `xarray`, `netCDF4` |
| **Geospatial Processing** | `geopandas`, `rasterio`, `shapely` |
| **Data Analysis & ML** | `pandas`, `numpy`, `scipy`, `scikit-learn` |
| **Data Visualization** | `matplotlib`, `seaborn` |
| **Runtime Environment** | Jupyter Notebook, Google Colab (Tesla T4 GPU) |

---

## 🌍 Dataset and Study Area

### Geographic Focus: Southwest Nigeria
To optimize memory footprint and training iterations on cloud compute (e.g., Google Colab), the study area targets **Southwest Nigeria**, encompassing four major states:
- **Lagos**
- **Ogun**
- **Oyo**
- **Osun**

### Dataset Characteristics

| Property | Details |
| :--- | :--- |
| **Source Data** | ERA5 Single Levels Reanalysis (ECMWF) + Digital Elevation Model |
| **Temporal Span** | 2015 – 2024 (10 Years, 3,653 daily observations) |
| **Target Variables** | Daily Minimum Temperature ($T_{min}$), Daily Maximum Temperature ($T_{max}$) |
| **Grid Resolution** | $0.25^\circ \times 0.25^\circ$ grid (~28 km cell size) |
| **Usable Spatial Grid Cells**| 456 active land grid points across Southwest Nigeria |
| **Spatial Features** | Latitude, Longitude, Elevation (meters) |
| **Temporal Features** | Cyclical Day of Year ($\sin$, $\cos$), Historical $T_{min}$, $T_{max}$ |

---

## 🚀 Getting Started & Installation

### Prerequisites

- **Python 3.8+**
- **pip** package manager
- **ECMWF CDS API Account** (Required only if re-running data acquisition notebook `ERA5_And_DEM_Dataset_Download.ipynb`)

### Environment Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/fawaztanigbola/Nigeria-Weather-ForeCasting-Model.git
   cd Nigeria-Weather-ForeCasting-Model
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # Linux / macOS
   python3 -m venv venv
   source venv/bin/activate

   # Windows
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install required dependencies:**
   ```bash
   pip install --upgrade pip
   pip install torch pandas numpy xarray netCDF4 cdsapi geopandas rasterio shapely scikit-learn matplotlib seaborn jupyterlab
   ```

### CDS API Configuration

If you plan to execute `ERA5_And_DEM_Dataset_Download.ipynb` to download fresh climate reanalysis data:
1. Register for an account on the [Climate Data Store (CDS)](https://cds.climate.copernicus.eu/).
2. Obtain your User ID (UID) and API Key from your profile.
3. Create a `.cdsapirc` file in your home directory (`~/.cdsapirc` on Unix/macOS or `%USERPROFILE%\.cdsapirc` on Windows):
   ```text
   url: https://cds.climate.copernicus.eu/api/v2
   key: <YOUR-UID>:<YOUR-API-KEY>
   ```

### Running the Workflow

Launch Jupyter Lab or Jupyter Notebook:
```bash
jupyter lab
```
Run notebooks in the sequence outlined in [Repository Structure & Notebook Workflow](#-repository-structure--notebook-workflow).

---

## 🧠 Model Development

### 1. Baseline LSTM (Temperature-only)
- **Inputs:** Previous 7-day sequence of $[T_{min}, T_{max}]$.
- **Outputs:** Next-day predictions $[\hat{T}_{min}, \hat{T}_{max}]$.
- **Architecture:** Single-layer LSTM (Hidden dimension: 64) followed by a Linear Dense Head.
- **Optimizer & Loss:** Adam Optimizer, Mean Squared Error (MSE) loss with Early Stopping on validation loss.

### 2. Geospatial LSTM (Temporal + Spatial Features)
- **Dynamic Inputs:** 7-day sequence of $[T_{min}, T_{max}, \sin(\text{DOY}), \cos(\text{DOY})]$.
- **Static Inputs:** $[\text{Latitude}, \text{Longitude}, \text{Elevation}]$.
- **Architecture:** LSTM network encodes temporal dynamics. The final LSTM hidden state is concatenated with static geographical features before being passed into a multi-layer feed-forward regression head.

```text
Temporal Inputs [Tmin, Tmax, DOY_sin, DOY_cos] ──► LSTM Block ──┐
                                                                 ├──► Concat ──► Dense Head ──► [Tmin_next, Tmax_next]
Static Inputs   [Lat, Lon, Elevation] ───────────────────────────┘
```

---

## 📊 Model Performance & Benchmarking

Models were evaluated on out-of-sample test datasets using **Mean Absolute Error (MAE)** and **Root Mean Squared Error (RMSE)** measured in degrees Celsius (°C).

### Test Metrics Comparison

| Model | Target Variable | MAE (°C) | RMSE (°C) |
| :--- | :--- | ---: | ---: |
| **Baseline LSTM (Temp-Only)** | Minimum Temp ($T_{min}$) | **0.502** | **0.690** |
| | Maximum Temp ($T_{max}$) | **0.988** | **1.324** |
| **Geospatial LSTM** | Minimum Temp ($T_{min}$) | 0.535 | 0.707 |
| | Maximum Temp ($T_{max}$) | 1.021 | 1.346 |

---

### Forecast Skill Score vs Reference Models

Forecast Skill Score measures relative error reduction compared to standard reference baselines:
$$\text{Skill Score} = \left(1 - \frac{\text{Error}_{\text{Model}}}{\text{Error}_{\text{Reference}}}\right) \times 100\%$$

#### 1. Baseline LSTM vs. Persistence Forecast ($T_{t+1} = T_t$)

| Target | MAE Reduction (%) | RMSE Reduction (%) |
| :--- | ---: | ---: |
| **$T_{min}$** | **12.85%** | **11.31%** |
| **$T_{max}$** | **11.55%** | **16.94%** |

#### 2. Geospatial LSTM vs. Persistence Forecast

| Target | MAE Reduction (%) | RMSE Reduction (%) |
| :--- | ---: | ---: |
| **$T_{min}$** | **8.23%** | **9.24%** |
| **$T_{max}$** | **10.75%** | **17.73%** |

#### 3. Geospatial LSTM vs. Day-of-Year Climatology Baseline

| Target | MAE Reduction (%) | RMSE Reduction (%) |
| :--- | ---: | ---: |
| **$T_{min}$** | **41.34%** | **41.43%** |
| **$T_{max}$** | **25.91%** | **22.24%** |

---

## 💡 Key Findings

1. **Recurrent Modeling Superiority:** Both LSTM architectures demonstrated statistically significant skill improvements over Persistence and Day-of-Year Climatology benchmarks.
2. **Optimal Lookback Window:** A 7-day historical window yielded optimal balance between validation convergence and model accuracy compared to longer 14-day or 30-day temporal windows.
3. **Static Spatial Features:** Incorporating static coordinates and elevation directly into the linear head did not significantly decrease global metrics over the temperature-only baseline. Dynamic atmospheric features (humidity, solar radiation, pressure) remain key targets for future spatial improvements.
4. **Predictability Differential:** Minimum daily temperatures ($T_{min}$) exhibit higher predictability (MAE ~ 0.50°C) than maximum daily temperatures ($T_{max}$, MAE ~ 0.99°C), reflecting higher diurnal volatility in daytime heating dynamics.

---

## ⚠️ Limitations & Future Work

- **Compute & Spatial Scale Constraints:** The dataset was restricted to Southwest Nigeria to maintain reasonable training iteration times within Google Colab GPU memory constraints. Scaling nationwide will require distributed processing (e.g., PyTorch DDP) or spatial tiling.
- **Feature Set Expansion:** Current models rely solely on historical temperature sequences. Integrating auxiliary ERA5 surface parameters (dew point temperature, total precipitation, surface pressure, cloud cover) is recommended.
- **Spatial Graph Neural Networks:** Future iterations can replace dense static concatenation with **Graph Neural Networks (GNNs)** or **Spatio-Temporal Graph Convolutional Networks (ST-GCNs)** to explicitly model spatial neighborhood dependencies between grid cells.

---

## 📜 License

This project is open-source and licensed under the [MIT License](LICENSE).