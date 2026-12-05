# Satellite-Based Crop Health Monitoring and Nearest Healthy-Zone Detection Using CNN and Dijkstra's Algorithm

![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-CPU%20Compatible-orange)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-brightgreen)
![Tests](https://img.shields.io/badge/Tests-Pytest-informational)

---

## 1. Project Introduction

This repository implements a complete, reproducible precision-agriculture monitoring and route-planning prototype built in Python with **TensorFlow/Keras**, **Rasterio**, **OpenCV**, **SQLite**, **Plotly**, and **Streamlit**.

> **Reproducible Reconstruction Notice:** Because the original proprietary Agnirava internship dataset is not publicly distributed, this project is documented transparently as a **reproducible reconstruction** built on genuine open datasets (`giswqs/EuroSAT_RGB` on Hugging Face for satellite land-use classification, and multispectral GeoTIFF Red + Near-Infrared imagery for NDVI vegetation vigor analysis).

---

## 2. Problem Statement

Agricultural monitoring from satellite imagery involves two distinct analytical challenges:
1. Identifying what land-cover/land-use type exists in an area (e.g., annual cropland vs. forest, pasture, river, or built-up land).
2. Measuring vegetation vigor across fields to spot low-vegetation (candidate stressed) areas and compute an optimal path from an affected zone to the nearest reachable healthy zone for inspection or resource routing.

Conflating RGB land-use labels with plant disease diagnoses—or computing fake NDVI from ordinary RGB photographs—creates scientifically invalid outputs. This system separates both pipelines rigorously.

---

## 3. Objectives

- Build an end-to-end satellite upload and preprocessing pipeline supporting JPG/PNG and GeoTIFF rasters.
- Train and evaluate a Convolutional Neural Network (CNN) on the genuine **EuroSAT RGB** dataset (`giswqs/EuroSAT_RGB`) with independent train/validation/test splits.
- Compute genuine **NDVI** from multispectral **Red** and **Near-Infrared (NIR)** bands while handling zero denominators, no-data masks, and invalid pixels.
- Segment fields into configurable **Healthy (Green)**, **Moderate (Yellow)**, **Stressed (Red)**, and **Blocked (Grey)** grid zones.
- Implement **Dijkstra's shortest-path algorithm** manually in Python using a min-heap priority queue (`heapq`) to locate the nearest reachable healthy zone.
- Persist analysis records in **SQLite** and export downloadable **CSV** and **PDF** reports.

---

## 4. Proposed Solution

The application decouples land-use classification from vegetation health monitoring while uniting them inside a single interactive Streamlit dashboard:
1. **EuroSAT CNN Pipeline** classifies uploaded satellite RGB tiles into the 10 official EuroSAT land-use classes.
2. **Multispectral NDVI Pipeline** computes `(NIR - RED) / (NIR + RED)` solely on imagery containing Red and NIR bands (including a built-in synthetic 4-band Sentinel-2 demonstration GeoTIFF).
3. **Field Zone & Dijkstra Router** converts the NDVI raster (or a clearly labeled demonstration grid) into a weighted graph and computes the lowest-cost path from a selected stressed cell to the nearest reachable healthy cell.

---

## 5. System Architecture

```mermaid
flowchart TD
    U["User Uploads Satellite Image (JPG/PNG or GeoTIFF)"] --> V["Validation & Preprocessing (src/preprocessing.py)"]
    V -->|"RGB 64x64 Normalized"| CNN["EuroSAT Land-Use CNN (src/cnn_model.py, src/prediction.py)"]
    V -->|"Multispectral Red + NIR Bands"| NDVI["NDVI Vegetation Analysis (src/vegetation_analysis.py)"]
    NDVI --> ZONE["Field Grid Zone Detector (src/healthy_zone.py)"]
    ZONE --> DIJK["Manual Heap-Based Dijkstra Router (src/dijkstra.py)"]
    CNN --> DB["SQLite History Store (database.py)"]
    NDVI --> DB
    ZONE --> DB
    DIJK --> DB
    DB --> UI["Interactive Streamlit Dashboard (app.py & pages/)"]
    DB --> REP["CSV & PDF Report Generator (src/report_generator.py)"]
```

---

## 6. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Language** | Python 3.10 or 3.11 |
| **Deep Learning & ML** | TensorFlow / Keras (CPU-compatible), Scikit-learn |
| **Image & GIS Processing** | OpenCV, Pillow, NumPy, Rasterio (GeoTIFF) |
| **Data & Persistence** | Pandas, SQLite (`sqlite3`) |
| **Algorithm** | Manual Dijkstra Shortest Path (`heapq` priority queue) |
| **Visualization & UI** | Streamlit, Plotly, Matplotlib |
| **Reporting & Testing** | `fpdf2` (PDF), `csv`, Pytest |

---

## 7. Dataset Sources

1. **CNN Land-Use Dataset:** `giswqs/EuroSAT_RGB` via Hugging Face Datasets (`https://huggingface.co/datasets/giswqs/EuroSAT_RGB`), comprising Sentinel-2 RGB patches across 10 land-use classes: `AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, `SeaLake`.
2. **Multispectral Vegetation Data:** Sentinel-2 L2A GeoTIFF imagery containing Red (Band 4) and Near-Infrared (Band 8) bands. A clearly labeled 4-band synthetic GeoTIFF (`data/sample/sample_sentinel2_field_demo.tif`) is automatically generated for offline demonstration.

---

## 8. Dataset Limitations (Scientific Integrity)

- **EuroSAT does NOT contain crop disease labels.** A CNN trained on EuroSAT predicts *land-use/land-cover categories* (such as `AnnualCrop` or `Forest`), not plant pathology.
- **NDVI is NOT a disease diagnosis.** Low NDVI indicates sparse or low-vigor green vegetation, which can stem from bare soil, harvest stage, drought, cloud shadow, or stress—not necessarily a specific disease.
- **No fake NDVI from RGB.** Standard 3-channel JPG/PNG photos lack a Near-Infrared band; the application explicitly blocks NDVI calculation on RGB-only uploads.

---

## 9. CNN Architecture

Defined in `src/cnn_model.py`:
- Input: `(64, 64, 3)` float32 normalized to `[0.0, 1.0]`
- **3 Convolutional Blocks:** `Conv2D (32 -> 64 -> 128)` + `BatchNormalization` + `ReLU` + `MaxPooling2D(2,2)` + `Dropout(0.20 -> 0.25 -> 0.30)`
- `GlobalAveragePooling2D` (keeps parameter count compact for CPU training)
- `Dense(128, activation="relu")` + `Dropout(0.40)`
- Output: `Dense(num_classes, activation="softmax")`
- Compiled with Adam (`lr=1e-3`) and `sparse_categorical_crossentropy`, using `ModelCheckpoint`, `EarlyStopping`, and `ReduceLROnPlateau`.

---

## 10. Image Preprocessing

Implemented in `src/preprocessing.py`:
- Extension and file-size validation (`JPG`, `JPEG`, `PNG`, `TIF`, `TIFF`).
- Safe RGBA/grayscale-to-RGB conversion via Pillow.
- Resizing (`cv2.resize`) and normalization (`[0, 1]` unit scaling or Z-score standardization).
- Raster band cleaning (`preprocess_raster_band`): handles `nodata` markers, `NaN`/`Inf`, and Sentinel-2 DN reflectance scaling (`0–10000 -> 0.0–1.0`).

---

## 11. NDVI Calculation

Implemented in `src/vegetation_analysis.py`:

$$\text{NDVI} = \frac{\text{NIR} - \text{RED}}{\text{NIR} + \text{RED}}$$

- Handles zero denominators (`|NIR + RED| <= 1e-8` -> `NaN`).
- Masks `nodata` and non-finite pixels before computing Mean, Min, Max, Median, and Std NDVI.
- Configurable thresholds categorize pixels into *Low*, *Moderate*, and *High* vegetation signals.

---

## 12. Healthy-Zone Detection

Implemented in `src/healthy_zone.py`:
- Splits the NDVI raster into an `R × C` grid (`DEFAULT_GRID_ROWS = 12`, `DEFAULT_GRID_COLS = 12`).
- Computes each cell's valid-pixel ratio and mean NDVI:
  - **Green (`HEALTHY`)**: `mean_ndvi >= healthy_threshold` (candidate destination)
  - **Yellow (`MODERATE`)**: `stressed_threshold <= mean_ndvi < healthy_threshold`
  - **Red (`STRESSED`)**: `mean_ndvi < stressed_threshold`
  - **Grey (`BLOCKED`)**: Insufficient valid pixels or user-marked obstacle

---

## 13. Dijkstra Algorithm Explanation

Implemented manually from scratch in `src/dijkstra.py` using Python's `heapq` min-heap priority queue:
1. Each non-blocked grid cell `(row, col)` is a node in a weighted graph `G = (V, E)`.
2. Adjacent cells are connected orthogonally (cost `1.0`) and optionally diagonally (cost `sqrt(2)`), scaled by optional zone traversal penalties. Diagonal corner-cutting across two adjacent blocked cells is prevented.
3. Dijkstra expands the lowest-cost unfinalized node from the min-heap and terminates immediately upon finalizing the first `HEALTHY` cell—guaranteeing minimum cumulative route cost.
4. Parent pointers reconstruct the exact cell path from start to nearest healthy destination.
5. Handles empty grids, out-of-bounds starts, blocked starts, missing healthy targets, and completely unreachable targets.

> **Prototype Note:** This is a grid-based route-planning prototype and does not represent GPS navigation or verified terrain traversability.

---

## 14. Database Architecture

Implemented in `database.py` using SQLite (`data/analysis_history.db`):
- Table `analyses` stores `id`, `filename`, `upload_date`, `image_type`, `width`, `height`, `channels`, `predicted_class`, `confidence`, `mean_ndvi`, `min_ndvi`, `max_ndvi`, `healthy_zones_count`, `moderate_zones_count`, `stressed_zones_count`, `blocked_zones_count`, `route_cost`, `cells_traversed`, `start_cell`, `end_cell`, `status`, `notes`, and `report_path`.
- All queries use parameterized `?` placeholders and allow-listed update columns.

---

## 15. Windows PowerShell Installation Steps

Open **Windows PowerShell** inside `Agnirava_Crop_Health_System`:

```powershell
# 1. Verify Python 3.10 or 3.11 is installed
python --version

# 2. Create a virtual environment
python -m venv .venv

# 3. Activate the virtual environment
.\.venv\Scripts\Activate.ps1
# (If script execution is blocked once, run: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass)

# 4. Upgrade pip and install all dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 16. Execution Instructions (Windows PowerShell)

```powershell
# 1. Generate local sample RGB & 4-band Sentinel-2 GeoTIFF demo assets
python -m src.data_loader --create-samples

# 2. Download EuroSAT RGB dataset (choose ONE):
# Option A: Quick CPU development subset (100 images per class = 1,000 images)
python -m src.data_loader --download --dev
# Option B: Full EuroSAT RGB dataset (27,000 images)
python -m src.data_loader --download

# 3. Inspect local dataset
python -m src.data_loader --inspect

# 4. Train and evaluate the CNN (choose ONE):
# Option A: Fast CPU development training (3 epochs)
python -m src.train --dev
# Option B: Full training (15 epochs)
python -m src.train

# 5. Launch the interactive Streamlit dashboard
streamlit run app.py
```

---

## 17. Testing Instructions

Run the complete Pytest suite from the project root:

```powershell
pytest -v
```

Test coverage includes:
- `tests/test_preprocessing.py`: File validation, RGBA conversion, corrupted bytes handling, resizing, normalization, raster nodata masking.
- `tests/test_cnn.py`: CNN forward pass, missing-model error handling, prediction interface & probability distribution sum.
- `tests/test_vegetation.py`: NDVI formula accuracy, zero-denominator handling, band index checks, grid zone segmentation.
- `tests/test_dijkstra.py`: Known shortest paths, multi-target nearest destination selection, blocked barrier detouring, unreachable/invalid/empty grid handling.
- `tests/test_database.py`: SQLite insert, update, query, dashboard summary, and delete lifecycle.

---

## 18. Dashboard Pages & Screenshots Guide

When running `streamlit run app.py`, explore the 11 integrated pages:
1. **Home Dashboard** (`app.py`) — KPIs, SQLite summary charts, recent history.
2. **Satellite Image Upload** — Upload JPG/PNG/GeoTIFF or load built-in samples.
3. **Image Preprocessing** — Interactive resize, normalization, and band inspection.
4. **CNN Image Classification** — EuroSAT land-use prediction & probability chart.
5. **Vegetation Health Analysis** — Multispectral NDVI heatmap, histogram, and statistics.
6. **Healthy-Zone Detection** — Green/Yellow/Red/Grey field grid segmentation.
7. **Dijkstra Route Finder** — Interactive start-cell routing & shortest path overlay.
8. **Model Performance** — Independent test accuracy, F1, confusion matrix, training curves.
9. **Analysis History** — Filter, inspect, and delete SQLite records.
10. **Reports** — Download CSV and PDF reports.
11. **About Project** — Methodology, architecture, and scientific scope.

---

## 19. Limitations

- EuroSAT RGB images are `64×64` Sentinel-2 patches and reflect European land-cover distributions.
- Free-text or ordinary camera photos uploaded by users are outside the EuroSAT training distribution.
- Dijkstra route planning operates on grid cells without terrain slope, property boundaries, or physical obstacle LiDAR surveys.
- True crop disease identification requires ground-truth plant pathology imagery/labels or laboratory confirmation.

---

## 20. Future Scope

- Integrate real cloud-free Sentinel-2 STAC API queries by latitude/longitude bounding box.
- Add transfer learning (e.g., MobileNetV3 / EfficientNet) for higher-resolution land-cover segmentation.
- Incorporate elevation (DEM) slope costs into the Dijkstra edge-weight function.
- Support geospatial polygon exports (GeoJSON / Shapefile) for computed paths.
