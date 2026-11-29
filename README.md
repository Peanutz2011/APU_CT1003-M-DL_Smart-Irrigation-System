# Integrated Multi-Modal Deep Learning Framework for Smart Irrigation System

Traditional irrigation techniques rely on subjective visual inspection and monitoring, leading to limited coverage, inefficient water usage and delayed decision-making. In recent years, the integration of information from various sources are explored by researchers to develop more precise irrigation system. In this project, non-relational datasets were used for water stress image classification and temporal soil moisture prediction to predict irrigation need. 

An end-to-end deep-learning project for monitoring maize crop conditions and estimating soil moisture. The project combines:

- A CNN image classifier that labels uploaded maize crop images as **Drought** or **Watered**.
- A 1D CNN-LSTM time-series model that predicts soil moisture from recent sensor telemetry.
- A Streamlit dashboard that combines both outputs with a configurable moisture threshold to recommend whether irrigation is needed.
- Jupyter notebooks for data exploration, model development, hyperparameter tuning, evaluation, and YOLO data/model generation.

The main application is in `streamlit_app.py`. It uses the included trained models and preprocessing objects:

| File | Purpose |
|---|---|
| `image_classification_CNN.keras` | Crop image drought/watered classifier |
| `SM prediction_1D CNN LSTM.keras` | Soil-moisture forecast model |
| `sensor_scaler.pkl` | Feature scaler for the 24-row sensor lookback |
| `SM_scaler.pkl` | Target moisture scaler used to restore predicted values |

This project uses two datasets across different tasks:

| Dataset | Modality | Source | Size & Coverage | Reference |
| :--- | :--- | :--- | :--- | :--- |
| **Dataset 1 (Plant Stress Images)** | Image | Zenodo (`zenodo.org`) | 5,255 images of drought-stressed and watered maize plants | Banerjee et al. (2024) |
| **Soil Moisture Prediction Dataset** | Tabular / Time-Series | Mendeley Data (Edge IoT smart irrigation testbed) | 30-minute environmental sensor readings over 20 days | Howlader & Priyanka (2026) |

### 1. Maize Plant Stress Image Dataset (`Dataset 1`)
* **Source:** [Zenodo](https://zenodo.org/)
* **Contents:** 5,255 images of drought-stressed and watered maize plants.
* **Citation:** Banerjee et al. (2024).

### 2. Soil Moisture Prediction Sensor Dataset
* **Source:** Mendeley Data (collected from a smart home gardening irrigation testbed using an edge IoT platform).
* **Contents:** Environmental sensor measurements logged at 30-minute intervals over a 20-day collection period for LSTM-based predictive irrigation.
* **Citation:** Howlader, M. N., & Priyanka, F. T. (2026). *Environmental Sensor Dataset for LSTM-Based Predictive Irrigation in Smart Home Gardening Using Edge IoT*. Mendeley Data.

## Project Features

- Upload a maize crop image in JPG format.
- Upload sensor telemetry in CSV format.
- Resize and normalize crop images before CNN inference.
- Encode the sensor `Time` field as sine and cosine values.
- Prepare the latest 24 sensor records as a CNN-LSTM lookback window.
- Recommend irrigation when the crop is classified as drought or the predicted moisture is below 65%.
- Display the crop classification, model confidence, predicted moisture, and data used for prediction.

## Repository Layout

```text
.
|-- streamlit_app.py                 # Main Streamlit dashboard
|-- image_classification_CNN.keras   # Trained image classifier
|-- SM prediction_1D CNN LSTM.keras  # Trained soil-moisture model
|-- sensor_scaler.pkl                # Fitted sensor feature scaler
|-- SM_scaler.pkl                    # Fitted moisture target scaler
|-- Edge_IoT_Predictive_Irrigation_Dataset.csv
|-- dataset.yaml                     # Example YOLO dataset configuration
|-- best.pt                          # Trained YOLO weights
|-- yolov8s.pt                       # YOLOv8 base weights
|-- runs/detect/train/               # YOLO training results
|-- roboflow_annotations/            # Roboflow maize detection export
|-- sample_for app testing/          # Example sensor CSV uploads
|-- *.ipynb                          # Experiment, training, and EDA notebooks
|-- archive/                         # Archived experiments and sample Tkinter app
```

## Prerequisites

- Windows 10/11, macOS, or Linux
- Python 3.10 or 3.11
- `pip` and `venv`
- Jupyter Notebook or JupyterLab for the notebooks
- At least 4 GB RAM; 8 GB or more is recommended
- A JPG crop image and a CSV containing at least 24 rows for soil-moisture prediction

TensorFlow and the scientific Python packages should be installed in a dedicated virtual environment.

## Installation

1. Open a terminal and change to the project root:

```powershell
cd "provide file path..."
```

2. Create a virtual environment:

```powershell
py -3.11 -m venv .venv
```

3. Activate it:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Windows Command Prompt
.venv\Scripts\activate.bat

# macOS/Linux
source .venv/bin/activate
```

4. Install the dashboard and notebook dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If TensorFlow installation does not match the active Python version, verify the interpreter with:

```powershell
python --version
python -m pip --version
python -m pip check
```

## Environment Variables

The main Streamlit application does not require API keys, secrets, or environment variables.

All model and scaler paths are relative to the project root. Start the application from the project directory so it can load:

```text
image_classification_CNN.keras
SM prediction_1D CNN LSTM.keras
sensor_scaler.pkl
SM_scaler.pkl
```

The YOLO notebooks and scripts may use locally stored datasets or Roboflow exports. Configure dataset paths inside the relevant notebook or YAML file when changing the repository location.

## Running the Dashboard

From the project root, run:

```powershell
streamlit run streamlit_app.py
```

Streamlit normally opens a local URL similar to:

```text
http://localhost:8501
```

### Use the Application

1. Upload a maize crop image using the JPG uploader.
2. Upload a sensor CSV containing at least 24 records.
3. Select **Execute Analysis**.
4. Review the irrigation recommendation and the detailed model outputs.

The app applies this current rule:

- Irrigation is recommended if the image is classified as **Drought**, or
- the predicted soil moisture is below **65.0%**.

Change `MOISTURE_THRESHOLD` in `streamlit_app.py` to adjust the moisture threshold.

## Sensor CSV Format

The following columns are required:

| Column | Example | Description |
|---|---|---|
| `Soil_Moisture_pct` | `63.7` | Soil moisture percentage |
| `Time` | `10:30` | Time in `HH:MM` format |
| `Temperature_C` | `32.8` | Temperature in degrees Celsius |
| `Humidity_pct` | `66` | Relative humidity percentage |
| `Light_Intensity` | `822` | Ambient light measurement |

The other columns in the provided dataset, such as `Timestamp`, `Day`, and `Pump_Status`, are optional for this app.

Example:

```csv
Timestamp,Day,Time,Temperature_C,Humidity_pct,Soil_Moisture_pct,Light_Intensity,Pump_Status
20/4/2026 2:00,20,2:00,25,88,63.6,0,0
4/4/2026 8:30,4,8:30,28.7,73,63.7,583,0
5/4/2026 15:30,5,15:30,33.2,65,63.7,527,0
```

The app converts `Time` to sine/cosine features and uses the final 24 rows of the uploaded CSV as the model lookback. The uploaded rows should therefore place the most recent telemetry last.

Example sensor files are available in `sample_for app testing/`:

- `sample_sensor_telemetry.csv`
- `sample_sensor_telemetry_v2.csv`
- `sample_sensor_telemetry_v3.csv`

## Using the Notebooks

Start Jupyter from the project root:

```powershell
jupyter lab
```

Useful notebook groups include:

- `soilmoisture_datasets_EDA.ipynb` - soil-moisture dataset preparation and exploration.
- `soilmoisture_multivar_1D-CNN LSTM.ipynb` - multivariate 1D CNN-LSTM modelling.
- `soilmoisture_multivar_1D-CNN LSTM with attention.ipynb` - attention-based variant.
- `maize img classification_CNN.ipynb` - maize image CNN experiments.
- `maize_detection_model generator.ipynb` - YOLO maize detection model workflow.
- `generate_yoloimages.ipynb` - YOLO image/data preparation workflow.

Open a notebook and select a Python kernel associated with the project virtual environment.

## Running Utility Scripts

The image dimension helper can be run after updating `DATA_ROOT` and `folder_path` in `checkfilesize.py`:

```powershell
python checkfilesize.py
```

The Tkinter demonstration in `archive/app.py` is not part of the irrigation dashboard:

```powershell
python archive/app.py
```

## Troubleshooting

### Model or scaler file not found

Run the dashboard from the project root. TensorFlow model loading and `joblib` scaler loading use relative paths.

### CSV format error

Ensure the required five columns exist and that `Time` uses `H:MM` or `HH:MM`, for example `8:30` or `10:30`. The file must contain at least 24 rows.

### Image upload error

The uploader accepts `.jpg` only. JPEG files using another filename extension should be saved with a `.jpg` extension.

### TensorFlow or package import error

Confirm that the virtual environment is activated and that TensorFlow, Streamlit, pandas, NumPy, Pillow, scikit-learn, and joblib are installed in that environment:

```powershell
python -m pip show tensorflow streamlit pandas numpy pillow scikit-learn joblib
```

### Streamlit reports missing input

Upload both an image and a sensor CSV before selecting **Execute Analysis**.
