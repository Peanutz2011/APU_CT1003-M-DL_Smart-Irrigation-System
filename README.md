# Integrated Multi-Modal Deep Learning Framework for Smart Irrigation System

This project implements an integrated, multi-modal deep-learning prototype for maize irrigation decisions. It combines a crop-image classifier with a time-series soil-moisture predictor and presents both outputs in a Streamlit dashboard.

The dashboard can:

- Classify a maize image as **Drought** or **Watered**
- Predict soil moisture from the latest 24 rows of sensor telemetry
- Recommend irrigation when the image indicates drought or predicted moisture is below a configurable threshold
- Display model confidence, the predicted moisture percentage, and the sensor rows used for inference

## Project Components

| Component | Purpose | Main files |
|---|---|---|
| Streamlit application | Upload inputs and run late-fusion inference | [`streamlit_app.py`](streamlit_app.py) |
| Plant image classifier | Resizes images to `224 x 168` and predicts drought or watered | [`image_classification_CNN.keras`](image_classification_CNN.keras) |
| Soil-moisture model | Uses a 24-step sensor lookback for CNN-LSTM prediction | [`SM prediction_1D CNN LSTM.keras`](SM%20prediction_1D%20CNN%20LSTM.keras) |
| Sensor preprocessing | Scales the six model features | [`sensor_scaler.pkl`](sensor_scaler.pkl) |
| Moisture output scaling | Converts model output back to percentage moisture | [`SM_scaler.pkl`](SM_scaler.pkl) |
| Model experiments | EDA and alternative image/time-series architectures | `*.ipynb` files |

## Repository Structure

```text
.
├── README.md                                 # Project overview, setup, configuration, and usage documentation
├── requirements.txt                          # Python packages for the dashboard and model-development notebooks
├── streamlit_app.py                          # Streamlit entry point for image upload, sensor upload, inference, and irrigation decisions
├── image_classification_CNN.keras            # Trained binary maize crop classifier for drought versus watered states
├── SM prediction_1D CNN LSTM.keras           # Trained 24-step 1D CNN-LSTM soil-moisture prediction model
├── sensor_scaler.pkl                         # Fitted feature scaler for the six soil-moisture model inputs
├── SM_scaler.pkl                             # Fitted target scaler that converts model output back to moisture percentage
├── soil moisture prediction/
│   ├── Edge_IoT_Predictive_Irrigation_Dataset.csv
│   │                                         # 960-row edge-IoT sensor dataset with timestamp, weather, light, moisture, and pump fields
│   ├── soilmoisture_datasets_EDA.ipynb       # Exploratory data analysis and preprocessing experiments
│   ├── soilmoisture_multivar_1D-CNN LSTM.ipynb
│   │                                         # Multivariate 1D CNN-LSTM soil-moisture experiment
│   ├── soilmoisture_multivar_1D-CNN LSTM with attention.ipynb
│   │                                         # Attention-enhanced multivariate 1D CNN-LSTM experiment
│   ├── soilmoisture_multivar_LSTM_v2.ipynb   # Multivariate LSTM comparison model
│   └── soilmoisture_multivar_XGBoost_v2.ipynb
│                                             # XGBoost regression comparison model
├── maize img classification/
│   ├── maize img classification_CNN.ipynb    # Custom 2D CNN maize drought/watered image classifier
│   ├── maize img classification_MobileNetV2.ipynb
│   │                                         # MobileNetV2 transfer-learning maize image classifier
│   ├── maize img classification_YOLO_CNN.ipynb
│   │                                         # YOLOv8-assisted maize image preprocessing combined with a CNN classifier
│   └── YOLO training/
│       ├── maize_detection_model generator.ipynb
│       │                                     # Notebook for generating and training a YOLO maize detection model
│       ├── best.pt                           # Fine-tuned YOLO maize-detection weights
│       ├── yolov8s.pt                        # Base YOLOv8s pretrained weights used for transfer learning
│       └── roboflow_annotations/
│           ├── README.roboflow.txt           # Roboflow export details and dataset provenance
│           ├── data.yaml                     # YOLO dataset paths, maize class count, and class names
│           ├── train/                        # YOLO training JPEG images and bounding-box label files
│           ├── valid/                        # YOLO validation JPEG images and bounding-box label files
│           ├── test/                         # YOLO test JPEG images and bounding-box label files
│           ├── train/labels.cache            # Cached Ultralytics metadata for the training split
│           └── valid/labels.cache            # Cached Ultralytics metadata for the validation split
└── sample_for app testing/
    ├── sample_sensor_telemetry.csv            # 24-row-or-longer sensor sample for testing CSV upload and moisture prediction
    ├── pic_2020-10-14T10_39_39_388Z_000775.jpg
    │                                         # Example maize crop image for testing crop-image classification
    ├── pic_2020-10-15T10_10_19_020Z_000575.jpg
    │                                         # Example maize crop image for testing crop-image classification
    ├── pic_2020-10-16T10_10_19_105Z_000403.jpg
    │                                         # Example maize crop image for testing crop-image classification
    └── pic_2020-10-16T10_10_19_105Z_000485.jpg
                                              # Example maize crop image for testing crop-image classification
```

## Prerequisites

- Windows, macOS, or Linux
- Python 3.10 or 3.11
- `pip` and `venv`
- JupyterLab for notebook work
- A camera image or `.jpg` test image
- A sensor CSV containing at least 24 records

TensorFlow support varies by operating system and Python version. Python 3.11 is the default recommendation for the supplied environment.

## Setup

### 1. Clone and enter the repository

```powershell
git clone https://github.com/Peanutz2011/APU_CT1003-M-DL_Smart-Irrigation-System.git
cd APU_CT1003-M-DL_Smart-Irrigation-System
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
```

macOS/Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The dependency manifest includes Streamlit, TensorFlow/Keras, pandas, NumPy, Matplotlib, Pillow, scikit-learn, Joblib, JupyterLab, OpenCV, Keras Tuner, Ultralytics, Seaborn, and XGBoost.

## Running the Dashboard

Start Streamlit from the repository root:

```bash
streamlit run streamlit_app.py
```

Then open the URL printed by Streamlit, normally `http://localhost:8501`.

The application loads the trained models and scalers relative to the process working directory. Start it from the repository root so the following paths resolve correctly:

- `image_classification_CNN.keras`
- `SM prediction_1D CNN LSTM.keras`
- `sensor_scaler.pkl`
- `SM_scaler.pkl`

## Dashboard Usage

1. Upload a maize crop image in `.jpg` format.
2. Upload a sensor telemetry CSV.
3. Select **Execute Analysis**.
4. Review:
   - Crop class and image-model confidence
   - Predicted soil-moisture percentage
   - Irrigation recommendation
   - The latest 24 processed sensor rows

Irrigation is recommended if either condition is true:

- The crop image is classified as **Drought**
- Predicted soil moisture is below the configured threshold

The current threshold is `65.0%` and is defined in `streamlit_app.py`:

```python
MOISTURE_THRESHOLD = 65.0
```

## Sensor CSV Configuration

The dashboard requires these five columns:

| Column | Format | Example |
|---|---|---|
| `Soil_Moisture_pct` | Numeric percentage | `63.7` |
| `Time` | `HH:MM` or `H:MM` | `10:30` |
| `Temperature_C` | Numeric Celsius | `32.8` |
| `Humidity_pct` | Numeric percentage | `66` |
| `Light_Intensity` | Numeric value | `822` |

Example:

```csv
Timestamp,Day,Time,Temperature_C,Humidity_pct,Soil_Moisture_pct,Light_Intensity,Pump_Status
2/4/2026 2:00,2,2:00,25,87,64.6,0,0
2/4/2026 2:30,2,2:30,25,85,64.5,0,0
```

Additional columns are allowed. The app:

1. Converts `Time` into sine and cosine features
2. Sorts no data itself, so CSV rows should already be ordered oldest to newest
3. Selects the final 24 rows as the lookback window
4. Applies `sensor_scaler.pkl`
5. Inverts the moisture prediction with `SM_scaler.pkl`

Example test files are in [`sample_for app testing/`](sample_for%20app%20testing/).

## Data and Datasets

### Maize plant-stress images

The image notebooks use maize plant images labelled as **drought** or **watered**. The source cited in the notebooks is Zenodo dataset `10991581`.

Image experiments include:

- [`maize img classification_CNN.ipynb`](maize%20img%20classification/maize%20img%20classification_CNN.ipynb): custom 2D CNN
- [`maize img classification_MobileNetV2.ipynb`](maize%20img%20classification/maize%20img%20classification_MobileNetV2.ipynb): MobileNetV2 baseline
- [`maize img classification_YOLO_CNN.ipynb`](maize%20img%20classification/maize%20img%20classification_YOLO_CNN.ipynb): YOLOv8-assisted preprocessing plus CNN

The YOLO export under [`maize img classification/YOLO training/roboflow_annotations/`](maize%20img%20classification/YOLO%20training/roboflow_annotations/) contains 64 annotated images, train/validation/test splits, labels in YOLO format, and [`data.yaml`](maize%20img%20classification/YOLO%20training/roboflow_annotations/data.yaml).

### Soil-moisture telemetry

[`Edge_IoT_Predictive_Irrigation_Dataset.csv`](soil%20moisture%20prediction/Edge_IoT_Predictive_Irrigation_Dataset.csv) contains 960 rows and eight columns. The sensor-data notebooks cover EDA, univariate and multivariate LSTM/CNN-LSTM models, attention, and XGBoost comparisons.

## Notebook Usage

Start JupyterLab from the repository root:

```bash
jupyter lab
```

Choose the virtual environment's Python kernel. The notebooks use paths that may be written for their original workspace, so update dataset or model paths inside the relevant notebook if the repository is moved.

## Configuration

There are no required environment variables or API keys for the dashboard.

Application settings are currently code-based:

| Setting | Location | Default |
|---|---|---|
| Irrigation moisture threshold | `streamlit_app.py` | `65.0%` |
| Sensor lookback length | `streamlit_app.py` | `24` rows |
| Image input size | `streamlit_app.py` | `224 x 168` |
| CNN class mapping | `streamlit_app.py` | `>= 0.5` = Watered; otherwise Drought |
| Model/scaler paths | `streamlit_app.py` | Relative to repository root |

Change these values before running if the trained models or decision rule require different settings.

## Troubleshooting

### TensorFlow cannot import or load

Verify the active interpreter and package compatibility:

```bash
python --version
python -m pip show tensorflow keras
python -m pip check
```

Use an activated virtual environment and Python 3.10 or 3.11.

### Model or scaler file is not found

Run:

```bash
streamlit run streamlit_app.py
```

from the repository root. Relative model and scaler paths are resolved from the current working directory.

### Missing required CSV column

The CSV must contain `Soil_Moisture_pct`, `Time`, `Temperature_C`, `Humidity_pct`, and `Light_Intensity`. `Timestamp`, `Day`, and `Pump_Status` are optional for dashboard inference.

### Insufficient telemetry

Provide at least 24 rows. The app uses the last 24 records and assumes that the newest record is the final row.

### Image upload is rejected

The dashboard uploader accepts `.jpg` files only. Convert another image format to JPEG before uploading.

### Inference fails after upload

Confirm that:

- Both image and CSV are uploaded
- Numeric sensor columns contain only numeric values
- `Time` values follow `H:MM` or `HH:MM`
- The CSV has at least 24 rows
- All model and scaler files are present in the repository root
