# CattleCare AI

**Smart Cattle Health Monitoring & Disease Prediction**

A local-first Streamlit demonstration that screens cattle images for two
categories: Healthy and possible Lumpy Skin Disease. It uses a real trained
TensorFlow/Keras image classifier. It does not ship with fabricated training
data or a pre-trained cattle disease model; prediction remains unavailable
until you supply a correctly labelled dataset and train the model.

> **Veterinary disclaimer:** This is a preliminary image-screening aid, not a
> medical diagnosis. Image quality and training-data coverage affect results.
> Consult a veterinarian about animal health concerns. No medicines or doses
> are recommended by this application.

## Features

- Streamlit dashboard, image preview and prediction result/confidence.
- CNN training by default, with optional MobileNetV2 transfer learning.
- Separate train, validation and test folders; reports test accuracy, macro
  precision, recall, F1-score, per-class results and a confusion matrix.
- SQLite prediction history with search, category/date filtering, deletion and
  clear-history confirmation. Uploaded image bytes are stored locally too.
- Actual-history analytics, test metrics, English/Kannada/Hindi UI strings and
  browser speech output where a matching voice is installed.
- Lumpy Skin Disease screening guidance with vet-directed supportive-care
  information and opt-in nearby veterinary office search.
- Responsive green-and-white theme and general disease-awareness information.

## Requirements

- Python 3.10–3.12 (TensorFlow support varies by platform and Python version;
  Python 3.11 is a good starting choice).
- A computer able to install TensorFlow. Training MobileNetV2 downloads the
  official ImageNet weights the first time and requires internet access.
- Properly labelled cattle images. This repository intentionally does not
  contain sample or generated training images.

## Setup in VS Code (Windows PowerShell)

Run these commands from the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell prevents environment activation, either use a terminal where
activation is permitted or invoke the environment directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Dataset preparation

Get ethically and legally usable images from a veterinary university,
government animal-health service, or established research dataset. Confirm the
labels with a qualified source and check the dataset licence/terms. The
application cannot verify labels or clinical diagnoses for you.

Organize JPG, JPEG and PNG images like this:

```text
dataset/
├── train/
│   ├── Healthy/
│   └── Lumpy_Skin_Disease/
├── validation/
│   ├── Healthy/
│   └── Lumpy_Skin_Disease/
└── test/
    ├── Healthy/
    └── Lumpy_Skin_Disease/
```

The class folder spelling and capitalization must match exactly. Keep every
animal, farm visit, burst/sequence and near-duplicate capture in only one split
to avoid leakage. Set aside the test split before model experimentation;
validation informs training, while test is used for final evaluation. Include
diverse breeds, backgrounds, lighting and disease stages where available.
There is no promised minimum sample count or accuracy; more representative,
expert-verified examples generally help, but performance must be measured on
your own held-out test data.

## Train and evaluate

From the project root with the virtual environment active:

```powershell
# Train the baseline CNN
python -m src.train_model --architecture cnn --epochs 15 --batch-size 32

# Or train using MobileNetV2 transfer learning
python -m src.train_model --architecture mobilenetv2 --epochs 15 --batch-size 32

# Re-run evaluation independently on the test split
python -m src.evaluation
```

Training requires non-empty `train`, `validation` and `test` class folders.
The script stops with a clear error if those real images are missing. It writes:

- `model/cattle_model.keras` — trained model.
- `model/metadata.json` — class order and exact preprocessing configuration.
- `model/training_history.json` — training/validation metric history.
- `model/evaluation.json` — metrics measured on `dataset/test`.
- `model/confusion_matrix.png` — held-out test confusion matrix.

Metrics are not available before training and testing. A test set that is very
small or not independent can give misleading results. The model confidence is
not a calibrated probability of disease and should not be used to make
treatment decisions.

## Train a separate model from tabular CSV data

The image model above requires cattle photos. A CSV containing environmental
and location variables with a `lumpy` target can instead train a separate
tabular association model; it does not analyze photos or diagnose an
individual animal. For the supplied dataset, run this from the project root:

```powershell
python -m src.train_tabular_model --csv "C:\Users\mpbip\Downloads\7pyhbzb2n9-1\Lumpy skin disease data.csv"
```

The script removes exact duplicate rows, excludes `region`, `country` and
`reportingDate` because their missing-value pattern reveals the target in this
CSV, and evaluates on geographically held-out coordinate blocks. It writes
`model/lumpy_risk_model.joblib`, `model/tabular_evaluation.json` and
`model/tabular_metadata.json`. These outputs are for a separate tabular model;
the **CSV Risk Prediction** page can score CSV rows that contain the required
model feature columns. The **Disease Prediction** photo page continues to
require the trained Keras photo model. The tabular score is not a diagnosis.

When a prediction suggests Lumpy Skin Disease, the app provides conservative
isolation and care guidance and can search OpenStreetMap listings for nearby
veterinary offices. The user must enter a town, district or postal code; that
location is sent to OpenStreetMap's Nominatim and Overpass services only after
the user requests a search. Listings and phone numbers may be incomplete or
outdated, so call to verify. The app does not diagnose disease or prescribe
medicines or doses; treatment decisions belong to a veterinarian.

## Run the application

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit. The model must exist before the
prediction page can analyze an image. History and uploaded image copies live in
`database/cattlecare.db` and remain on the local machine. Use Prediction History
or Settings to remove stored records.

## Project layout

```text
app.py
src/
  analytics.py
  database.py
  evaluation.py
  predict.py
  preprocessing.py
  train_model.py
  translations.py
dataset/                  # Empty labelled split folders; add your own data
model/                    # Model and evaluation artifacts created by training
database/                 # Local SQLite history created at first app launch
assets/cattle_images/     # Optional project-owned images
styles/custom.css
requirements.txt
```

## Troubleshooting

- **Dataset split/class missing:** Check folder names and add supported images
  to all six class folders.
- **TensorFlow installation fails:** Confirm your Python version and platform
  are supported by the selected TensorFlow release; try a clean Python 3.11
  virtual environment.
- **Windows blocks TensorFlow's native DLL:** The dashboard can still open, but
  model training and predictions require an administrator to approve the
  TensorFlow runtime under the device's Application Control policy.
- **Prediction reports no model:** Run training successfully first and verify
  both `model/cattle_model.keras` and `model/metadata.json` exist.
- **Transfer-learning download fails:** Use the CNN option or retry
  MobileNetV2 training with internet access so Keras can fetch its pretrained
  ImageNet weights.
- **Poor or inconsistent results:** Review the labels, animal-level split,
  class balance, test-set size, image quality and confusion matrix. Do not
  interpret the model as a clinical diagnosis.

## Verification

```powershell
python -m compileall app.py src
python -m src.train_model --help
python -m src.evaluation --help
```

For a full functional check, populate the dataset with verified images, train,
run test evaluation, start Streamlit, and make a prediction with a cattle
image. Do not report performance numbers until they are generated from your
own held-out test data.
