# GTSRB Road Sign Classification

Two models are implemented: a simple CNN (PyTorch Lightning) and an XGBoost classifier (HOG features).

The `data/` folder and both requirements files live at the repo root. Each model is run from within its own folder.

---

## Setup

### Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements_lin.txt
```

### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements_win.txt
```

---

## Download dataset

```bash
mkdir data
```

```bash
curl -L -o ./data/gtsrb.zip https://www.kaggle.com/api/v1/datasets/download/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign
```

Linux:
```bash
unzip ./data/gtsrb.zip -d data
```

Windows:
```powershell
tar -xf .\data\gtsrb.zip -C data
```

---

## CNN model

```bash
cd CNN
```

### Train

```bash
python3 main.py
```

Default: 30 epochs, batch size 256.

### Evaluate (precision, recall, F1, confusion matrix)

```bash
python3 evaluate_cnn.py
```

### Example: test a specific image using a checkpoint

```bash
python3 predict.py --image_path "../data/Test/00723.png" --checkpoint lightning_logs/version_13/gtsrb_simple.ckpt
```

### Plot training curves

Edit the `csv_path` version number in `plot.py` to match your run, then:

```bash
python3 plot.py
```

---

## XGBoost model

```bash
cd Xgboost
```

Features are extracted using HOG (Histogram of Oriented Gradients) on 30x30 RGB images.
The model is saved as a pickle file under `xgb_model/`.

### Train

```bash
python3 train_xgb.py
```

Trains on the same train/val split (80/20, stratified, seed 42) used by the CNN.
Prints validation and test accuracy, saves `xgb_model/gtsrb_xgb.pkl`.

### Evaluate (precision, recall, F1, confusion matrix)

```bash
python3 evaluate_xgb.py
```

Saves `xgb_confusion_matrix.png`.

### Example: test a specific image

```bash
python3 predict_xgb.py --image_path "../data/Test/00723.png"
```

Optional: `--model_path xgb_model/gtsrb_xgb.pkl`