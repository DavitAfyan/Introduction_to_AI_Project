import os

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tqdm import tqdm

from model_xgb import extract_hog_features, build_xgb_model, save_model

IMAGE_SIZE = 30
DATA_DIR = "../data"
MODEL_DIR = "xgb_model"
MODEL_PATH = os.path.join(MODEL_DIR, "gtsrb_xgb.pkl")


def load_images_from_csv(csv_path: str, data_dir: str, image_size: int) -> tuple:
    df = pd.read_csv(csv_path)
    images = []
    labels = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Loading {os.path.basename(csv_path)}"):
        img_path = os.path.join(data_dir, row["Path"])
        img = Image.open(img_path).convert("RGB").resize((image_size, image_size))
        images.append(np.array(img) / 255.0)
        labels.append(int(row["ClassId"]))
    return np.array(images), np.array(labels)


def main():
    np.random.seed(42)

    print("Loading training data...")
    train_images, train_labels = load_images_from_csv(
        os.path.join(DATA_DIR, "Train.csv"), DATA_DIR, IMAGE_SIZE
    )

    print("Extracting HOG features from training data...")
    train_features = extract_hog_features(train_images, IMAGE_SIZE)

    X_train, X_val, y_train, y_val = train_test_split(
        train_features, train_labels, test_size=0.2, random_state=42, stratify=train_labels
    )

    print(f"Train samples: {len(X_train)}, Val samples: {len(X_val)}")
    print(f"Feature vector size: {X_train.shape[1]}")

    model = build_xgb_model(n_classes=43)

    print("Training XGBoost model...")
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

    val_preds = model.predict(X_val)
    val_acc = accuracy_score(y_val, val_preds)
    print(f"Validation accuracy: {val_acc:.4f}")

    print("Loading test data...")
    test_images, test_labels = load_images_from_csv(
        os.path.join(DATA_DIR, "Test.csv"), DATA_DIR, IMAGE_SIZE
    )

    print("Extracting HOG features from test data...")
    test_features = extract_hog_features(test_images, IMAGE_SIZE)

    test_preds = model.predict(test_features)
    test_acc = accuracy_score(test_labels, test_preds)
    print(f"Test accuracy: {test_acc:.4f}")

    save_model(model, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")

    results = pd.DataFrame([{"val_acc": val_acc, "test_acc": test_acc}])
    results_path = os.path.join(MODEL_DIR, "xgb_test_results.csv")
    results.to_csv(results_path, index=False)
    print(f"Results saved to: {results_path}")


if __name__ == "__main__":
    main()
