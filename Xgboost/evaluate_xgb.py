import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm

from model_xgb import CLASS_NAMES, extract_hog_features, load_model

IMAGE_SIZE = 30
DATA_DIR = "../data"
MODEL_PATH = "xgb_model/gtsrb_xgb.pkl"


def load_images_from_csv(csv_path: str, data_dir: str, image_size: int) -> tuple:
    df = pd.read_csv(csv_path)
    images = []
    labels = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Loading test images"):
        img_path = os.path.join(data_dir, row["Path"])
        img = Image.open(img_path).convert("RGB").resize((image_size, image_size))
        images.append(np.array(img) / 255.0)
        labels.append(int(row["ClassId"]))
    return np.array(images), np.array(labels)


def main():
    print("Loading test data...")
    test_images, test_labels = load_images_from_csv(
        os.path.join(DATA_DIR, "Test.csv"), DATA_DIR, IMAGE_SIZE
    )

    print("Extracting HOG features...")
    test_features = extract_hog_features(test_images, IMAGE_SIZE)

    print(f"Loading model from: {MODEL_PATH}")
    model = load_model(MODEL_PATH)

    preds = model.predict(test_features)

    acc = accuracy_score(test_labels, preds)
    print(f"Test accuracy: {acc:.4f}")

    target_names = [CLASS_NAMES[i] for i in range(len(CLASS_NAMES))]
    print(classification_report(test_labels, preds, target_names=target_names, digits=4))

    cm = confusion_matrix(test_labels, preds)
    class_ids = list(range(cm.shape[0]))

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, xticklabels=class_ids, yticklabels=class_ids)
    plt.xlabel("Predicted ClassId")
    plt.ylabel("True ClassId")
    plt.title("Confusion Matrix: XGBoost on GTSRB")
    plt.tight_layout()
    plt.savefig("xgb_confusion_matrix.png", dpi=200)
    plt.close()
    print("Saved: xgb_confusion_matrix.png")


if __name__ == "__main__":
    main()
