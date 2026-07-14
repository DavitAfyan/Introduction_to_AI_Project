import argparse

import numpy as np
from PIL import Image

from model_xgb import CLASS_NAMES, extract_hog_features, load_model

IMAGE_SIZE = 30
DEFAULT_MODEL_PATH = "xgb_model/gtsrb_xgb.pkl"


def predict_image(image_path: str, model_path: str, image_size: int = IMAGE_SIZE) -> None:
    model = load_model(model_path)

    img = Image.open(image_path).convert("RGB").resize((image_size, image_size))
    img_array = np.array(img) / 255.0

    features = extract_hog_features(np.array([img_array]), image_size)

    probs = model.predict_proba(features)[0]
    pred_idx = int(np.argmax(probs))
    confidence = probs[pred_idx]

    print(f"Predicted class id: {pred_idx}")
    print(f"Predicted sign:     {CLASS_NAMES[pred_idx]}")
    print(f"Confidence:         {confidence:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    predict_image(args.image_path, args.model_path)
