import argparse
import torch
from PIL import Image
from torchvision import transforms

from data import CLASS_NAMES
from model import SimpleCNN


def predict_image(image_path, checkpoint_path, image_size=30):
    model = SimpleCNN.load_from_checkpoint(checkpoint_path)
    model.eval()
    model.freeze()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])

    image = Image.open(image_path).convert("RGB")
    x = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_idx].item()

    print("Predicted class id:", pred_idx)
    print("Predicted sign:", CLASS_NAMES[pred_idx])
    print(f"Confidence: {confidence:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="lightning_logs/version_13/gtsrb_simple.ckpt",
    )
    args = parser.parse_args()

    predict_image(args.image_path, args.checkpoint)