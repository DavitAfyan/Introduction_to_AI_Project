import torch
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score)

import matplotlib.pyplot as plt
import seaborn as sns

from data import GTSRBDataModule, CLASS_NAMES
from model import SimpleCNN

data_dir = "../data" 
dm = GTSRBDataModule(data_dir=data_dir, batch_size=64, image_size=30)
dm.setup("test")
test_loader = dm.test_dataloader()


ckpt_path = "lightning_logs/version_13/gtsrb_simple.ckpt"
model = SimpleCNN.load_from_checkpoint(ckpt_path)
model.eval()
model.freeze()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

all_preds = []
all_targets = []

with torch.no_grad():
    for x, y in test_loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        preds = torch.argmax(logits, dim=1)
        all_preds.append(preds.cpu())
        all_targets.append(y.cpu())

all_preds = torch.cat(all_preds).numpy()
all_targets = torch.cat(all_targets).numpy()

# Metrics 
acc = accuracy_score(all_targets, all_preds)
print(f"Test accuracy: {acc:.4f}")

target_names = [CLASS_NAMES[i] for i in range(len(CLASS_NAMES))]
print(
    classification_report(
        all_targets,
        all_preds,
        target_names=target_names,
        digits=4
    )
)

cm = confusion_matrix(all_targets, all_preds)
class_ids = list(range(cm.shape[0]))

plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, xticklabels=class_ids, yticklabels=class_ids)
plt.xlabel("Predicted ClassId")
plt.ylabel("True ClassId")
plt.title("Confusion Matrix: CNN on GTSRB")
plt.tight_layout()
plt.savefig("cnn_confusion_matrix.png", dpi=200)
plt.close()