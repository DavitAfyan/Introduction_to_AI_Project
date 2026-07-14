import pandas as pd
import matplotlib.pyplot as plt

csv_path = "lightning_logs/version_13/metrics.csv"

df = pd.read_csv(csv_path)

train = (
    df.dropna(subset=["train_loss_epoch", "train_acc_epoch"], how="all")
      .groupby("epoch")[["train_loss_epoch", "train_acc_epoch"]]
      .mean()
      .reset_index()
      .rename(columns={"train_loss_epoch": "train_loss", "train_acc_epoch": "train_acc"})
)

val = (
    df.dropna(subset=["val_loss", "val_acc"])[["epoch", "val_loss", "val_acc"]]
      .drop_duplicates(subset=["epoch"])
)

merged = pd.merge(train, val, on="epoch")

print(merged)

plt.figure()
plt.plot(merged["epoch"], merged["train_loss"], label="train_loss")
plt.plot(merged["epoch"], merged["val_loss"], label="val_loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss Curve")
plt.legend()
plt.grid(True)
plt.savefig("loss_curve.png", dpi=150)
plt.close()

plt.figure()
plt.plot(merged["epoch"], merged["train_acc"], label="train_acc")
plt.plot(merged["epoch"], merged["val_acc"], label="val_acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy Curve")
plt.legend()
plt.grid(True)
plt.savefig("accuracy_curve.png", dpi=150)
plt.close()

print("Saved: loss_curve.png and accuracy_curve.png")