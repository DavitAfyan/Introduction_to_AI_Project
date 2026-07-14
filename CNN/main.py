import os
import pytorch_lightning as pl
import pandas as pd

from data import GTSRBDataModule, CLASS_NAMES
from model import SimpleCNN


def main():
    EPOCHS = 30
    BATCH_SIZE = 256
    IMAGE_SIZE = 30  # 30x30 pixels

    pl.seed_everything(42)

    dm = GTSRBDataModule(
        "../data",
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
    )

    model = SimpleCNN(
        num_classes=43,
        lr=1e-3,   # learning rate
        dropout=0.3,  
        weight_decay=1e-4,
        c1=32,
        c2=64,
        hidden_dim=256,
    )

    trainer = pl.Trainer(
        max_epochs=EPOCHS,
        accelerator="auto",
        devices=1,
    )

    trainer.fit(model, dm)

    test_results = trainer.test(model, dm, ckpt_path="best")

    run_dir = trainer.logger.log_dir
    pd.DataFrame(test_results).to_csv(os.path.join(run_dir, "test_results.csv"), index=False)
    trainer.save_checkpoint(os.path.join(run_dir, "gtsrb_simple.ckpt"))

    print("saved test results to:", os.path.join(run_dir, "test_results.csv"))
    print("saved checkpoint to:", os.path.join(run_dir, "gtsrb_simple.ckpt"))


if __name__ == "__main__":
    main()