import argparse
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from src.data_utils import load_dataset, CLASSES
from src.model import build_model

def main():
    parser = argparse.ArgumentParser(description="Train the CNN-LSTM activity classifier.")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    X, y, _ = load_dataset(args.data_dir)
    if len(X) < 8:
        raise SystemExit("Please add at least 8 labeled video clips before training.")
    counts = np.bincount(y, minlength=len(CLASSES))
    stratify = y if np.min(counts[counts > 0]) >= 2 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    weights = compute_class_weight(class_weight="balanced", classes=np.unique(y_train), y=y_train)
    class_weights = {int(k): float(v) for k, v in zip(np.unique(y_train), weights)}

    model = build_model()
    Path("models").mkdir(exist_ok=True)
    model.fit(
        X_train, y_train, validation_data=(X_val, y_val),
        epochs=args.epochs, batch_size=args.batch_size,
        class_weight=class_weights,
        callbacks=[
            EarlyStopping(patience=5, restore_best_weights=True, monitor="val_loss"),
            ModelCheckpoint("models/activity_cnn_lstm.keras", save_best_only=True, monitor="val_loss")
        ]
    )
    loss, accuracy = model.evaluate(X_val, y_val, verbose=0)
    print(f"Validation accuracy: {accuracy:.3f}")
    print("Classes:", CLASSES)

if __name__ == "__main__":
    main()
