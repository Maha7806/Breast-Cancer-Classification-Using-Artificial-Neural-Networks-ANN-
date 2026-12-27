import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Save plots without needing a display.
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    precision_score, recall_score, f1_score, ConfusionMatrixDisplay
)

SEED = 42
OUTPUT = Path(__file__).resolve().parent / "outputs"


def main():
    OUTPUT.mkdir(exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)

    cancer = load_breast_cancer()
    X = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    y = pd.Series(cancer.target, name="target")
    names = list(cancer.target_names)
    df = X.assign(target=y)

    exploration = [
        "BREAST CANCER WISCONSIN (DIAGNOSTIC) DATASET",
        f"Feature matrix shape: {X.shape}",
        f"Combined dataframe shape: {df.shape}",
        f"Missing values: {df.isna().sum().sum()}",
        "\nFirst five records (all columns):\n" + df.head().to_string(index=False),
        "\nFeature names:\n" + "\n".join(X.columns),
        "\nTarget class counts:\n" + y.map(dict(enumerate(names))).value_counts().to_string(),
        "\nInputs: 30 numerical cell nucleus measurement features.",
        "Output: binary tumor category (0=malignant; 1=benign)."
    ]
    exploration_text = "\n".join(exploration)
    print(exploration_text)
    (OUTPUT / "dataset_exploration.txt").write_text(exploration_text, encoding="utf-8")

    # 3. Hold out 20% of the records for testing; preserve class ratios.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Build the requested ANN.
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(30,)),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.summary()
    architecture = []
    model.summary(print_fn=architecture.append)
    (OUTPUT / "model_architecture.txt").write_text(
        "\n".join(architecture) + "\n", encoding="utf-8"
    )

    # 5. Train with 20% of the training partition reserved for validation.
    history = model.fit(
        X_train_scaled, y_train, epochs=30, batch_size=16,
        validation_split=0.20, verbose=2
    )

    # 6. Evaluate held-out test data.
    test_loss, test_accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
    probabilities = model.predict(X_test_scaled, verbose=0).ravel()
    y_pred = (probabilities >= 0.5).astype(int)

    # Malignant is class 0, so explicitly set pos_label=0 for cancer metrics.
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report = classification_report(y_test, y_pred, labels=[0, 1],
                                   target_names=names, digits=4, zero_division=0)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label=0, zero_division=0)
    recall = recall_score(y_test, y_pred, pos_label=0, zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label=0, zero_division=0)

    results = (
        f"Training partition: {len(X_train)} records\n"
        f"Test partition: {len(X_test)} records\n"
        f"Final training accuracy: {history.history['accuracy'][-1]:.4%}\n"
        f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4%}\n"
        f"Test loss: {test_loss:.6f}\n"
        f"Test accuracy (Keras): {test_accuracy:.4%}\n"
        f"Accuracy (sklearn): {accuracy:.4%}\n"
        f"Malignant precision: {precision:.4%}\n"
        f"Malignant recall: {recall:.4%}\n"
        f"Malignant F1-score: {f1:.4%}\n"
        f"\nConfusion matrix (rows=actual, columns=predicted; malignant, benign):\n{cm}\n"
        f"\nClassification report:\n{report}"
    )
    print("\n" + results)
    (OUTPUT / "evaluation.txt").write_text(results, encoding="utf-8")
    pd.DataFrame(history.history).assign(epoch=np.arange(1, 31)).to_csv(
        OUTPUT / "training_history.csv", index=False
    )
    pd.DataFrame({
        "original_row": y_test.index,
        "actual_class": y_test.to_numpy(),
        "probability_benign": probabilities,
        "predicted_class": y_pred,
        "predicted_label": np.array(names)[y_pred]
    }).to_csv(OUTPUT / "test_predictions.csv", index=False)

    # 7. Visualize the learning curves.
    epochs = range(1, 31)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history.history["accuracy"], label="Training accuracy", color="#146C94")
    ax.plot(epochs, history.history["val_accuracy"], label="Validation accuracy", color="#E08E45")
    ax.set(title="ANN training and validation accuracy",
           xlabel="Epoch", ylabel="Accuracy", xlim=(1, 30), ylim=(0, 1.02))
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUTPUT / "training_accuracy.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 5))
    ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Held-out test confusion matrix")
    fig.tight_layout()
    fig.savefig(OUTPUT / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    print(f"\nOutputs saved to {OUTPUT}")


if __name__ == "__main__":
    main()
