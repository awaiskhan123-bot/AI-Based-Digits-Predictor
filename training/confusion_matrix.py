import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix

from preprocessing import X_test, y_test


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

model_path = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "mnist_cnn.keras"
)

model = tf.keras.models.load_model(model_path)


# ==========================================
# GENERATE PREDICTIONS
# ==========================================

predictions = model.predict(
    X_test,
    verbose=1
)

predicted_classes = np.argmax(
    predictions,
    axis=1
)


# ==========================================
# CREATE CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    predicted_classes
)


# ==========================================
# DISPLAY MATRIX
# ==========================================

plt.figure(figsize=(10, 8))

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title(
    "MNIST CNN Confusion Matrix",
    fontsize=16,
    fontweight="bold"
)

plt.colorbar()

class_names = [
    "0", "1", "2", "3", "4",
    "5", "6", "7", "8", "9"
]

plt.xticks(
    np.arange(10),
    class_names
)

plt.yticks(
    np.arange(10),
    class_names
)

plt.xlabel(
    "Predicted Label",
    fontsize=12
)

plt.ylabel(
    "True Label",
    fontsize=12
)


# ==========================================
# WRITE VALUES INSIDE CELLS
# ==========================================

threshold = cm.max() / 2

for i in range(cm.shape[0]):

    for j in range(cm.shape[1]):

        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color="white" if cm[i, j] > threshold else "black"
        )


plt.tight_layout()


# ==========================================
# SAVE RESULT
# ==========================================

results_directory = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "results"
)

os.makedirs(
    results_directory,
    exist_ok=True
)

output_path = os.path.join(
    results_directory,
    "confusion_matrix.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# PRINT MATRIX
# ==========================================

print("\nCONFUSION MATRIX")
print("================")

print(cm)

print("\nSaved to:")
print(output_path)