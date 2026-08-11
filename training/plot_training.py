import os
import matplotlib.pyplot as plt

from train import history


# ==========================================
# RESULTS DIRECTORY
# ==========================================

results_directory = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "results"
)

os.makedirs(
    results_directory,
    exist_ok=True
)


# ==========================================
# GET TRAINING HISTORY
# ==========================================

accuracy = history.history["accuracy"]
val_accuracy = history.history["val_accuracy"]

loss = history.history["loss"]
val_loss = history.history["val_loss"]

epochs = range(1, len(accuracy) + 1)


# ==========================================
# ACCURACY GRAPH
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    epochs,
    accuracy,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    epochs,
    val_accuracy,
    marker="o",
    label="Validation Accuracy"
)

plt.title(
    "CNN Training vs Validation Accuracy",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

accuracy_path = os.path.join(
    results_directory,
    "accuracy_curve.png"
)

plt.savefig(
    accuracy_path,
    dpi=300
)

plt.show()


# ==========================================
# LOSS GRAPH
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    epochs,
    loss,
    marker="o",
    label="Training Loss"
)

plt.plot(
    epochs,
    val_loss,
    marker="o",
    label="Validation Loss"
)

plt.title(
    "CNN Training vs Validation Loss",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

loss_path = os.path.join(
    results_directory,
    "loss_curve.png"
)

plt.savefig(
    loss_path,
    dpi=300
)

plt.show()


# ==========================================
# COMPLETE
# ==========================================

print("\nTraining graphs created successfully!")
print("--------------------------------------")

print("Accuracy graph:")
print(accuracy_path)

print("\nLoss graph:")
print(loss_path)