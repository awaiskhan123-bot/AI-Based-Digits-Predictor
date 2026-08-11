import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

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
# FIND INCORRECT PREDICTIONS
# ==========================================

incorrect_indices = np.where(
    predicted_classes != y_test
)[0]


print("\nERROR ANALYSIS")
print("==============")

print(
    "Total incorrect predictions:",
    len(incorrect_indices)
)


# ==========================================
# DISPLAY FIRST 25 MISTAKES
# ==========================================

number_to_display = min(
    25,
    len(incorrect_indices)
)

plt.figure(figsize=(12, 12))


for i in range(number_to_display):

    index = incorrect_indices[i]

    image = X_test[index]

    true_label = y_test[index]

    predicted_label = predicted_classes[index]

    confidence = predictions[index][predicted_label] * 100


    plt.subplot(5, 5, i + 1)

    plt.imshow(
        image.squeeze(),
        cmap="gray"
    )

    plt.title(
        f"True: {true_label} | "
        f"Pred: {predicted_label}\n"
        f"Confidence: {confidence:.1f}%",
        fontsize=9
    )

    plt.axis("off")


plt.suptitle(
    "CNN Misclassified Images",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout()


# ==========================================
# SAVE IMAGE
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
    "misclassified_images.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


print("\nMisclassified image visualization saved to:")
print(output_path)