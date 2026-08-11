import os
import numpy as np
import tensorflow as tf

from preprocessing import X_test, y_test


# ==========================================
# LOAD BEST TRAINED MODEL
# ==========================================

model_path = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "mnist_cnn.keras"
)

model = tf.keras.models.load_model(model_path)


print("\nMODEL LOADED")
print("============")
print(model_path)


# ==========================================
# EVALUATE ON TEST DATA
# ==========================================

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=1
)


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\nFINAL TEST RESULTS")
print("===================")

print(
    f"Test Loss:     {test_loss:.4f}"
)

print(
    f"Test Accuracy: {test_accuracy * 100:.2f}%"
)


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
# CHECK CORRECT PREDICTIONS
# ==========================================

correct_predictions = np.sum(
    predicted_classes == y_test
)

total_images = len(y_test)

print("\nPREDICTION SUMMARY")
print("===================")

print(
    "Correct predictions:",
    correct_predictions
)

print(
    "Incorrect predictions:",
    total_images - correct_predictions
)

print(
    "Total test images:",
    total_images
)