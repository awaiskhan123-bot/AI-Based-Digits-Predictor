import os
import numpy as np
import tensorflow as tf

from sklearn.metrics import classification_report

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
# CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    y_test,
    predicted_classes,
    target_names=[
        "Digit 0",
        "Digit 1",
        "Digit 2",
        "Digit 3",
        "Digit 4",
        "Digit 5",
        "Digit 6",
        "Digit 7",
        "Digit 8",
        "Digit 9"
    ],
    digits=4
)


print("\nCLASSIFICATION REPORT")
print("=====================")
print(report)