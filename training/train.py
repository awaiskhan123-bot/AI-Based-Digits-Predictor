import os
import tensorflow as tf

from preprocessing import X_train, y_train
from model import model


# ==========================================
# CREATE VALIDATION SPLIT
# ==========================================

validation_size = 5000

X_validation = X_train[-validation_size:]
y_validation = y_train[-validation_size:]

X_training = X_train[:-validation_size]
y_training = y_train[:-validation_size]


print("\nDATA SPLIT")
print("==========")
print("Training images:   ", X_training.shape)
print("Training labels:   ", y_training.shape)
print("Validation images: ", X_validation.shape)
print("Validation labels: ", y_validation.shape)


# ==========================================
# CREATE MODELS DIRECTORY
# ==========================================

models_directory = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models"
)

os.makedirs(
    models_directory,
    exist_ok=True
)


# ==========================================
# CALLBACKS
# ==========================================

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)


reduce_learning_rate = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-6,
    verbose=1
)


model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=os.path.join(
        models_directory,
        "mnist_cnn.keras"
    ),
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)


# ==========================================
# TRAIN MODEL
# ==========================================

print("\nSTARTING CNN TRAINING")
print("=====================\n")

history = model.fit(
    X_training,
    y_training,

    validation_data=(
        X_validation,
        y_validation
    ),

    epochs=20,

    batch_size=128,

    callbacks=[
        early_stopping,
        reduce_learning_rate,
        model_checkpoint
    ],

    verbose=1
)


# ==========================================
# TRAINING COMPLETED
# ==========================================

print("\nTRAINING COMPLETED!")
print("===================")

print(
    "Best model saved to:"
)

print(
    os.path.join(
        models_directory,
        "mnist_cnn.keras"
    )
)