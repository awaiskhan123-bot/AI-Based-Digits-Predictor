import tensorflow as tf

from augmentation import data_augmentation


# ==========================================
# BUILD CUSTOM CNN MODEL
# ==========================================

def build_cnn_model():

    model = tf.keras.Sequential([

        # Input layer
        tf.keras.layers.Input(
            shape=(28, 28, 1)
        ),

        # -------------------------------
        # DATA AUGMENTATION
        # -------------------------------

        data_augmentation,

        # -------------------------------
        # CONVOLUTIONAL BLOCK 1
        # -------------------------------

        tf.keras.layers.Conv2D(
            filters=32,
            kernel_size=(3, 3),
            padding="same",
            activation="relu"
        ),

        tf.keras.layers.BatchNormalization(),

        tf.keras.layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        # -------------------------------
        # CONVOLUTIONAL BLOCK 2
        # -------------------------------

        tf.keras.layers.Conv2D(
            filters=64,
            kernel_size=(3, 3),
            padding="same",
            activation="relu"
        ),

        tf.keras.layers.BatchNormalization(),

        tf.keras.layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        # -------------------------------
        # CONVOLUTIONAL BLOCK 3
        # -------------------------------

        tf.keras.layers.Conv2D(
            filters=128,
            kernel_size=(3, 3),
            padding="same",
            activation="relu"
        ),

        tf.keras.layers.BatchNormalization(),

        tf.keras.layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        # -------------------------------
        # FULLY CONNECTED SECTION
        # -------------------------------

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(
            128,
            activation="relu"
        ),

        # Prevent overfitting
        tf.keras.layers.Dropout(0.5),

        # -------------------------------
        # OUTPUT LAYER
        # -------------------------------

        tf.keras.layers.Dense(
            10,
            activation="softmax"
        )
    ])

    return model


# ==========================================
# CREATE MODEL
# ==========================================

model = build_cnn_model()


# ==========================================
# COMPILE MODEL
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]
)


# ==========================================
# DISPLAY MODEL
# ==========================================

print("\nCNN MODEL ARCHITECTURE")
print("======================\n")

model.summary()