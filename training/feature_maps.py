import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from preprocessing import X_test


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
# SELECT ONE TEST IMAGE
# ==========================================

image = X_test[0]

image_batch = np.expand_dims(
    image,
    axis=0
)


# ==========================================
# BUILD MODEL BY CALLING IT ONCE
# ==========================================

_ = model(image_batch, training=False)


# ==========================================
# FIND CONVOLUTIONAL LAYERS
# ==========================================

conv_layers = []

for layer in model.layers:

    if isinstance(
        layer,
        tf.keras.layers.Conv2D
    ):
        conv_layers.append(layer)


print("\nCONVOLUTIONAL LAYERS")
print("====================")

for i, layer in enumerate(conv_layers):

    print(
        f"Layer {i + 1}: {layer.name}"
    )


# ==========================================
# CREATE FEATURE MAP MODEL
# ==========================================

activation_model = tf.keras.Model(
    inputs=model.inputs,
    outputs=[
        layer.output
        for layer in conv_layers
    ]
)


# ==========================================
# GENERATE FEATURE MAPS
# ==========================================

activations = activation_model.predict(
    image_batch,
    verbose=0
)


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
# DISPLAY FEATURE MAPS
# ==========================================

for layer_index, activation in enumerate(
    activations
):

    number_of_filters = min(
        16,
        activation.shape[-1]
    )

    plt.figure(figsize=(12, 8))

    for filter_index in range(
        number_of_filters
    ):

        plt.subplot(
            4,
            4,
            filter_index + 1
        )

        plt.imshow(
            activation[
                0,
                :,
                :,
                filter_index
            ],
            cmap="viridis"
        )

        plt.title(
            f"Filter {filter_index + 1}"
        )

        plt.axis("off")


    plt.suptitle(
        f"Feature Maps - "
        f"{conv_layers[layer_index].name}",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()


    # ======================================
    # SAVE FEATURE MAP
    # ======================================

    output_path = os.path.join(
        results_directory,
        f"feature_maps_{layer_index + 1}.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print(
        f"Saved: {output_path}"
    )


print(
    "\nFeature map visualization completed!"
)