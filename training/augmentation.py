import matplotlib.pyplot as plt
import tensorflow as tf

from preprocessing import X_train


# ==========================================
# DATA AUGMENTATION LAYER
# ==========================================

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomTranslation(
        height_factor=0.10,
        width_factor=0.10
    )
])


# ==========================================
# VISUALIZE AUGMENTED IMAGES
# ==========================================

sample_image = X_train[0]

# Add batch dimension
sample_image = tf.expand_dims(sample_image, axis=0)

plt.figure(figsize=(10, 10))

for i in range(9):

    augmented_image = data_augmentation(
        sample_image,
        training=True
    )

    plt.subplot(3, 3, i + 1)

    plt.imshow(
        augmented_image[0],
        cmap="gray"
    )

    plt.title("Augmented Image")

    plt.axis("off")


plt.suptitle(
    "MNIST Data Augmentation",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout()

plt.show()