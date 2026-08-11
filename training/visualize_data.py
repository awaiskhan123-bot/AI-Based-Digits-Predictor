import matplotlib.pyplot as plt

from data_loader import X_train, y_train


# Display 25 MNIST images
plt.figure(figsize=(10, 10))

for i in range(25):
    plt.subplot(5, 5, i + 1)

    plt.imshow(X_train[i], cmap="gray")

    plt.title(f"Label: {y_train[i]}")

    plt.axis("off")

plt.suptitle(
    "MNIST Dataset Samples",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout()

plt.show()