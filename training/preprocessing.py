import numpy as np

from data_loader import X_train, y_train, X_test, y_test


# ==========================================
# NORMALIZE PIXEL VALUES
# ==========================================

X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0


# ==========================================
# ADD CHANNEL DIMENSION
# ==========================================

X_train = np.expand_dims(X_train, axis=-1)
X_test = np.expand_dims(X_test, axis=-1)


# ==========================================
# DISPLAY INFORMATION
# ==========================================

print("Preprocessing completed successfully!")
print("---------------------------------------")

print("Training images shape:", X_train.shape)
print("Training labels shape:", y_train.shape)

print("Testing images shape:", X_test.shape)
print("Testing labels shape:", y_test.shape)

print("Pixel minimum:", X_train.min())
print("Pixel maximum:", X_train.max())

print("Image data type:", X_train.dtype)