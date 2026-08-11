import os
import struct
import urllib.request
import urllib.error
import gzip
import numpy as np


# ==============================
# MNIST DATA LOADER
# Strategy:
# 1) Prefer tensorflow.keras.datasets.mnist loader (reliable, hosted on Google Cloud)
# 2) If that fails, try downloading/extracting IDX files from yann.lecun.com
# This avoids attempting a connection to yann.lecun.com when not necessary.
# Also suppress verbose TF logging.
# ==============================

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "data",
    "mnist"
)

os.makedirs(DATA_DIR, exist_ok=True)

MNIST_BASE_URL = "https://yann.lecun.com/exdb/mnist/"
MNIST_FILES = {
    "train-images-idx3-ubyte": "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte": "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte": "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte": "t10k-labels-idx1-ubyte.gz",
}


def download_and_extract(gz_name, out_name):
    gz_path = os.path.join(DATA_DIR, gz_name)
    out_path = os.path.join(DATA_DIR, out_name)

    if os.path.exists(out_path):
        return

    url = MNIST_BASE_URL + gz_name
    print(f"Downloading {url} ...")
    urllib.request.urlretrieve(url, gz_path)

    with gzip.open(gz_path, "rb") as f_in, open(out_path, "wb") as f_out:
        f_out.write(f_in.read())


def ensure_mnist_files():
    for out_name, gz_name in MNIST_FILES.items():
        out_path = os.path.join(DATA_DIR, out_name)
        if not os.path.exists(out_path):
            try:
                download_and_extract(gz_name, out_name)
            except Exception as e:
                print(f"Warning: failed to download/extract {gz_name}: {e}")
                return False
    return True


def load_images(filename):
    filepath = os.path.join(DATA_DIR, filename)
    with open(filepath, "rb") as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8)
        images = images.reshape(num_images, rows, cols)
    return images


def load_labels(filename):
    filepath = os.path.join(DATA_DIR, filename)
    with open(filepath, "rb") as f:
        magic, num_labels = struct.unpack(">II", f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels


# ==============================
# LOAD DATA (prefer keras loader)
# ==============================

# Reduce TF verbosity when importing
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

use_idx = False
try:
    try:
        # Try keras loader first (uses Google storage, usually reliable)
        from tensorflow.keras.datasets import mnist
        (X_train, y_train), (X_test, y_test) = mnist.load_data()
        X_train = X_train.astype(np.uint8)
        X_test = X_test.astype(np.uint8)
        source = 'keras.datasets.mnist'
    except Exception:
        # If keras fails, fall back to IDX files
        if ensure_mnist_files():
            X_train = load_images("train-images-idx3-ubyte")
            y_train = load_labels("train-labels-idx1-ubyte")
            X_test = load_images("t10k-images-idx3-ubyte")
            y_test = load_labels("t10k-labels-idx1-ubyte")
            source = 'idx_files'
        else:
            raise

    print("MNIST Dataset Loaded Successfully!")
    print("Source:", source)
    print("-----------------------------------")
    print("Training images:", X_train.shape)
    print("Training labels:", y_train.shape)
    print("Testing images:", X_test.shape)
    print("Testing labels:", y_test.shape)
    print("Image data type:", X_train.dtype)
    print("Label data type:", y_train.dtype)
    print("First training image label:", y_train[0])

except Exception as e:
    print(f"Failed to load MNIST dataset: {e}")
    raise
