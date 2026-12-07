"""Image feature extraction shared by the notebook and the API.

Keeping this in one place means the model sees exactly the same
features at prediction time as it did during training.
"""
import numpy as np
from PIL import Image
from skimage.feature import hog

IMG_SIZE = (60, 80)   # width, height - the size most of the dataset already uses
COLOUR_BINS = 16


def load_image(path_or_file):
    """Open an image, force RGB and resize to the standard size."""
    img = Image.open(path_or_file).convert("RGB")
    if img.size != IMG_SIZE:
        img = img.resize(IMG_SIZE)
    return img


def colour_features(img):
    """Normalised HSV histogram, 16 bins per channel (48 values)."""
    hsv = np.asarray(img.convert("HSV"))
    feats = []
    for ch in range(3):
        hist, _ = np.histogram(hsv[:, :, ch], bins=COLOUR_BINS, range=(0, 256))
        feats.append(hist / hist.sum())
    return np.concatenate(feats)


def shape_features(img):
    """HOG descriptor of the greyscale image - captures edges / outline."""
    grey = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    return hog(grey, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), feature_vector=True)


def extract(path_or_file, kind="both"):
    img = load_image(path_or_file)
    if kind == "colour":
        return colour_features(img)
    if kind == "shape":
        return shape_features(img)
    return np.concatenate([colour_features(img), shape_features(img)])
