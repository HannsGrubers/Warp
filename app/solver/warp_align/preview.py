"""Pose-independent thumbnails for stable, deterministic pair discovery."""

import cv2 as cv
import numpy as np


def thumbnail(path):
    """Compute cheap descriptors for overlap proposals before full feature matching."""
    image = cv.imread(str(path), cv.IMREAD_REDUCED_GRAYSCALE_4 | cv.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(path)
    if max(image.shape) < 300:
        image = cv.imread(str(path), cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
        if max(image.shape) > 580:
            image = cv.resize(
                image,
                None,
                fx=480 / max(image.shape),
                fy=480 / max(image.shape),
                interpolation=cv.INTER_AREA,
            )
    detector = cv.SIFT_create(nfeatures=1024, contrastThreshold=0.022)
    _keypoints, descriptors = detector.detectAndCompute(image, None)
    if descriptors is None:
        return np.empty((0, 128), np.uint8)
    # Approximate RootSIFT scaling in the 512-norm numerical convention.
    return (
        np.rint(np.sqrt(descriptors / np.maximum(descriptors.sum(1, keepdims=True), 1.0)) * 512.0)
        .clip(0, 255)
        .astype(np.uint8)
    )


def stack(samples):
    """Stack samples with an owner view index per descriptor."""
    return np.vstack(samples), np.repeat(
        np.arange(len(samples), dtype=np.int32), [len(x) for x in samples]
    )
