"""Haar wavelet image compression library.

Provides functions for 2D Haar wavelet transforms, multi-level decomposition,
coefficient-based compression, statistics, and visualization.

Supports both grayscale and RGB color images.
"""

from wavelet_compression.haar_wavelet import (
    compress_coefficients,
    crop_to_original,
    haar_wavelet_2d,
    haar_wavelet_multilevel,
    inverse_haar_wavelet_2d,
    inverse_haar_wavelet_multilevel,
    pad_to_power_of_2,
)

__version__ = "0.1.0"

__all__ = [
    "compress_coefficients",
    "crop_to_original",
    "haar_wavelet_2d",
    "haar_wavelet_multilevel",
    "inverse_haar_wavelet_2d",
    "inverse_haar_wavelet_multilevel",
    "pad_to_power_of_2",
]
