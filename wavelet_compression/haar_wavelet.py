"""Core Haar wavelet transform for 2D image compression.

This module implements the Haar wavelet transform for 2D images, supporting
multi-level decomposition, reconstruction, and coefficient-based compression.

Supports both grayscale (2D array) and RGB color (3D array with shape HxWx3)
images. For color images, each channel is processed independently.
"""

import numpy as np


def _next_power_of_2(n: int) -> int:
    """Return the smallest power of 2 >= n."""
    if n <= 0:
        return 1
    p = 1
    while p < n:
        p <<= 1
    return p


def pad_to_power_of_2(
    image: np.ndarray,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Pad an image to the nearest power-of-2 dimensions.

    Args:
        image: 2D (grayscale) or 3D (HxWxC color) numpy array.

    Returns:
        A tuple of (padded_image, original_shape) where original_shape is
        (height, width) and can be used to crop back after reconstruction.
    """
    original_shape = (image.shape[0], image.shape[1])
    new_h = _next_power_of_2(image.shape[0])
    new_w = _next_power_of_2(image.shape[1])

    if new_h == image.shape[0] and new_w == image.shape[1]:
        return image.copy(), original_shape

    if image.ndim == 3:
        padded = np.zeros((new_h, new_w, image.shape[2]), dtype=image.dtype)
        padded[: image.shape[0], : image.shape[1], :] = image
    else:
        padded = np.zeros((new_h, new_w), dtype=image.dtype)
        padded[: image.shape[0], : image.shape[1]] = image

    return padded, original_shape


def crop_to_original(
    image: np.ndarray, original_shape: tuple[int, int]
) -> np.ndarray:
    """Crop a padded image back to its original dimensions.

    Args:
        image: 2D or 3D numpy array (padded image).
        original_shape: The original (height, width) before padding.

    Returns:
        Cropped image with the original dimensions.
    """
    h, w = original_shape
    if image.ndim == 3:
        return image[:h, :w, :]
    return image[:h, :w]


def haar_wavelet_2d(image: np.ndarray) -> np.ndarray:
    """Apply one level of the 2D Haar wavelet transform.

    The transform is applied row-wise first, then column-wise, producing four
    subbands arranged in the output array:
        - Top-left (LL): approximation coefficients
        - Top-right (LH): horizontal detail coefficients
        - Bottom-left (HL): vertical detail coefficients
        - Bottom-right (HH): diagonal detail coefficients

    Args:
        image: 2D numpy array with even dimensions.

    Returns:
        Transformed 2D array of the same shape.

    Raises:
        ValueError: If image dimensions are not even.
    """
    h, w = image.shape
    if h % 2 != 0 or w % 2 != 0:
        raise ValueError(f"Image dimensions must be even, got ({h}, {w}).")

    # Apply along rows first
    row_transformed = np.empty_like(image)
    half_w = w // 2
    row_transformed[:, :half_w] = (
        image[:, 0::2] + image[:, 1::2]
    ) / np.sqrt(2)
    row_transformed[:, half_w:] = (
        image[:, 0::2] - image[:, 1::2]
    ) / np.sqrt(2)

    # Apply along columns
    half_h = h // 2
    result = np.empty_like(image)
    result[:half_h, :] = (
        row_transformed[0::2, :] + row_transformed[1::2, :]
    ) / np.sqrt(2)
    result[half_h:, :] = (
        row_transformed[0::2, :] - row_transformed[1::2, :]
    ) / np.sqrt(2)

    return result


def inverse_haar_wavelet_2d(coeffs: np.ndarray) -> np.ndarray:
    """Apply one level of the inverse 2D Haar wavelet transform.

    Args:
        coeffs: 2D numpy array containing wavelet coefficients.

    Returns:
        Reconstructed 2D array of the same shape.

    Raises:
        ValueError: If coefficient dimensions are not even.
    """
    h, w = coeffs.shape
    if h % 2 != 0 or w % 2 != 0:
        raise ValueError(
            f"Coefficient dimensions must be even, got ({h}, {w})."
        )

    half_h = h // 2
    half_w = w // 2

    # Inverse column transform
    col_reconstructed = np.empty_like(coeffs)
    col_reconstructed[0::2, :] = (
        coeffs[:half_h, :] + coeffs[half_h:, :]
    ) / np.sqrt(2)
    col_reconstructed[1::2, :] = (
        coeffs[:half_h, :] - coeffs[half_h:, :]
    ) / np.sqrt(2)

    # Inverse row transform
    result = np.empty_like(coeffs)
    result[:, 0::2] = (
        col_reconstructed[:, :half_w] + col_reconstructed[:, half_w:]
    ) / np.sqrt(2)
    result[:, 1::2] = (
        col_reconstructed[:, :half_w] - col_reconstructed[:, half_w:]
    ) / np.sqrt(2)

    return result


def _haar_multilevel_single(channel: np.ndarray, levels: int) -> np.ndarray:
    """Apply multi-level Haar transform to a single 2D channel."""
    result = channel.copy()
    current_h, current_w = result.shape

    for _ in range(levels):
        if current_h < 2 or current_w < 2:
            raise ValueError(
                "Image is too small for the requested number of "
                "decomposition levels."
            )
        sub = result[:current_h, :current_w]
        result[:current_h, :current_w] = haar_wavelet_2d(sub)
        current_h //= 2
        current_w //= 2

    return result


def haar_wavelet_multilevel(image: np.ndarray, levels: int) -> np.ndarray:
    """Apply multi-level 2D Haar wavelet transform.

    For color images (3D arrays), each channel is transformed independently.

    Args:
        image: 2D (grayscale) or 3D (HxWxC) numpy array.
        levels: Number of decomposition levels.

    Returns:
        Transformed array with nested subbands.

    Raises:
        ValueError: If levels < 1 or image dimensions are not compatible.
    """
    if levels < 1:
        raise ValueError(f"Number of levels must be >= 1, got {levels}.")

    if image.ndim == 3:
        result = image.astype(np.float64).copy()
        for c in range(result.shape[2]):
            result[:, :, c] = _haar_multilevel_single(
                result[:, :, c], levels
            )
        return result

    return _haar_multilevel_single(
        image.astype(np.float64).copy(), levels
    )


def _inverse_haar_multilevel_single(
    channel: np.ndarray, levels: int
) -> np.ndarray:
    """Apply multi-level inverse Haar transform to a single 2D channel."""
    result = channel.copy()
    h, w = result.shape

    current_h = h >> levels
    current_w = w >> levels

    for _ in range(levels):
        current_h *= 2
        current_w *= 2
        sub = result[:current_h, :current_w]
        result[:current_h, :current_w] = inverse_haar_wavelet_2d(sub)

    return result


def inverse_haar_wavelet_multilevel(
    coeffs: np.ndarray, levels: int
) -> np.ndarray:
    """Apply multi-level inverse 2D Haar wavelet transform.

    For color images (3D arrays), each channel is reconstructed independently.

    Args:
        coeffs: Wavelet coefficients from haar_wavelet_multilevel.
        levels: Number of decomposition levels used during forward transform.

    Returns:
        Reconstructed array.

    Raises:
        ValueError: If levels < 1.
    """
    if levels < 1:
        raise ValueError(f"Number of levels must be >= 1, got {levels}.")

    if coeffs.ndim == 3:
        result = coeffs.astype(np.float64).copy()
        for c in range(result.shape[2]):
            result[:, :, c] = _inverse_haar_multilevel_single(
                result[:, :, c], levels
            )
        return result

    return _inverse_haar_multilevel_single(
        coeffs.astype(np.float64).copy(), levels
    )


def compress_coefficients(
    coeffs: np.ndarray, compression_level: float
) -> np.ndarray:
    """Compress wavelet coefficients by zeroing out small values.

    For color images (3D arrays), the threshold is computed globally across
    all channels to maintain consistent compression.

    Args:
        coeffs: 2D or 3D numpy array of wavelet coefficients.
        compression_level: Percentage (0-100) of coefficients to zero out.
            E.g., 90 means keep only the top 10% largest coefficients.

    Returns:
        A copy of the coefficient array with small coefficients set to zero.

    Raises:
        ValueError: If compression_level is not in [0, 100].
    """
    if not 0 <= compression_level <= 100:
        raise ValueError(
            f"compression_level must be in [0, 100], got {compression_level}."
        )

    compressed = coeffs.copy()
    if compression_level == 0:
        return compressed
    if compression_level == 100:
        return np.zeros_like(coeffs)

    threshold = np.percentile(np.abs(compressed), compression_level)
    compressed[np.abs(compressed) < threshold] = 0.0
    return compressed
