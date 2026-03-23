"""Compression statistics for wavelet-based image compression.

Computes and displays metrics like PSNR, MSE, compression ratio, and
coefficient utilization statistics. Supports grayscale and color images.
"""

import numpy as np


def compute_stats(
    original: np.ndarray,
    compressed: np.ndarray,
    coefficients: np.ndarray,
) -> dict[str, float]:
    """Compute compression statistics.

    Args:
        original: Original image (2D grayscale or 3D color).
        compressed: Reconstructed (compressed) image.
        coefficients: Wavelet coefficients after compression (with zeros).

    Returns:
        Dictionary of compression statistics.
    """
    total_coeffs = coefficients.size
    nonzero_coeffs = int(np.count_nonzero(coefficients))
    zero_pct = 100.0 * (1.0 - nonzero_coeffs / total_coeffs)

    if nonzero_coeffs > 0:
        compression_ratio = total_coeffs / nonzero_coeffs
    else:
        compression_ratio = float("inf")

    # Compute error metrics
    orig = original.astype(np.float64)
    comp = compressed.astype(np.float64)

    # Ensure same spatial shape
    min_h = min(orig.shape[0], comp.shape[0])
    min_w = min(orig.shape[1], comp.shape[1])
    if orig.ndim == 3:
        orig = orig[:min_h, :min_w, :]
        comp = comp[:min_h, :min_w, :]
    else:
        orig = orig[:min_h, :min_w]
        comp = comp[:min_h, :min_w]

    mse = float(np.mean((orig - comp) ** 2))

    if mse == 0:
        psnr = float("inf")
    else:
        max_pixel_value = 255.0
        psnr = 10.0 * np.log10((max_pixel_value**2) / mse)

    max_abs_error = float(np.max(np.abs(orig - comp)))

    return {
        "original_pixels": original.shape[0] * original.shape[1],
        "total_coefficients": total_coeffs,
        "nonzero_coefficients": nonzero_coeffs,
        "zero_percentage": zero_pct,
        "compression_ratio": compression_ratio,
        "mse": mse,
        "psnr": float(psnr),
        "max_absolute_error": max_abs_error,
    }


def format_stats(stats: dict[str, float]) -> str:
    """Format compression statistics as a human-readable string."""
    lines = [
        "=" * 50,
        "  Haar Wavelet Compression Statistics",
        "=" * 50,
        f'  Original pixels:        {stats["original_pixels"]:,.0f}',
        f'  Total coefficients:     {stats["total_coefficients"]:,.0f}',
        f'  Non-zero coefficients:  {stats["nonzero_coefficients"]:,.0f}',
        f'  Zeroed out:             {stats["zero_percentage"]:.1f}%',
        f'  Compression ratio:      {stats["compression_ratio"]:.2f}x',
        "-" * 50,
        f'  MSE:                    {stats["mse"]:.4f}',
        f'  PSNR:                   {stats["psnr"]:.2f} dB',
        f'  Max absolute error:     {stats["max_absolute_error"]:.2f}',
        "=" * 50,
    ]
    return "\n".join(lines)
