"""Visualization utilities for Haar wavelet image compression.

Provides functions that return matplotlib Figure objects for display in
Streamlit or other frontends. Supports both grayscale and color images.
"""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# Use non-interactive backend so figures can be rendered server-side
matplotlib.use("Agg")


def visualize_coefficients(
    coeffs: np.ndarray,
    levels: int,
) -> plt.Figure:
    """Create a figure visualizing wavelet coefficient subbands.

    For color images, uses the first channel (red) for visualization.

    Args:
        coeffs: 2D or 3D numpy array of wavelet coefficients.
        levels: Number of decomposition levels.

    Returns:
        matplotlib Figure object.
    """
    # For color images, visualize first channel
    if coeffs.ndim == 3:
        coeffs_2d = coeffs[:, :, 0]
    else:
        coeffs_2d = coeffs

    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    # Top-left: full coefficient map (log scale)
    ax = axes[0, 0]
    log_coeffs = np.log1p(np.abs(coeffs_2d))
    ax.imshow(log_coeffs, cmap="gray")
    ax.set_title("Full Coefficient Map (log scale)")
    ax.axis("off")

    # Draw subband boundaries
    h, w = coeffs_2d.shape
    for level in range(levels):
        bh = h >> level
        bw = w >> level
        ax.axhline(
            y=bh // 2 - 0.5, xmin=0, xmax=bw / w,
            color="red", linewidth=0.5
        )
        ax.axvline(
            x=bw // 2 - 0.5, ymin=1 - bh / h, ymax=1,
            color="red", linewidth=0.5
        )

    # Top-right: LL subband
    ax = axes[0, 1]
    ll_h = h >> levels
    ll_w = w >> levels
    ax.imshow(coeffs_2d[:ll_h, :ll_w], cmap="gray")
    ax.set_title(f"LL Subband (Level {levels} Approximation)")
    ax.axis("off")

    # Bottom-left: Detail subbands from level 1
    ax = axes[1, 0]
    half_h = h // 2
    half_w = w // 2
    lh = coeffs_2d[:half_h, half_w:w]
    hl = coeffs_2d[half_h:h, :half_w]
    hh = coeffs_2d[half_h:h, half_w:w]
    combined = np.concatenate(
        [
            np.concatenate([np.abs(lh), np.abs(hh)], axis=1),
            np.concatenate([np.abs(hl), np.zeros_like(hl)], axis=1),
        ],
        axis=0,
    )
    ax.imshow(combined, cmap="hot")
    ax.set_title("Level 1 Detail Subbands (LH, HL, HH)")
    ax.axis("off")

    # Bottom-right: histogram of coefficient magnitudes
    ax = axes[1, 1]
    magnitudes = np.abs(coeffs_2d).flatten()
    nonzero_mags = magnitudes[magnitudes > 0]
    if len(nonzero_mags) > 0:
        ax.hist(
            np.log1p(nonzero_mags), bins=100,
            color="steelblue", alpha=0.8
        )
    ax.set_title("Coefficient Magnitudes (log scale)")
    ax.set_xlabel("log(1 + |coefficient|)")
    ax.set_ylabel("Count")

    plt.suptitle("Haar Wavelet Decomposition Analysis", fontsize=14, y=0.98)
    plt.tight_layout()
    return fig


def visualize_comparison(
    original: np.ndarray,
    compressed: np.ndarray,
    compression_level: float,
) -> plt.Figure:
    """Create a figure comparing original and compressed images.

    Supports both grayscale and color images.

    Args:
        original: Original image (2D or 3D numpy array).
        compressed: Reconstructed (compressed) image.
        compression_level: The compression level used (for display).

    Returns:
        matplotlib Figure object.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Crop to same dimensions
    min_h = min(original.shape[0], compressed.shape[0])
    min_w = min(original.shape[1], compressed.shape[1])

    is_color = original.ndim == 3

    if is_color:
        orig = original[:min_h, :min_w, :]
        comp = compressed[:min_h, :min_w, :]
    else:
        orig = original[:min_h, :min_w]
        comp = compressed[:min_h, :min_w]

    # Display images
    if is_color:
        axes[0].imshow(np.clip(orig, 0, 255).astype(np.uint8))
        axes[1].imshow(np.clip(comp, 0, 255).astype(np.uint8))
    else:
        axes[0].imshow(orig, cmap="gray", vmin=0, vmax=255)
        axes[1].imshow(comp, cmap="gray", vmin=0, vmax=255)

    axes[0].set_title("Original")
    axes[0].axis("off")
    axes[1].set_title(f"Compressed ({compression_level:.0f}% zeroed)")
    axes[1].axis("off")

    # Difference map (average across channels for color)
    orig_f = orig.astype(np.float64)
    comp_f = comp.astype(np.float64)
    if is_color:
        diff = np.mean(np.abs(orig_f - comp_f), axis=2)
    else:
        diff = np.abs(orig_f - comp_f)

    im = axes[2].imshow(diff, cmap="hot", vmin=0)
    axes[2].set_title("Absolute Difference")
    axes[2].axis("off")
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    plt.suptitle("Original vs Compressed Comparison", fontsize=14)
    plt.tight_layout()
    return fig
