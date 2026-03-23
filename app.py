"""Streamlit web application for Haar wavelet image compression.

Launch with:
    streamlit run app.py
"""

import io

import numpy as np
from PIL import Image
import streamlit as st

from wavelet_compression import compression_stats
from wavelet_compression import haar_wavelet
from wavelet_compression import visualize


st.set_page_config(
    page_title="Haar Wavelet Image Compression",
    page_icon="🌊",
    layout="wide",
)

st.title("🌊 Haar Wavelet Image Compression")
st.markdown(
    "Upload an image, adjust the compression level, and see the results "
    "in real time. Supports both **grayscale** and **color (RGB)** images."
)

# --- Sidebar Controls ---
st.sidebar.header("⚙️ Settings")

uploaded_file = st.sidebar.file_uploader(
    "Upload an image",
    type=["png", "jpg", "jpeg", "bmp", "tiff", "webp"],
    help="Supported formats: PNG, JPEG, BMP, TIFF, WebP",
)

compression_level = st.sidebar.slider(
    "Compression Level (%)",
    min_value=0.0,
    max_value=99.5,
    value=90.0,
    step=0.5,
    help=(
        "Percentage of wavelet coefficients to zero out. "
        "Higher = more compression, more loss."
    ),
)

levels = st.sidebar.slider(
    "Decomposition Levels",
    min_value=1,
    max_value=8,
    value=3,
    help="Number of Haar wavelet decomposition levels.",
)

color_mode = st.sidebar.radio(
    "Image Mode",
    options=["Auto", "Grayscale", "Color (RGB)"],
    index=0,
    help="Choose how to process the image.",
)


def load_image(file, mode: str) -> tuple[np.ndarray, bool]:
    """Load an uploaded image file into a numpy array."""
    img = Image.open(file)

    if mode == "Grayscale":
        img = img.convert("L")
    elif mode == "Color (RGB)":
        img = img.convert("RGB")
    else:  # Auto
        if img.mode in ("L", "1", "P"):
            img = img.convert("L")
        else:
            img = img.convert("RGB")

    arr = np.array(img, dtype=np.float64)
    is_color = arr.ndim == 3
    return arr, is_color


def compress_image(
    image: np.ndarray, comp_level: float, num_levels: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Run the full compression pipeline."""
    padded, original_shape = haar_wavelet.pad_to_power_of_2(image)

    max_levels = min(
        num_levels,
        int(np.log2(padded.shape[0])),
        int(np.log2(padded.shape[1])),
    )
    if max_levels < num_levels:
        st.sidebar.warning(
            f"Image too small for {num_levels} levels. "
            f"Using {max_levels} instead."
        )

    coeffs = haar_wavelet.haar_wavelet_multilevel(padded, max_levels)
    compressed_coeffs = haar_wavelet.compress_coefficients(
        coeffs, comp_level
    )
    reconstructed = haar_wavelet.inverse_haar_wavelet_multilevel(
        compressed_coeffs, max_levels
    )
    reconstructed = haar_wavelet.crop_to_original(
        reconstructed, original_shape
    )

    return reconstructed, compressed_coeffs, max_levels


def image_to_pil(image: np.ndarray, is_color: bool) -> Image.Image:
    """Convert numpy array to PIL Image."""
    clipped = np.clip(image, 0, 255).astype(np.uint8)
    if is_color:
        return Image.fromarray(clipped, mode="RGB")
    return Image.fromarray(clipped, mode="L")


def image_to_bytes(pil_img: Image.Image) -> bytes:
    """Convert PIL Image to PNG bytes for download."""
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


# --- Main Content ---
if uploaded_file is not None:
    original, is_color = load_image(uploaded_file, color_mode)
    img_type = "Color (RGB)" if is_color else "Grayscale"
    st.sidebar.success(
        f"Loaded: {uploaded_file.name}\n\n"
        f"**Size:** {original.shape[1]} x {original.shape[0]} px\n\n"
        f"**Mode:** {img_type}"
    )

    with st.spinner("Compressing..."):
        reconstructed, compressed_coeffs, actual_levels = compress_image(
            original, compression_level, levels
        )

    stats = compression_stats.compute_stats(
        original, reconstructed, compressed_coeffs
    )

    # --- Results ---
    st.header("📊 Results")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original")
        st.image(image_to_pil(original, is_color), use_container_width=True)

    with col2:
        st.subheader(f"Compressed ({compression_level:.1f}% zeroed)")
        comp_pil = image_to_pil(reconstructed, is_color)
        st.image(comp_pil, use_container_width=True)

    st.download_button(
        label="📥 Download Compressed Image",
        data=image_to_bytes(comp_pil),
        file_name=f"compressed_{uploaded_file.name}",
        mime="image/png",
    )

    # Statistics
    st.header("📈 Compression Statistics")
    stat_cols = st.columns(4)
    stat_cols[0].metric("PSNR", f"{stats['psnr']:.2f} dB")
    stat_cols[1].metric("MSE", f"{stats['mse']:.2f}")
    stat_cols[2].metric(
        "Compression Ratio", f"{stats['compression_ratio']:.1f}x"
    )
    stat_cols[3].metric(
        "Coefficients Zeroed", f"{stats['zero_percentage']:.1f}%"
    )

    with st.expander("Full Statistics"):
        st.text(compression_stats.format_stats(stats))

    # Visualizations
    st.header("🔍 Visualizations")

    tab1, tab2 = st.tabs(
        ["Original vs Compressed", "Wavelet Coefficients"]
    )

    with tab1:
        comp_fig = visualize.visualize_comparison(
            original, reconstructed, compression_level
        )
        st.pyplot(comp_fig)

    with tab2:
        coeff_fig = visualize.visualize_coefficients(
            compressed_coeffs, actual_levels
        )
        st.pyplot(coeff_fig)

else:
    st.info(
        "👈 Upload an image using the sidebar to get started!\n\n"
        "**How it works:**\n"
        "1. Upload any image (PNG, JPEG, etc.)\n"
        "2. Adjust the compression level and decomposition depth\n"
        "3. See the compressed result, difference map, and statistics\n"
        "4. Download the compressed image"
    )

    st.markdown("---")
    st.markdown(
        "### About Haar Wavelets\n\n"
        "The [Haar wavelet](https://en.wikipedia.org/wiki/Haar_wavelet) "
        "is the simplest wavelet transform. It decomposes an image into "
        "**approximation** (low-frequency) and **detail** (high-frequency) "
        "components at multiple scales.\n\n"
        "By zeroing out small detail coefficients, we can achieve significant "
        "compression while preserving the most important visual features."
    )
