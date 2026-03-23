# 🌊 Haar Wavelet Image Compression

An interactive web application for exploring Haar wavelet-based image compression. Upload any image, adjust the compression level, and see the results in real time.

## Features

- **Grayscale and Color (RGB)** image support
- **Multi-level** Haar wavelet decomposition (1-8 levels)
- **Interactive** compression level slider (0-99.5%)
- **Side-by-side** original vs. compressed comparison
- **Wavelet coefficient** visualization (subband maps, histograms)
- **Compression statistics** (PSNR, MSE, compression ratio)
- **Download** compressed images directly from the browser

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Or install as a package:

```bash
pip install -e ".[dev]"
```

### 2. Run the web app

```bash
streamlit run app.py
```

This opens a browser at http://localhost:8501 where you can:
1. Upload an image (PNG, JPEG, BMP, TIFF, WebP)
2. Adjust compression level and decomposition depth
3. View the compressed result with statistics
4. Download the compressed image

## Project Structure

```
wavelet_compression_app/
├── app.py                       # Streamlit web application
├── wavelet_compression/
│   ├── __init__.py              # Package exports
│   ├── haar_wavelet.py          # Core Haar wavelet transforms
│   ├── compression_stats.py     # PSNR, MSE, compression ratio
│   └── visualize.py             # Matplotlib visualizations
├── tests/
│   └── test_haar_wavelet.py     # Comprehensive pytest tests
├── pyproject.toml               # Python packaging
├── requirements.txt             # pip dependencies
└── sample_images/               # Place test images here
```

## Using the Library Programmatically

```python
import numpy as np
from PIL import Image
from wavelet_compression import haar_wavelet, compression_stats

# Load image
img = np.array(Image.open("photo.png"), dtype=np.float64)

# Pad, transform, compress, reconstruct
padded, orig_shape = haar_wavelet.pad_to_power_of_2(img)
coeffs = haar_wavelet.haar_wavelet_multilevel(padded, levels=3)
compressed = haar_wavelet.compress_coefficients(coeffs, compression_level=90.0)
reconstructed = haar_wavelet.inverse_haar_wavelet_multilevel(compressed, levels=3)
result = haar_wavelet.crop_to_original(reconstructed, orig_shape)

# Get statistics
stats = compression_stats.compute_stats(img, result, compressed)
print(f"PSNR: {stats['psnr']:.2f} dB")
print(f"Compression ratio: {stats['compression_ratio']:.1f}x")

# Save result
Image.fromarray(np.clip(result, 0, 255).astype(np.uint8)).save("compressed.png")
```

## Running Tests

```bash
pytest
```

## How It Works

The Haar wavelet is the simplest wavelet transform. At each level:

1. The image is decomposed into 4 subbands:
   - LL (low-low): approximation, a half-resolution version of the image
   - LH (low-high): horizontal edges
   - HL (high-low): vertical edges
   - HH (high-high): diagonal edges

2. The LL subband is recursively decomposed for multi-level analysis.

3. Compression works by zeroing out the smallest detail coefficients. Most
   natural images have energy concentrated in the LL subband, so removing
   small detail coefficients has minimal visual impact.

For color images, each RGB channel is transformed and compressed independently.

## License

MIT
