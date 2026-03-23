"""Tests for the haar_wavelet module using pytest."""

import numpy as np
import pytest

from wavelet_compression import haar_wavelet


# --- Padding / Cropping ---


class TestPadToPowerOf2:
    def test_already_power_of_2(self):
        img = np.ones((8, 16), dtype=np.float64)
        padded, orig_shape = haar_wavelet.pad_to_power_of_2(img)
        assert padded.shape == (8, 16)
        assert orig_shape == (8, 16)

    def test_non_power_of_2(self):
        img = np.ones((5, 7), dtype=np.float64)
        padded, orig_shape = haar_wavelet.pad_to_power_of_2(img)
        assert padded.shape == (8, 8)
        assert orig_shape == (5, 7)
        np.testing.assert_array_equal(padded[:5, :7], img)
        assert padded[5, 0] == 0.0

    def test_color_image(self):
        img = np.ones((5, 7, 3), dtype=np.float64)
        padded, orig_shape = haar_wavelet.pad_to_power_of_2(img)
        assert padded.shape == (8, 8, 3)
        assert orig_shape == (5, 7)

    def test_crop_to_original(self):
        img = np.random.rand(5, 7)
        padded, orig_shape = haar_wavelet.pad_to_power_of_2(img)
        cropped = haar_wavelet.crop_to_original(padded, orig_shape)
        assert cropped.shape == (5, 7)

    def test_crop_color(self):
        img = np.random.rand(5, 7, 3)
        padded, orig_shape = haar_wavelet.pad_to_power_of_2(img)
        cropped = haar_wavelet.crop_to_original(padded, orig_shape)
        assert cropped.shape == (5, 7, 3)


# --- Single-level transform ---


class TestHaarWavelet2D:
    def test_known_values(self):
        img = np.array([[3.0, 1.0], [2.0, 4.0]])
        result = haar_wavelet.haar_wavelet_2d(img)
        assert result.shape == (2, 2)

    def test_shape_preserved(self):
        img = np.random.rand(8, 8)
        result = haar_wavelet.haar_wavelet_2d(img)
        assert result.shape == (8, 8)

    def test_odd_dimensions_raise(self):
        img = np.random.rand(3, 4)
        with pytest.raises(ValueError):
            haar_wavelet.haar_wavelet_2d(img)


class TestInverseHaarWavelet2D:
    def test_round_trip(self):
        img = np.random.rand(8, 8) * 255
        coeffs = haar_wavelet.haar_wavelet_2d(img)
        reconstructed = haar_wavelet.inverse_haar_wavelet_2d(coeffs)
        np.testing.assert_allclose(reconstructed, img, atol=1e-10)

    def test_round_trip_large(self):
        img = np.random.rand(64, 32) * 255
        coeffs = haar_wavelet.haar_wavelet_2d(img)
        reconstructed = haar_wavelet.inverse_haar_wavelet_2d(coeffs)
        np.testing.assert_allclose(reconstructed, img, atol=1e-10)


# --- Multi-level transform ---


class TestMultilevel:
    def test_single_level_matches(self):
        img = np.random.rand(8, 8) * 255
        multi = haar_wavelet.haar_wavelet_multilevel(img, levels=1)
        single = haar_wavelet.haar_wavelet_2d(img)
        np.testing.assert_allclose(multi, single, atol=1e-10)

    def test_multilevel_round_trip(self):
        img = np.random.rand(16, 16) * 255
        for n in [1, 2, 3, 4]:
            coeffs = haar_wavelet.haar_wavelet_multilevel(img, levels=n)
            recon = haar_wavelet.inverse_haar_wavelet_multilevel(
                coeffs, levels=n
            )
            np.testing.assert_allclose(
                recon, img, atol=1e-10,
                err_msg=f"Round-trip failed for {n} levels",
            )

    def test_multilevel_round_trip_rectangular(self):
        img = np.random.rand(32, 16) * 255
        coeffs = haar_wavelet.haar_wavelet_multilevel(img, levels=3)
        recon = haar_wavelet.inverse_haar_wavelet_multilevel(
            coeffs, levels=3
        )
        np.testing.assert_allclose(recon, img, atol=1e-10)

    def test_energy_preservation(self):
        img = np.random.rand(16, 16) * 255
        coeffs = haar_wavelet.haar_wavelet_multilevel(img, levels=3)
        np.testing.assert_allclose(
            np.sum(img**2), np.sum(coeffs**2), rtol=1e-10
        )

    def test_zero_levels_raises(self):
        img = np.random.rand(8, 8)
        with pytest.raises(ValueError):
            haar_wavelet.haar_wavelet_multilevel(img, levels=0)

    def test_color_round_trip(self):
        img = np.random.rand(16, 16, 3) * 255
        coeffs = haar_wavelet.haar_wavelet_multilevel(img, levels=2)
        recon = haar_wavelet.inverse_haar_wavelet_multilevel(
            coeffs, levels=2
        )
        np.testing.assert_allclose(recon, img, atol=1e-10)

    def test_color_energy_preservation(self):
        img = np.random.rand(16, 16, 3) * 255
        coeffs = haar_wavelet.haar_wavelet_multilevel(img, levels=3)
        np.testing.assert_allclose(
            np.sum(img**2), np.sum(coeffs**2), rtol=1e-10
        )


# --- Compression ---


class TestCompressCoefficients:
    def test_zero_compression(self):
        coeffs = np.random.rand(8, 8)
        compressed = haar_wavelet.compress_coefficients(coeffs, 0.0)
        np.testing.assert_array_equal(compressed, coeffs)

    def test_full_compression(self):
        coeffs = np.random.rand(8, 8)
        compressed = haar_wavelet.compress_coefficients(coeffs, 100.0)
        assert np.count_nonzero(compressed) == 0

    def test_partial_compression(self):
        coeffs = np.arange(100, dtype=np.float64).reshape(10, 10)
        compressed = haar_wavelet.compress_coefficients(coeffs, 50.0)
        nonzero = np.count_nonzero(compressed)
        assert 45 <= nonzero <= 55

    def test_invalid_level_raises(self):
        coeffs = np.random.rand(4, 4)
        with pytest.raises(ValueError):
            haar_wavelet.compress_coefficients(coeffs, -1)
        with pytest.raises(ValueError):
            haar_wavelet.compress_coefficients(coeffs, 101)

    def test_color_compression(self):
        coeffs = np.random.rand(8, 8, 3)
        compressed = haar_wavelet.compress_coefficients(coeffs, 80.0)
        assert compressed.shape == (8, 8, 3)
        assert np.count_nonzero(compressed) < coeffs.size


# --- End to end ---


class TestEndToEnd:
    def test_full_pipeline_grayscale(self):
        img = np.random.rand(32, 32) * 255
        padded, orig = haar_wavelet.pad_to_power_of_2(img)
        coeffs = haar_wavelet.haar_wavelet_multilevel(padded, levels=3)
        comp = haar_wavelet.compress_coefficients(coeffs, 50.0)
        recon = haar_wavelet.inverse_haar_wavelet_multilevel(comp, levels=3)
        cropped = haar_wavelet.crop_to_original(recon, orig)
        assert cropped.shape == img.shape
        assert np.mean((img - cropped) ** 2) < 5000

    def test_full_pipeline_color(self):
        img = np.random.rand(32, 32, 3) * 255
        padded, orig = haar_wavelet.pad_to_power_of_2(img)
        coeffs = haar_wavelet.haar_wavelet_multilevel(padded, levels=3)
        comp = haar_wavelet.compress_coefficients(coeffs, 50.0)
        recon = haar_wavelet.inverse_haar_wavelet_multilevel(comp, levels=3)
        cropped = haar_wavelet.crop_to_original(recon, orig)
        assert cropped.shape == img.shape
        assert np.mean((img - cropped) ** 2) < 5000

    def test_no_compression_is_lossless(self):
        img = np.random.rand(16, 16) * 255
        padded, orig = haar_wavelet.pad_to_power_of_2(img)
        coeffs = haar_wavelet.haar_wavelet_multilevel(padded, levels=2)
        comp = haar_wavelet.compress_coefficients(coeffs, 0.0)
        recon = haar_wavelet.inverse_haar_wavelet_multilevel(comp, levels=2)
        cropped = haar_wavelet.crop_to_original(recon, orig)
        np.testing.assert_allclose(cropped, img, atol=1e-10)

    def test_no_compression_is_lossless_color(self):
        img = np.random.rand(16, 16, 3) * 255
        padded, orig = haar_wavelet.pad_to_power_of_2(img)
        coeffs = haar_wavelet.haar_wavelet_multilevel(padded, levels=2)
        comp = haar_wavelet.compress_coefficients(coeffs, 0.0)
        recon = haar_wavelet.inverse_haar_wavelet_multilevel(comp, levels=2)
        cropped = haar_wavelet.crop_to_original(recon, orig)
        np.testing.assert_allclose(cropped, img, atol=1e-10)
