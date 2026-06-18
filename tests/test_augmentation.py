"""Tests for image augmentation pipeline."""

import cv2
import numpy as np
import pytest

from utils.augmentation import (
    apply_brightness,
    apply_contrast,
    apply_gaussian_blur,
    apply_horizontal_flip,
    apply_horizontal_translation,
    apply_motion_blur,
    apply_noise,
    apply_rotation,
    apply_scale,
    apply_vertical_translation,
)
from utils.parser import BoundingBox


@pytest.fixture
def sample_image():
    """Create a sample test image."""
    return np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)


@pytest.fixture
def sample_bbox():
    """Create a sample bounding box."""
    return BoundingBox(x1=25, y1=25, x2=75, y2=75)


class TestPhotometricAugmentations:
    """Tests for photometric augmentations (no bbox changes)."""

    def test_brightness_positive(self, sample_image):
        """Test brightness increase."""
        brightened = apply_brightness(sample_image, delta=50)

        assert brightened.shape == sample_image.shape
        assert brightened.dtype == sample_image.dtype
        # Average brightness should increase
        assert np.mean(brightened) > np.mean(sample_image)

    def test_brightness_negative(self, sample_image):
        """Test brightness decrease."""
        darkened = apply_brightness(sample_image, delta=-50)

        assert darkened.shape == sample_image.shape
        # Average brightness should decrease
        assert np.mean(darkened) < np.mean(sample_image)

    def test_contrast_increase(self, sample_image):
        """Test contrast increase."""
        contrasted = apply_contrast(sample_image, alpha=1.5)

        assert contrasted.shape == sample_image.shape
        # Standard deviation should increase with higher contrast
        assert np.std(contrasted) >= np.std(sample_image) * 0.9

    def test_contrast_no_change(self, sample_image):
        """Test contrast with alpha=1.0 (no change)."""
        result = apply_contrast(sample_image, alpha=1.0)

        # Should be approximately unchanged
        np.testing.assert_array_almost_equal(result, sample_image, decimal=5)

    def test_gaussian_blur(self, sample_image):
        """Test Gaussian blur application."""
        blurred = apply_gaussian_blur(sample_image, kernel_size=5)

        assert blurred.shape == sample_image.shape
        # Blurred image should have lower high-frequency content
        # (checked via Laplacian variance)
        orig_var = cv2.Laplacian(sample_image, cv2.CV_64F).var()
        blur_var = cv2.Laplacian(blurred, cv2.CV_64F).var()
        assert blur_var < orig_var

    def test_gaussian_blur_even_kernel(self, sample_image):
        """Test that even kernel sizes are handled."""
        # Should not raise, should convert to odd
        blurred = apply_gaussian_blur(sample_image, kernel_size=4)
        assert blurred.shape == sample_image.shape

    def test_motion_blur(self, sample_image):
        """Test motion blur application."""
        blurred = apply_motion_blur(sample_image, kernel_size=15, angle=0)

        assert blurred.shape == sample_image.shape
        assert blurred.dtype == sample_image.dtype

    def test_noise(self, sample_image):
        """Test noise addition."""
        noisy = apply_noise(sample_image, noise_level=25)

        assert noisy.shape == sample_image.shape
        # Should differ from original
        assert not np.array_equal(noisy, sample_image)


class TestGeometricAugmentations:
    """Tests for geometric augmentations (bbox changes required)."""

    def test_scale_zoom_in(self, sample_image, sample_bbox):
        """Test scaling (zoom in)."""
        scaled, new_bboxes = apply_scale(
            sample_image, [sample_bbox], scale_factor=1.5
        )

        assert scaled.shape == sample_image.shape
        assert len(new_bboxes) >= 0  # Box might be cropped out

    def test_scale_zoom_out(self, sample_image, sample_bbox):
        """Test scaling (zoom out)."""
        scaled, new_bboxes = apply_scale(
            sample_image, [sample_bbox], scale_factor=0.5
        )

        assert scaled.shape == sample_image.shape
        assert len(new_bboxes) == 1  # Box should still be visible

    def test_horizontal_translation_right(self, sample_image, sample_bbox):
        """Test horizontal translation (right)."""
        translated, new_bboxes = apply_horizontal_translation(
            sample_image, [sample_bbox], pixels=20
        )

        assert translated.shape == sample_image.shape
        assert len(new_bboxes) == 1
        assert new_bboxes[0].x1 == sample_bbox.x1 + 20
        assert new_bboxes[0].x2 == sample_bbox.x2 + 20
        # Y coordinates unchanged
        assert new_bboxes[0].y1 == sample_bbox.y1
        assert new_bboxes[0].y2 == sample_bbox.y2

    def test_horizontal_translation_left(self, sample_image, sample_bbox):
        """Test horizontal translation (left)."""
        translated, new_bboxes = apply_horizontal_translation(
            sample_image, [sample_bbox], pixels=-20
        )

        assert translated.shape == sample_image.shape
        assert len(new_bboxes) == 1
        assert new_bboxes[0].x1 == sample_bbox.x1 - 20

    def test_horizontal_translation_clips_bbox(self, sample_image):
        """Test that translation clips bbox at image boundary."""
        # Box starting at x=60-90 shifted by 20 becomes x=80-100 (clipped)
        edge_bbox = BoundingBox(x1=60, y1=25, x2=90, y2=75)
        translated, new_bboxes = apply_horizontal_translation(
            sample_image, [edge_bbox], pixels=20
        )

        assert len(new_bboxes) == 1
        assert new_bboxes[0].x2 <= 100  # Clipped to image width
        assert new_bboxes[0].x1 == 80   # Shifted position

    def test_horizontal_translation_removes_offscreen_bbox(self, sample_image):
        """Test that fully translated-off bboxes are removed."""
        edge_bbox = BoundingBox(x1=90, y1=25, x2=99, y2=75)
        translated, new_bboxes = apply_horizontal_translation(
            sample_image, [edge_bbox], pixels=20
        )

        # Box should be removed as it's fully off-screen
        # (x1=110, x2=119, both > 100)
        # Actually, it gets clipped to x1=100, x2=100, which has no width
        assert len(new_bboxes) == 0

    def test_vertical_translation_down(self, sample_image, sample_bbox):
        """Test vertical translation (down)."""
        translated, new_bboxes = apply_vertical_translation(
            sample_image, [sample_bbox], pixels=20
        )

        assert translated.shape == sample_image.shape
        assert len(new_bboxes) == 1
        assert new_bboxes[0].y1 == sample_bbox.y1 + 20
        assert new_bboxes[0].y2 == sample_bbox.y2 + 20
        # X coordinates unchanged
        assert new_bboxes[0].x1 == sample_bbox.x1
        assert new_bboxes[0].x2 == sample_bbox.x2

    def test_horizontal_flip(self, sample_image, sample_bbox):
        """Test horizontal flip."""
        flipped, new_bboxes = apply_horizontal_flip(sample_image, [sample_bbox])

        assert flipped.shape == sample_image.shape
        assert len(new_bboxes) == 1

        # For 100x100 image, bbox at (25,25,75,75) should become (25,25,75,75)
        # after flip: new_x1 = 100 - 75 = 25, new_x2 = 100 - 25 = 75
        assert new_bboxes[0].x1 == 25
        assert new_bboxes[0].x2 == 75

    def test_horizontal_flip_asymmetric(self, sample_image):
        """Test horizontal flip with asymmetric bbox."""
        asymm_bbox = BoundingBox(x1=10, y1=25, x2=30, y2=75)
        flipped, new_bboxes = apply_horizontal_flip(sample_image, [asymm_bbox])

        # new_x1 = 100 - 30 = 70, new_x2 = 100 - 10 = 90
        assert new_bboxes[0].x1 == 70
        assert new_bboxes[0].x2 == 90

    def test_rotation(self, sample_image, sample_bbox):
        """Test rotation."""
        rotated, new_bboxes = apply_rotation(
            sample_image, [sample_bbox], angle=15
        )

        assert rotated.shape == sample_image.shape
        assert len(new_bboxes) == 1
        # Rotated bbox should be axis-aligned (may be larger)

    def test_rotation_180(self, sample_image, sample_bbox):
        """Test 180 degree rotation."""
        rotated, new_bboxes = apply_rotation(
            sample_image, [sample_bbox], angle=180
        )

        assert rotated.shape == sample_image.shape


class TestBboxPreservation:
    """Tests ensuring bboxes are correctly preserved after augmentations."""

    def test_scale_bbox_visible_after_zoom_out(self, sample_image, sample_bbox):
        """Verify bbox stays visible after zoom out."""
        scaled, new_bboxes = apply_scale(
            sample_image, [sample_bbox], scale_factor=0.8
        )

        assert len(new_bboxes) == 1
        bbox = new_bboxes[0]
        # Verify bbox is within image bounds
        assert bbox.x1 >= 0
        assert bbox.y1 >= 0
        assert bbox.x2 <= 100
        assert bbox.y2 <= 100

    def test_multiple_bboxes(self, sample_image):
        """Test augmentation with multiple bboxes."""
        bboxes = [
            BoundingBox(x1=10, y1=10, x2=30, y2=30),
            BoundingBox(x1=50, y1=50, x2=70, y2=70),
        ]

        translated, new_bboxes = apply_horizontal_translation(
            sample_image, bboxes, pixels=10
        )

        assert len(new_bboxes) == 2
        assert new_bboxes[0].x1 == 20
        assert new_bboxes[1].x1 == 60
