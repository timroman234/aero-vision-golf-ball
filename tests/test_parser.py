"""Tests for YOLO annotation parser."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from utils.parser import (
    BoundingBox,
    YOLOAnnotation,
    denormalize_bbox,
    normalize_bbox,
    parse_yolo_annotation,
)


class TestParseYoloAnnotation:
    """Tests for parse_yolo_annotation function."""

    def test_parse_single_annotation(self, tmp_path):
        """Test parsing a file with a single annotation."""
        label_file = tmp_path / "test.txt"
        label_file.write_text("0 0.5 0.5 0.2 0.3")

        annotations = parse_yolo_annotation(label_file)

        assert len(annotations) == 1
        assert annotations[0].class_id == 0
        assert annotations[0].x_center == 0.5
        assert annotations[0].y_center == 0.5
        assert annotations[0].width == 0.2
        assert annotations[0].height == 0.3

    def test_parse_multiple_annotations(self, tmp_path):
        """Test parsing a file with multiple annotations."""
        label_file = tmp_path / "test.txt"
        label_file.write_text("0 0.5 0.5 0.2 0.3\n1 0.3 0.7 0.1 0.15")

        annotations = parse_yolo_annotation(label_file)

        assert len(annotations) == 2
        assert annotations[0].class_id == 0
        assert annotations[1].class_id == 1

    def test_parse_empty_file(self, tmp_path):
        """Test parsing an empty file."""
        label_file = tmp_path / "test.txt"
        label_file.write_text("")

        annotations = parse_yolo_annotation(label_file)

        assert len(annotations) == 0

    def test_parse_nonexistent_file(self, tmp_path):
        """Test parsing a non-existent file."""
        label_file = tmp_path / "nonexistent.txt"

        annotations = parse_yolo_annotation(label_file)

        assert len(annotations) == 0

    def test_parse_ignores_blank_lines(self, tmp_path):
        """Test that blank lines are ignored."""
        label_file = tmp_path / "test.txt"
        label_file.write_text("0 0.5 0.5 0.2 0.3\n\n1 0.3 0.7 0.1 0.15\n")

        annotations = parse_yolo_annotation(label_file)

        assert len(annotations) == 2


class TestDenormalizeBbox:
    """Tests for denormalize_bbox function."""

    def test_center_box(self):
        """Test denormalizing a box at center of image."""
        yolo_box = YOLOAnnotation(
            class_id=0,
            x_center=0.5,
            y_center=0.5,
            width=0.2,
            height=0.2
        )

        bbox = denormalize_bbox(yolo_box, img_width=100, img_height=100)

        assert bbox.x1 == 40
        assert bbox.y1 == 40
        assert bbox.x2 == 60
        assert bbox.y2 == 60

    def test_corner_box(self):
        """Test denormalizing a box at corner of image."""
        yolo_box = YOLOAnnotation(
            class_id=0,
            x_center=0.1,
            y_center=0.1,
            width=0.2,
            height=0.2
        )

        bbox = denormalize_bbox(yolo_box, img_width=100, img_height=100)

        # Should clamp to image boundaries
        assert bbox.x1 == 0
        assert bbox.y1 == 0
        assert bbox.x2 == 20
        assert bbox.y2 == 20

    def test_preserves_class_id(self):
        """Test that class ID is preserved."""
        yolo_box = YOLOAnnotation(
            class_id=5,
            x_center=0.5,
            y_center=0.5,
            width=0.1,
            height=0.1
        )

        bbox = denormalize_bbox(yolo_box, img_width=100, img_height=100)

        assert bbox.class_id == 5

    def test_rectangular_image(self):
        """Test denormalizing on a non-square image."""
        yolo_box = YOLOAnnotation(
            class_id=0,
            x_center=0.5,
            y_center=0.5,
            width=0.2,
            height=0.2
        )

        bbox = denormalize_bbox(yolo_box, img_width=200, img_height=100)

        assert bbox.x2 - bbox.x1 == 40  # 0.2 * 200
        assert bbox.y2 - bbox.y1 == 20  # 0.2 * 100


class TestNormalizeBbox:
    """Tests for normalize_bbox function."""

    def test_round_trip_conversion(self):
        """Test that normalizing and denormalizing gives original box."""
        original_yolo = YOLOAnnotation(
            class_id=0,
            x_center=0.5,
            y_center=0.5,
            width=0.2,
            height=0.3
        )

        bbox = denormalize_bbox(original_yolo, 100, 100)
        recovered_yolo = normalize_bbox(bbox, 100, 100)

        assert abs(recovered_yolo.x_center - original_yolo.x_center) < 0.02
        assert abs(recovered_yolo.y_center - original_yolo.y_center) < 0.02
        assert abs(recovered_yolo.width - original_yolo.width) < 0.02
        assert abs(recovered_yolo.height - original_yolo.height) < 0.02
