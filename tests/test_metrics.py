"""Tests for IoU metrics."""

import numpy as np
import pytest

from utils.metrics import (
    calculate_batch_iou,
    calculate_iou,
    classify_detection,
    generate_map_comparison_matrix,
    match_predictions,
)
from utils.parser import BoundingBox


class TestCalculateIou:
    """Tests for calculate_iou function."""

    def test_perfect_overlap(self):
        """Test IoU of identical boxes is 1.0."""
        box = (100, 100, 200, 200)
        iou = calculate_iou(box, box)
        assert iou == 1.0

    def test_no_overlap(self):
        """Test IoU of non-overlapping boxes is 0.0."""
        box_a = (0, 0, 50, 50)
        box_b = (100, 100, 150, 150)
        iou = calculate_iou(box_a, box_b)
        assert iou == 0.0

    def test_partial_overlap(self):
        """Test IoU of partially overlapping boxes."""
        box_a = (100, 100, 200, 200)
        box_b = (110, 110, 220, 220)
        iou = calculate_iou(box_a, box_b)

        # Manual calculation:
        # Intersection: (110,110) to (200,200) = 90x90 = 8100
        # Union: 10000 + 12100 - 8100 = 14000
        # IoU = 8100 / 14000 ≈ 0.578
        assert 0.55 < iou < 0.60

    def test_50_percent_overlap(self):
        """Test IoU of boxes with 50% overlap."""
        box_a = (0, 0, 100, 100)
        box_b = (50, 0, 150, 100)
        iou = calculate_iou(box_a, box_b)

        # Intersection: 50x100 = 5000
        # Union: 10000 + 10000 - 5000 = 15000
        # IoU = 5000 / 15000 ≈ 0.333
        assert 0.32 < iou < 0.35

    def test_bounding_box_objects(self):
        """Test IoU with BoundingBox objects."""
        box_a = BoundingBox(x1=100, y1=100, x2=200, y2=200)
        box_b = BoundingBox(x1=100, y1=100, x2=200, y2=200)
        iou = calculate_iou(box_a, box_b)
        assert iou == 1.0

    def test_one_box_inside_other(self):
        """Test IoU when one box is inside the other."""
        outer = (0, 0, 100, 100)
        inner = (25, 25, 75, 75)
        iou = calculate_iou(outer, inner)

        # Inner area: 50x50 = 2500
        # Outer area: 100x100 = 10000
        # Intersection = inner = 2500
        # Union = 10000
        # IoU = 2500 / 10000 = 0.25
        assert iou == 0.25

    def test_edge_touching(self):
        """Test IoU when boxes touch at edge."""
        box_a = (0, 0, 50, 50)
        box_b = (50, 0, 100, 50)
        iou = calculate_iou(box_a, box_b)
        assert iou == 0.0

    def test_zero_area_box(self):
        """Test IoU with zero-area box."""
        box_a = (0, 0, 0, 0)
        box_b = (0, 0, 50, 50)
        iou = calculate_iou(box_a, box_b)
        assert iou == 0.0


class TestClassifyDetection:
    """Tests for classify_detection function."""

    def test_true_positive_at_default_threshold(self):
        """Test TP classification at default 0.5 threshold."""
        assert classify_detection(0.6, 0.5) == "TP"
        assert classify_detection(0.5, 0.5) == "TP"

    def test_false_positive_at_default_threshold(self):
        """Test FP classification at default 0.5 threshold."""
        assert classify_detection(0.4, 0.5) == "FP"
        assert classify_detection(0.0, 0.5) == "FP"

    def test_custom_threshold(self):
        """Test classification with custom threshold."""
        assert classify_detection(0.6, 0.75) == "FP"
        assert classify_detection(0.8, 0.75) == "TP"

    def test_map_demonstration(self):
        """Test the mAP@0.50 vs mAP@0.75 demonstration case."""
        # IoU of 0.55 should be TP@0.50 but FP@0.75
        iou = 0.55
        assert classify_detection(iou, 0.50) == "TP"
        assert classify_detection(iou, 0.75) == "FP"


class TestGenerateMapComparisonMatrix:
    """Tests for generate_map_comparison_matrix function."""

    def test_returns_list(self):
        """Test that function returns a list."""
        results = generate_map_comparison_matrix()
        assert isinstance(results, list)

    def test_contains_expected_fields(self):
        """Test that each result has expected fields."""
        results = generate_map_comparison_matrix()
        for result in results:
            assert "ground_truth" in result
            assert "prediction" in result
            assert "iou" in result
            assert "mAP@0.50" in result
            assert "mAP@0.75" in result

    def test_includes_slight_offset_case(self):
        """Test that the demonstration case with slight offset is included."""
        results = generate_map_comparison_matrix()

        # Find the (100,100,200,200) vs (110,110,220,220) case
        slight_offset = None
        for r in results:
            if r["ground_truth"] == (100, 100, 200, 200):
                slight_offset = r
                break

        assert slight_offset is not None
        assert 0.55 < slight_offset["iou"] < 0.60
        assert slight_offset["mAP@0.50"] == "TP"
        assert slight_offset["mAP@0.75"] == "FP"

    def test_perfect_match_case(self):
        """Test that perfect match case gives IoU of 1.0."""
        results = generate_map_comparison_matrix()

        # Find the perfect match case
        perfect = [r for r in results if r["iou"] == 1.0]
        assert len(perfect) > 0
        assert perfect[0]["mAP@0.50"] == "TP"
        assert perfect[0]["mAP@0.75"] == "TP"


class TestCalculateBatchIou:
    """Tests for calculate_batch_iou function."""

    def test_single_gt_single_pred(self):
        """Test batch IoU with single ground truth and prediction."""
        gt_boxes = [(0, 0, 100, 100)]
        pred_boxes = [(0, 0, 100, 100)]

        iou_matrix = calculate_batch_iou(gt_boxes, pred_boxes)

        assert iou_matrix.shape == (1, 1)
        assert iou_matrix[0, 0] == 1.0

    def test_multiple_boxes(self):
        """Test batch IoU with multiple boxes."""
        gt_boxes = [(0, 0, 100, 100), (200, 200, 300, 300)]
        pred_boxes = [(0, 0, 100, 100), (250, 250, 350, 350)]

        iou_matrix = calculate_batch_iou(gt_boxes, pred_boxes)

        assert iou_matrix.shape == (2, 2)
        assert iou_matrix[0, 0] == 1.0  # Perfect match
        assert iou_matrix[0, 1] == 0.0  # No overlap
        assert iou_matrix[1, 0] == 0.0  # No overlap
        assert iou_matrix[1, 1] > 0     # Partial overlap


class TestMatchPredictions:
    """Tests for match_predictions function."""

    def test_perfect_matching(self):
        """Test matching when all predictions match ground truth."""
        gt_boxes = [(0, 0, 100, 100), (200, 200, 300, 300)]
        pred_boxes = [(0, 0, 100, 100), (200, 200, 300, 300)]

        matched_gt, matched_pred, unmatched = match_predictions(gt_boxes, pred_boxes)

        assert len(matched_gt) == 2
        assert len(matched_pred) == 2
        assert len(unmatched) == 0

    def test_more_predictions_than_gt(self):
        """Test matching with extra predictions."""
        gt_boxes = [(0, 0, 100, 100)]
        pred_boxes = [(0, 0, 100, 100), (200, 200, 300, 300)]

        matched_gt, matched_pred, unmatched = match_predictions(gt_boxes, pred_boxes)

        assert len(matched_gt) == 1
        assert len(matched_pred) == 1
        assert len(unmatched) == 1

    def test_no_matches(self):
        """Test matching when no predictions match."""
        gt_boxes = [(0, 0, 50, 50)]
        pred_boxes = [(200, 200, 250, 250)]

        matched_gt, matched_pred, unmatched = match_predictions(gt_boxes, pred_boxes)

        assert len(matched_gt) == 0
        assert len(matched_pred) == 0
        assert len(unmatched) == 1

    def test_empty_inputs(self):
        """Test matching with empty inputs."""
        matched_gt, matched_pred, unmatched = match_predictions([], [(0, 0, 50, 50)])
        assert len(unmatched) == 1

        matched_gt, matched_pred, unmatched = match_predictions([(0, 0, 50, 50)], [])
        assert len(unmatched) == 0
