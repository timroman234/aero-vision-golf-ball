"""IoU calculation and detection metrics (REQ-2)."""

from typing import Literal

import numpy as np

from utils.parser import BoundingBox


def calculate_iou(
    box_a: BoundingBox | tuple[int, int, int, int],
    box_b: BoundingBox | tuple[int, int, int, int]
) -> float:
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.

    IoU = Area of Intersection / Area of Union

    This is a pure Python/NumPy implementation with no framework dependencies.

    Args:
        box_a: First bounding box (x1, y1, x2, y2)
        box_b: Second bounding box (x1, y1, x2, y2)

    Returns:
        IoU score between 0 and 1
    """
    # Extract coordinates
    if isinstance(box_a, BoundingBox):
        a_x1, a_y1, a_x2, a_y2 = box_a.x1, box_a.y1, box_a.x2, box_a.y2
    else:
        a_x1, a_y1, a_x2, a_y2 = box_a

    if isinstance(box_b, BoundingBox):
        b_x1, b_y1, b_x2, b_y2 = box_b.x1, box_b.y1, box_b.x2, box_b.y2
    else:
        b_x1, b_y1, b_x2, b_y2 = box_b

    # Calculate intersection coordinates
    inter_x1 = max(a_x1, b_x1)
    inter_y1 = max(a_y1, b_y1)
    inter_x2 = min(a_x2, b_x2)
    inter_y2 = min(a_y2, b_y2)

    # Calculate intersection area
    inter_width = max(0, inter_x2 - inter_x1)
    inter_height = max(0, inter_y2 - inter_y1)
    intersection_area = inter_width * inter_height

    # Calculate areas of both boxes
    area_a = (a_x2 - a_x1) * (a_y2 - a_y1)
    area_b = (b_x2 - b_x1) * (b_y2 - b_y1)

    # Calculate union area
    union_area = area_a + area_b - intersection_area

    # Avoid division by zero
    if union_area == 0:
        return 0.0

    iou = intersection_area / union_area
    return float(iou)


def classify_detection(
    iou_score: float,
    threshold: float = 0.5
) -> Literal["TP", "FP"]:
    """
    Classify a detection as True Positive or False Positive based on IoU threshold.

    Args:
        iou_score: The IoU score between prediction and ground truth
        threshold: The IoU threshold for considering a match (default: 0.5)

    Returns:
        "TP" if IoU >= threshold, "FP" otherwise
    """
    return "TP" if iou_score >= threshold else "FP"


def generate_map_comparison_matrix() -> list[dict]:
    """
    Generate a comparison matrix demonstrating mAP@0.50 vs mAP@0.75.

    This shows how the same predictions can be classified differently
    depending on the IoU threshold used for mAP calculation.

    Returns:
        List of dictionaries with ground truth, prediction, IoU, and classifications
    """
    test_cases = [
        # Ground Truth box, Prediction box
        ((100, 100, 200, 200), (110, 110, 220, 220)),  # Slight offset
        ((50, 50, 150, 150), (55, 55, 145, 145)),      # Good overlap
        ((200, 200, 300, 300), (250, 250, 350, 350)),  # Poor overlap
        ((0, 0, 100, 100), (10, 10, 110, 110)),        # Minor shift
        ((150, 150, 250, 250), (150, 150, 250, 250)),  # Perfect match
    ]

    results = []

    for gt_box, pred_box in test_cases:
        iou = calculate_iou(gt_box, pred_box)

        results.append({
            "ground_truth": gt_box,
            "prediction": pred_box,
            "iou": round(iou, 3),
            "mAP@0.50": classify_detection(iou, 0.50),
            "mAP@0.75": classify_detection(iou, 0.75),
        })

    return results


def calculate_batch_iou(
    gt_boxes: list[BoundingBox | tuple],
    pred_boxes: list[BoundingBox | tuple]
) -> np.ndarray:
    """
    Calculate IoU matrix between all ground truth and prediction boxes.

    Args:
        gt_boxes: List of ground truth bounding boxes
        pred_boxes: List of prediction bounding boxes

    Returns:
        NumPy array of shape (len(gt_boxes), len(pred_boxes)) containing IoU scores
    """
    n_gt = len(gt_boxes)
    n_pred = len(pred_boxes)

    iou_matrix = np.zeros((n_gt, n_pred))

    for i, gt_box in enumerate(gt_boxes):
        for j, pred_box in enumerate(pred_boxes):
            iou_matrix[i, j] = calculate_iou(gt_box, pred_box)

    return iou_matrix


def match_predictions(
    gt_boxes: list[BoundingBox | tuple],
    pred_boxes: list[BoundingBox | tuple],
    iou_threshold: float = 0.5
) -> tuple[list[int], list[int], list[int]]:
    """
    Match predictions to ground truth boxes using greedy assignment.

    Args:
        gt_boxes: List of ground truth bounding boxes
        pred_boxes: List of prediction bounding boxes
        iou_threshold: Minimum IoU for a valid match

    Returns:
        Tuple of (matched_gt_indices, matched_pred_indices, unmatched_pred_indices)
    """
    if not gt_boxes or not pred_boxes:
        return [], [], list(range(len(pred_boxes)))

    iou_matrix = calculate_batch_iou(gt_boxes, pred_boxes)

    matched_gt = []
    matched_pred = []
    unmatched_pred = list(range(len(pred_boxes)))

    # Greedy matching: assign predictions to ground truth in order of IoU
    while True:
        # Find the best remaining match
        max_iou = 0
        best_gt_idx = -1
        best_pred_idx = -1

        for i in range(len(gt_boxes)):
            if i in matched_gt:
                continue
            for j in unmatched_pred:
                if iou_matrix[i, j] > max_iou:
                    max_iou = iou_matrix[i, j]
                    best_gt_idx = i
                    best_pred_idx = j

        if max_iou < iou_threshold:
            break

        matched_gt.append(best_gt_idx)
        matched_pred.append(best_pred_idx)
        unmatched_pred.remove(best_pred_idx)

    return matched_gt, matched_pred, unmatched_pred
