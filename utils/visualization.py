"""Visualization utilities for bounding boxes and comparisons."""

from typing import Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np

from utils.parser import BoundingBox


# Default color palette (BGR format for OpenCV)
COLORS = {
    "green": (0, 255, 0),      # Ground truth
    "red": (0, 0, 255),        # Prediction (FP)
    "blue": (255, 0, 0),       # Prediction (TP)
    "yellow": (0, 255, 255),   # Intersection
    "white": (255, 255, 255),
    "black": (0, 0, 0),
}


def draw_bboxes(
    image: np.ndarray,
    bboxes: Sequence[BoundingBox | tuple],
    color: tuple[int, int, int] = COLORS["green"],
    thickness: int = 2,
    labels: list[str] | None = None,
    copy: bool = True
) -> np.ndarray:
    """
    Draw bounding boxes on an image.

    Args:
        image: Input image (BGR format)
        bboxes: List of bounding boxes to draw
        color: BGR color tuple for the boxes
        thickness: Line thickness in pixels
        labels: Optional list of labels for each box
        copy: If True, draw on a copy of the image

    Returns:
        Image with bounding boxes drawn
    """
    if copy:
        image = image.copy()

    for i, bbox in enumerate(bboxes):
        if isinstance(bbox, BoundingBox):
            x1, y1, x2, y2 = bbox.x1, bbox.y1, bbox.x2, bbox.y2
        else:
            x1, y1, x2, y2 = bbox[:4]

        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

        if labels and i < len(labels):
            label = labels[i]
            font_scale = 0.5
            font_thickness = 1
            (text_w, text_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
            )

            # Draw label background
            cv2.rectangle(
                image,
                (x1, y1 - text_h - 8),
                (x1 + text_w + 4, y1),
                color,
                -1
            )
            cv2.putText(
                image, label, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                COLORS["white"] if sum(color) < 400 else COLORS["black"],
                font_thickness
            )

    return image


def draw_iou_overlay(
    image: np.ndarray,
    box_gt: BoundingBox | tuple,
    box_pred: BoundingBox | tuple,
    iou_score: float,
    copy: bool = True
) -> np.ndarray:
    """
    Draw IoU visualization with ground truth, prediction, and intersection.

    Args:
        image: Input image (BGR format)
        box_gt: Ground truth bounding box
        box_pred: Prediction bounding box
        iou_score: Pre-calculated IoU score
        copy: If True, draw on a copy of the image

    Returns:
        Image with IoU visualization
    """
    if copy:
        image = image.copy()

    # Extract coordinates
    if isinstance(box_gt, BoundingBox):
        gt_x1, gt_y1, gt_x2, gt_y2 = box_gt.x1, box_gt.y1, box_gt.x2, box_gt.y2
    else:
        gt_x1, gt_y1, gt_x2, gt_y2 = box_gt[:4]

    if isinstance(box_pred, BoundingBox):
        pred_x1, pred_y1, pred_x2, pred_y2 = box_pred.x1, box_pred.y1, box_pred.x2, box_pred.y2
    else:
        pred_x1, pred_y1, pred_x2, pred_y2 = box_pred[:4]

    # Calculate intersection
    inter_x1 = max(gt_x1, pred_x1)
    inter_y1 = max(gt_y1, pred_y1)
    inter_x2 = min(gt_x2, pred_x2)
    inter_y2 = min(gt_y2, pred_y2)

    # Draw intersection (if exists)
    if inter_x2 > inter_x1 and inter_y2 > inter_y1:
        overlay = image.copy()
        cv2.rectangle(overlay, (inter_x1, inter_y1), (inter_x2, inter_y2),
                      COLORS["yellow"], -1)
        cv2.addWeighted(overlay, 0.3, image, 0.7, 0, image)

    # Draw ground truth (green)
    cv2.rectangle(image, (gt_x1, gt_y1), (gt_x2, gt_y2), COLORS["green"], 2)

    # Draw prediction (blue if TP, red if FP)
    pred_color = COLORS["blue"] if iou_score >= 0.5 else COLORS["red"]
    cv2.rectangle(image, (pred_x1, pred_y1), (pred_x2, pred_y2), pred_color, 2)

    # Draw IoU score
    h, w = image.shape[:2]
    text = f"IoU: {iou_score:.3f}"
    font_scale = 0.8
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)

    cv2.rectangle(image, (10, 10), (20 + text_w, 20 + text_h + 10), (0, 0, 0), -1)
    cv2.putText(image, text, (15, 15 + text_h), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, COLORS["white"], 2)

    return image


def create_comparison_plot(
    original: np.ndarray,
    augmented: np.ndarray,
    original_preds: list[dict] | None = None,
    augmented_preds: list[dict] | None = None,
    title: str = "Original vs Augmented"
) -> plt.Figure:
    """
    Create a side-by-side comparison plot of original and augmented images.

    Args:
        original: Original image (BGR format)
        augmented: Augmented image (BGR format)
        original_preds: Optional predictions for original image
        augmented_preds: Optional predictions for augmented image
        title: Plot title

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    # Convert BGR to RGB for matplotlib
    orig_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    aug_rgb = cv2.cvtColor(augmented, cv2.COLOR_BGR2RGB)

    # Draw predictions if provided
    if original_preds:
        for pred in original_preds:
            x, y = int(pred["x"]), int(pred["y"])
            w, h = int(pred["width"]), int(pred["height"])
            conf = pred["confidence"]
            x1, y1 = x - w//2, y - h//2
            x2, y2 = x + w//2, y + h//2
            cv2.rectangle(orig_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(orig_rgb, f"{conf:.2f}", (x1, y1-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    if augmented_preds:
        for pred in augmented_preds:
            x, y = int(pred["x"]), int(pred["y"])
            w, h = int(pred["width"]), int(pred["height"])
            conf = pred["confidence"]
            x1, y1 = x - w//2, y - h//2
            x2, y2 = x + w//2, y + h//2
            cv2.rectangle(aug_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(aug_rgb, f"{conf:.2f}", (x1, y1-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    axes[0].imshow(orig_rgb)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(aug_rgb)
    axes[1].set_title("Augmented")
    axes[1].axis("off")

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()

    return fig


def create_iou_matrix_plot(
    iou_matrix: np.ndarray,
    gt_labels: list[str] | None = None,
    pred_labels: list[str] | None = None,
    threshold: float = 0.5
) -> plt.Figure:
    """
    Create a heatmap visualization of an IoU matrix.

    Args:
        iou_matrix: 2D array of IoU scores (gt x pred)
        gt_labels: Labels for ground truth boxes
        pred_labels: Labels for prediction boxes
        threshold: IoU threshold for highlighting matches

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(iou_matrix, cmap="RdYlGn", vmin=0, vmax=1)

    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel("IoU Score", rotation=-90, va="bottom")

    # Set ticks
    if gt_labels:
        ax.set_yticks(range(len(gt_labels)))
        ax.set_yticklabels(gt_labels)
    if pred_labels:
        ax.set_xticks(range(len(pred_labels)))
        ax.set_xticklabels(pred_labels, rotation=45, ha="right")

    # Add text annotations
    for i in range(iou_matrix.shape[0]):
        for j in range(iou_matrix.shape[1]):
            value = iou_matrix[i, j]
            color = "white" if value < 0.5 else "black"
            text = ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                          color=color, fontsize=8)

            # Highlight matches above threshold
            if value >= threshold:
                rect = plt.Rectangle((j-0.5, i-0.5), 1, 1, fill=False,
                                     edgecolor="blue", linewidth=2)
                ax.add_patch(rect)

    ax.set_xlabel("Predictions")
    ax.set_ylabel("Ground Truth")
    ax.set_title(f"IoU Matrix (threshold={threshold})")

    plt.tight_layout()
    return fig


def display_image(
    image: np.ndarray,
    title: str = "Image",
    figsize: tuple[int, int] = (10, 8)
) -> plt.Figure:
    """
    Display an image using matplotlib.

    Args:
        image: Image to display (BGR or RGB format)
        title: Window title
        figsize: Figure size (width, height) in inches

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Convert BGR to RGB if needed
    if len(image.shape) == 3 and image.shape[2] == 3:
        # Assume BGR if it looks like OpenCV loaded it
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image_rgb = image

    ax.imshow(image_rgb)
    ax.set_title(title)
    ax.axis("off")

    plt.tight_layout()
    return fig
