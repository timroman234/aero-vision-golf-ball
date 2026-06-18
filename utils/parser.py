"""YOLO annotation parsing utilities (REQ-1)."""

from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np


class BoundingBox(NamedTuple):
    """Bounding box in pixel coordinates (x1, y1, x2, y2)."""
    x1: int
    y1: int
    x2: int
    y2: int
    class_id: int = 0


class YOLOAnnotation(NamedTuple):
    """YOLO format annotation (normalized coordinates)."""
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float


def parse_yolo_annotation(label_path: str | Path) -> list[YOLOAnnotation]:
    """
    Parse a YOLO format annotation file.

    YOLO format: <class_id> <x_center> <y_center> <width> <height>
    All coordinates are normalized (0-1).

    Args:
        label_path: Path to the .txt label file

    Returns:
        List of YOLOAnnotation objects
    """
    label_path = Path(label_path)
    annotations = []

    if not label_path.exists():
        return annotations

    with open(label_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])

                annotations.append(YOLOAnnotation(
                    class_id=class_id,
                    x_center=x_center,
                    y_center=y_center,
                    width=width,
                    height=height
                ))

    return annotations


def denormalize_bbox(
    yolo_box: YOLOAnnotation,
    img_width: int,
    img_height: int
) -> BoundingBox:
    """
    Convert YOLO normalized coordinates to pixel coordinates.

    YOLO format uses center-based coordinates normalized to 0-1.
    This converts to corner-based pixel coordinates (x1, y1, x2, y2).

    Args:
        yolo_box: YOLO annotation with normalized coordinates
        img_width: Image width in pixels
        img_height: Image height in pixels

    Returns:
        BoundingBox with pixel coordinates
    """
    x_center = yolo_box.x_center * img_width
    y_center = yolo_box.y_center * img_height
    box_width = yolo_box.width * img_width
    box_height = yolo_box.height * img_height

    x1 = int(x_center - box_width / 2)
    y1 = int(y_center - box_height / 2)
    x2 = int(x_center + box_width / 2)
    y2 = int(y_center + box_height / 2)

    # Clamp to image boundaries
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(img_width, x2)
    y2 = min(img_height, y2)

    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, class_id=yolo_box.class_id)


def normalize_bbox(
    bbox: BoundingBox,
    img_width: int,
    img_height: int
) -> YOLOAnnotation:
    """
    Convert pixel coordinates to YOLO normalized coordinates.

    Args:
        bbox: Bounding box with pixel coordinates (x1, y1, x2, y2)
        img_width: Image width in pixels
        img_height: Image height in pixels

    Returns:
        YOLOAnnotation with normalized coordinates
    """
    box_width = bbox.x2 - bbox.x1
    box_height = bbox.y2 - bbox.y1
    x_center = (bbox.x1 + box_width / 2) / img_width
    y_center = (bbox.y1 + box_height / 2) / img_height

    return YOLOAnnotation(
        class_id=bbox.class_id,
        x_center=x_center,
        y_center=y_center,
        width=box_width / img_width,
        height=box_height / img_height
    )


def load_image_with_annotations(
    image_path: str | Path,
    label_path: str | Path | None = None
) -> tuple[np.ndarray, list[BoundingBox]]:
    """
    Load an image and its corresponding YOLO annotations.

    If label_path is not provided, it will be inferred from the image path
    by replacing the images directory with labels and changing extension to .txt.

    Args:
        image_path: Path to the image file
        label_path: Optional path to the label file

    Returns:
        Tuple of (image as numpy array, list of BoundingBox objects)
    """
    image_path = Path(image_path)

    # Load image
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    img_height, img_width = image.shape[:2]

    # Infer label path if not provided
    if label_path is None:
        # Replace 'images' with 'labels' in path and change extension
        label_path = Path(
            str(image_path)
            .replace("images", "labels")
            .replace(image_path.suffix, ".txt")
        )
    else:
        label_path = Path(label_path)

    # Parse annotations
    yolo_annotations = parse_yolo_annotation(label_path)

    # Convert to pixel coordinates
    bboxes = [
        denormalize_bbox(ann, img_width, img_height)
        for ann in yolo_annotations
    ]

    return image, bboxes


def get_image_label_pairs(data_dir: str | Path) -> list[tuple[Path, Path]]:
    """
    Get all image-label pairs from a YOLO dataset directory.

    Expected structure:
        data_dir/
            images/
                image1.jpg
                image2.jpg
            labels/
                image1.txt
                image2.txt

    Args:
        data_dir: Path to the dataset directory (train/valid/test)

    Returns:
        List of (image_path, label_path) tuples
    """
    data_dir = Path(data_dir)
    images_dir = data_dir / "images"
    labels_dir = data_dir / "labels"

    pairs = []

    if not images_dir.exists():
        return pairs

    for image_path in sorted(images_dir.iterdir()):
        if image_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
            label_path = labels_dir / f"{image_path.stem}.txt"
            pairs.append((image_path, label_path))

    return pairs
