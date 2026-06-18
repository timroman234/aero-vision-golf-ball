"""Image augmentation pipeline (REQ-3)."""

import cv2
import numpy as np

from utils.parser import BoundingBox


# =============================================================================
# Photometric Augmentations (do not affect bounding boxes)
# =============================================================================

def apply_brightness(image: np.ndarray, delta: int = 30) -> np.ndarray:
    """
    Adjust image brightness to simulate outdoor lighting conditions.

    Args:
        image: Input image (BGR format)
        delta: Brightness adjustment value (-255 to 255)
               Positive values brighten, negative values darken

    Returns:
        Brightness-adjusted image
    """
    # Convert to HSV for better brightness control
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Adjust value channel
    if delta > 0:
        v = np.clip(v.astype(np.int16) + delta, 0, 255).astype(np.uint8)
    else:
        v = np.clip(v.astype(np.int16) + delta, 0, 255).astype(np.uint8)

    hsv = cv2.merge([h, s, v])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def apply_contrast(image: np.ndarray, alpha: float = 1.2) -> np.ndarray:
    """
    Adjust image contrast.

    Args:
        image: Input image (BGR format)
        alpha: Contrast multiplier (1.0 = no change, >1 = more contrast)

    Returns:
        Contrast-adjusted image
    """
    # Apply contrast using the formula: output = alpha * (input - 128) + 128
    mean = 128
    adjusted = alpha * (image.astype(np.float32) - mean) + mean
    return np.clip(adjusted, 0, 255).astype(np.uint8)


def apply_gaussian_blur(
    image: np.ndarray,
    kernel_size: int = 5
) -> np.ndarray:
    """
    Apply Gaussian blur to simulate motion blur or camera shake.

    Args:
        image: Input image (BGR format)
        kernel_size: Blur kernel size (must be odd number)

    Returns:
        Blurred image
    """
    # Ensure kernel size is odd
    if kernel_size % 2 == 0:
        kernel_size += 1

    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def apply_motion_blur(
    image: np.ndarray,
    kernel_size: int = 15,
    angle: float = 0
) -> np.ndarray:
    """
    Apply directional motion blur to simulate camera movement.

    Args:
        image: Input image (BGR format)
        kernel_size: Length of the motion blur
        angle: Direction of motion in degrees (0 = horizontal)

    Returns:
        Motion-blurred image
    """
    # Create motion blur kernel
    kernel = np.zeros((kernel_size, kernel_size))
    kernel[kernel_size // 2, :] = np.ones(kernel_size)

    # Rotate kernel for angled motion
    if angle != 0:
        center = (kernel_size // 2, kernel_size // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1)
        kernel = cv2.warpAffine(kernel, rotation_matrix, (kernel_size, kernel_size))

    kernel = kernel / kernel_size
    return cv2.filter2D(image, -1, kernel)


def apply_noise(
    image: np.ndarray,
    noise_level: float = 25.0
) -> np.ndarray:
    """
    Add Gaussian noise to simulate sensor noise.

    Args:
        image: Input image (BGR format)
        noise_level: Standard deviation of the noise

    Returns:
        Noisy image
    """
    noise = np.random.normal(0, noise_level, image.shape).astype(np.float32)
    noisy = image.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


# =============================================================================
# Geometric Augmentations (require bounding box transformation)
# =============================================================================

def apply_scale(
    image: np.ndarray,
    bboxes: list[BoundingBox],
    scale_factor: float = 1.2
) -> tuple[np.ndarray, list[BoundingBox]]:
    """
    Scale image and bounding boxes around the center.

    Args:
        image: Input image (BGR format)
        bboxes: List of bounding boxes to transform
        scale_factor: Scale multiplier (>1 = zoom in, <1 = zoom out)

    Returns:
        Tuple of (scaled image, transformed bounding boxes)
    """
    h, w = image.shape[:2]
    new_h, new_w = int(h * scale_factor), int(w * scale_factor)

    # Resize image
    scaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Center crop or pad to original size
    if scale_factor > 1:
        # Crop center
        start_y = (new_h - h) // 2
        start_x = (new_w - w) // 2
        output = scaled[start_y:start_y + h, start_x:start_x + w]
        offset_x, offset_y = -start_x, -start_y
    else:
        # Pad with black
        output = np.zeros_like(image)
        start_y = (h - new_h) // 2
        start_x = (w - new_w) // 2
        output[start_y:start_y + new_h, start_x:start_x + new_w] = scaled
        offset_x, offset_y = start_x, start_y

    # Transform bounding boxes
    new_bboxes = []
    for bbox in bboxes:
        new_x1 = int(bbox.x1 * scale_factor + offset_x)
        new_y1 = int(bbox.y1 * scale_factor + offset_y)
        new_x2 = int(bbox.x2 * scale_factor + offset_x)
        new_y2 = int(bbox.y2 * scale_factor + offset_y)

        # Clamp to image boundaries
        new_x1 = max(0, min(w, new_x1))
        new_y1 = max(0, min(h, new_y1))
        new_x2 = max(0, min(w, new_x2))
        new_y2 = max(0, min(h, new_y2))

        # Only keep boxes that are still visible
        if new_x2 > new_x1 and new_y2 > new_y1:
            new_bboxes.append(BoundingBox(
                x1=new_x1, y1=new_y1, x2=new_x2, y2=new_y2,
                class_id=bbox.class_id
            ))

    return output, new_bboxes


def apply_horizontal_translation(
    image: np.ndarray,
    bboxes: list[BoundingBox],
    pixels: int = 50
) -> tuple[np.ndarray, list[BoundingBox]]:
    """
    Translate image and bounding boxes horizontally.

    Args:
        image: Input image (BGR format)
        bboxes: List of bounding boxes to transform
        pixels: Number of pixels to translate (positive = right, negative = left)

    Returns:
        Tuple of (translated image, transformed bounding boxes)
    """
    h, w = image.shape[:2]

    # Create translation matrix
    M = np.float32([[1, 0, pixels], [0, 1, 0]])
    translated = cv2.warpAffine(image, M, (w, h))

    # Transform bounding boxes
    new_bboxes = []
    for bbox in bboxes:
        new_x1 = bbox.x1 + pixels
        new_x2 = bbox.x2 + pixels

        # Clamp to image boundaries
        new_x1 = max(0, min(w, new_x1))
        new_x2 = max(0, min(w, new_x2))

        # Only keep boxes that are still visible
        if new_x2 > new_x1:
            new_bboxes.append(BoundingBox(
                x1=new_x1, y1=bbox.y1, x2=new_x2, y2=bbox.y2,
                class_id=bbox.class_id
            ))

    return translated, new_bboxes


def apply_vertical_translation(
    image: np.ndarray,
    bboxes: list[BoundingBox],
    pixels: int = 50
) -> tuple[np.ndarray, list[BoundingBox]]:
    """
    Translate image and bounding boxes vertically.

    Args:
        image: Input image (BGR format)
        bboxes: List of bounding boxes to transform
        pixels: Number of pixels to translate (positive = down, negative = up)

    Returns:
        Tuple of (translated image, transformed bounding boxes)
    """
    h, w = image.shape[:2]

    # Create translation matrix
    M = np.float32([[1, 0, 0], [0, 1, pixels]])
    translated = cv2.warpAffine(image, M, (w, h))

    # Transform bounding boxes
    new_bboxes = []
    for bbox in bboxes:
        new_y1 = bbox.y1 + pixels
        new_y2 = bbox.y2 + pixels

        # Clamp to image boundaries
        new_y1 = max(0, min(h, new_y1))
        new_y2 = max(0, min(h, new_y2))

        # Only keep boxes that are still visible
        if new_y2 > new_y1:
            new_bboxes.append(BoundingBox(
                x1=bbox.x1, y1=new_y1, x2=bbox.x2, y2=new_y2,
                class_id=bbox.class_id
            ))

    return translated, new_bboxes


def apply_horizontal_flip(
    image: np.ndarray,
    bboxes: list[BoundingBox]
) -> tuple[np.ndarray, list[BoundingBox]]:
    """
    Flip image and bounding boxes horizontally.

    Args:
        image: Input image (BGR format)
        bboxes: List of bounding boxes to transform

    Returns:
        Tuple of (flipped image, transformed bounding boxes)
    """
    h, w = image.shape[:2]
    flipped = cv2.flip(image, 1)

    new_bboxes = []
    for bbox in bboxes:
        new_x1 = w - bbox.x2
        new_x2 = w - bbox.x1
        new_bboxes.append(BoundingBox(
            x1=new_x1, y1=bbox.y1, x2=new_x2, y2=bbox.y2,
            class_id=bbox.class_id
        ))

    return flipped, new_bboxes


def apply_rotation(
    image: np.ndarray,
    bboxes: list[BoundingBox],
    angle: float = 15
) -> tuple[np.ndarray, list[BoundingBox]]:
    """
    Rotate image and bounding boxes around the center.

    Args:
        image: Input image (BGR format)
        bboxes: List of bounding boxes to transform
        angle: Rotation angle in degrees (positive = counter-clockwise)

    Returns:
        Tuple of (rotated image, transformed bounding boxes)
    """
    h, w = image.shape[:2]
    center = (w // 2, h // 2)

    # Create rotation matrix
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h))

    # Transform bounding box corners and create new axis-aligned boxes
    new_bboxes = []
    angle_rad = np.deg2rad(angle)
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)

    for bbox in bboxes:
        # Get all four corners
        corners = np.array([
            [bbox.x1, bbox.y1],
            [bbox.x2, bbox.y1],
            [bbox.x2, bbox.y2],
            [bbox.x1, bbox.y2]
        ], dtype=np.float32)

        # Rotate corners around center
        corners_centered = corners - np.array(center)
        rotated_corners = np.zeros_like(corners_centered)
        rotated_corners[:, 0] = corners_centered[:, 0] * cos_a - corners_centered[:, 1] * sin_a
        rotated_corners[:, 1] = corners_centered[:, 0] * sin_a + corners_centered[:, 1] * cos_a
        rotated_corners = rotated_corners + np.array(center)

        # Get axis-aligned bounding box
        new_x1 = int(max(0, min(w, np.min(rotated_corners[:, 0]))))
        new_y1 = int(max(0, min(h, np.min(rotated_corners[:, 1]))))
        new_x2 = int(max(0, min(w, np.max(rotated_corners[:, 0]))))
        new_y2 = int(max(0, min(h, np.max(rotated_corners[:, 1]))))

        if new_x2 > new_x1 and new_y2 > new_y1:
            new_bboxes.append(BoundingBox(
                x1=new_x1, y1=new_y1, x2=new_x2, y2=new_y2,
                class_id=bbox.class_id
            ))

    return rotated, new_bboxes
