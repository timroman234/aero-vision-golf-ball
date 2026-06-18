"""Augmentation Lab - Experiment with image augmentations."""

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from styles import get_carbon_css
from utils.parser import get_image_label_pairs, load_image_with_annotations, BoundingBox
from utils.augmentation import (
    apply_brightness,
    apply_contrast,
    apply_gaussian_blur,
    apply_motion_blur,
    apply_noise,
    apply_scale,
    apply_horizontal_translation,
    apply_vertical_translation,
    apply_horizontal_flip,
    apply_rotation,
)
from utils.visualization import draw_bboxes, COLORS

st.set_page_config(
    page_title="Augmentation Lab - Aero-Vision",
    page_icon="",
    layout="wide",
)

st.markdown(get_carbon_css(), unsafe_allow_html=True)

st.title("Augmentation Lab")
st.markdown('<p class="subtitle">Experiment with image augmentations and see their effect on bounding boxes</p>', unsafe_allow_html=True)

# Dataset path
DATA_DIR = project_root / "data" / "raw"


def get_sample_image_and_bbox():
    """Get a sample image from the dataset or create a synthetic one."""
    # Try to load from dataset
    for split in ["train", "valid", "test"]:
        split_dir = DATA_DIR / split
        if split_dir.exists():
            pairs = get_image_label_pairs(split_dir)
            if pairs:
                img, bboxes = load_image_with_annotations(pairs[0][0], pairs[0][1])
                return img, bboxes, pairs[0][0].name

    # Create synthetic image if no dataset
    img = np.random.randint(100, 200, (300, 400, 3), dtype=np.uint8)
    cv2.rectangle(img, (150, 100), (250, 200), (0, 100, 200), -1)  # Draw a "ball"
    bboxes = [BoundingBox(x1=150, y1=100, x2=250, y2=200, class_id=0)]
    return img, bboxes, "synthetic"


# Load image
original_image, original_bboxes, image_name = get_sample_image_and_bbox()

# Sidebar controls
with st.sidebar:
    st.markdown("## Augmentation Controls")

    st.markdown("### Photometric")
    brightness = st.slider("Brightness", -100, 100, 0, help="Adjust image brightness")
    contrast = st.slider("Contrast", 0.5, 2.0, 1.0, 0.1, help="Adjust image contrast")
    blur = st.slider("Gaussian Blur", 1, 21, 1, 2, help="Blur kernel size (odd numbers)")
    motion_blur = st.slider("Motion Blur", 1, 25, 1, 2, help="Motion blur intensity")
    noise = st.slider("Noise Level", 0, 50, 0, help="Gaussian noise standard deviation")

    st.markdown("### Geometric")
    scale = st.slider("Scale", 0.5, 1.5, 1.0, 0.1, help="Zoom in/out")
    h_translation = st.slider("Horizontal Shift", -100, 100, 0, help="Pixels to shift left/right")
    v_translation = st.slider("Vertical Shift", -100, 100, 0, help="Pixels to shift up/down")
    rotation = st.slider("Rotation", -45, 45, 0, help="Degrees to rotate")
    flip_horizontal = st.checkbox("Horizontal Flip", value=False)

    st.markdown("---")
    if st.button("Reset All"):
        st.rerun()

# Apply augmentations
augmented_image = original_image.copy()
augmented_bboxes = list(original_bboxes)

# Photometric augmentations (don't affect bboxes)
if brightness != 0:
    augmented_image = apply_brightness(augmented_image, brightness)

if contrast != 1.0:
    augmented_image = apply_contrast(augmented_image, contrast)

if blur > 1:
    augmented_image = apply_gaussian_blur(augmented_image, blur)

if motion_blur > 1:
    augmented_image = apply_motion_blur(augmented_image, motion_blur)

if noise > 0:
    augmented_image = apply_noise(augmented_image, noise)

# Geometric augmentations (affect bboxes)
if scale != 1.0:
    augmented_image, augmented_bboxes = apply_scale(augmented_image, augmented_bboxes, scale)

if h_translation != 0:
    augmented_image, augmented_bboxes = apply_horizontal_translation(augmented_image, augmented_bboxes, h_translation)

if v_translation != 0:
    augmented_image, augmented_bboxes = apply_vertical_translation(augmented_image, augmented_bboxes, v_translation)

if rotation != 0:
    augmented_image, augmented_bboxes = apply_rotation(augmented_image, augmented_bboxes, rotation)

if flip_horizontal:
    augmented_image, augmented_bboxes = apply_horizontal_flip(augmented_image, augmented_bboxes)

# Draw bounding boxes
original_with_boxes = draw_bboxes(original_image, original_bboxes, color=COLORS["green"], thickness=2)
augmented_with_boxes = draw_bboxes(augmented_image, augmented_bboxes, color=COLORS["blue"], thickness=2)

# Convert to RGB for display
original_rgb = cv2.cvtColor(original_with_boxes, cv2.COLOR_BGR2RGB)
augmented_rgb = cv2.cvtColor(augmented_with_boxes, cv2.COLOR_BGR2RGB)

# Display
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Original")
    st.image(original_rgb, use_container_width=True)
    st.markdown(f"**Bounding boxes:** {len(original_bboxes)}")

with col2:
    st.markdown("### Augmented")
    st.image(augmented_rgb, use_container_width=True)
    st.markdown(f"**Bounding boxes:** {len(augmented_bboxes)}")

# Stats comparison
st.markdown("---")
st.markdown("### Comparison Stats")

col_stat1, col_stat2, col_stat3 = st.columns(3)

with col_stat1:
    st.markdown(f"""
    <div class="tool-card">
        <div class="tool-name">Image Stats</div>
        <div class="tool-args">
            <span class="arg-key">Original Mean:</span> {np.mean(original_image):.1f}<br>
            <span class="arg-key">Augmented Mean:</span> {np.mean(augmented_image):.1f}<br>
            <span class="arg-key">Delta:</span> {np.mean(augmented_image) - np.mean(original_image):.1f}
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_stat2:
    st.markdown(f"""
    <div class="tool-card">
        <div class="tool-name">Bounding Boxes</div>
        <div class="tool-args">
            <span class="arg-key">Original:</span> {len(original_bboxes)}<br>
            <span class="arg-key">After Augmentation:</span> {len(augmented_bboxes)}<br>
            <span class="arg-key">Lost:</span> {len(original_bboxes) - len(augmented_bboxes)}
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_stat3:
    # Calculate blur metric (Laplacian variance)
    orig_blur_metric = cv2.Laplacian(cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    aug_blur_metric = cv2.Laplacian(cv2.cvtColor(augmented_image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()

    st.markdown(f"""
    <div class="tool-card">
        <div class="tool-name">Sharpness (Laplacian Var)</div>
        <div class="tool-args">
            <span class="arg-key">Original:</span> {orig_blur_metric:.1f}<br>
            <span class="arg-key">Augmented:</span> {aug_blur_metric:.1f}<br>
            <span class="arg-key">Change:</span> {(aug_blur_metric/orig_blur_metric - 1)*100:.1f}%
        </div>
    </div>
    """, unsafe_allow_html=True)

# Bbox details
if augmented_bboxes:
    st.markdown("### Bounding Box Coordinates")

    bbox_col1, bbox_col2 = st.columns(2)

    with bbox_col1:
        st.markdown("**Original**")
        for i, bbox in enumerate(original_bboxes):
            st.code(f"Box {i}: ({bbox.x1}, {bbox.y1}, {bbox.x2}, {bbox.y2})")

    with bbox_col2:
        st.markdown("**Augmented**")
        for i, bbox in enumerate(augmented_bboxes):
            st.code(f"Box {i}: ({bbox.x1}, {bbox.y1}, {bbox.x2}, {bbox.y2})")

# Explanation
with st.expander("About Augmentations"):
    st.markdown("""
    **Photometric augmentations** change pixel values but don't affect bounding box coordinates:
    - Brightness: Simulates lighting changes
    - Contrast: Enhances or reduces difference between light/dark areas
    - Blur: Simulates motion or out-of-focus images
    - Noise: Simulates sensor noise

    **Geometric augmentations** transform the image spatially and must update bounding boxes:
    - Scale: Zoom in/out, boxes scale proportionally
    - Translation: Shift image, boxes move with it (may clip at boundaries)
    - Rotation: Rotate image, boxes become axis-aligned bounding boxes of rotated corners
    - Flip: Mirror image, box x-coordinates are mirrored

    Bounding boxes that move outside the image boundaries are automatically removed.
    """)
