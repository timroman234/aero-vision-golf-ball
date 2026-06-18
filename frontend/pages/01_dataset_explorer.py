"""Dataset Explorer - Browse and visualize YOLO annotations."""

import sys
from pathlib import Path

import cv2
import streamlit as st

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from styles import get_carbon_css
from utils.parser import get_image_label_pairs, load_image_with_annotations
from utils.visualization import draw_bboxes, COLORS

st.set_page_config(
    page_title="Dataset Explorer - Aero-Vision",
    page_icon="",
    layout="wide",
)

st.markdown(get_carbon_css(), unsafe_allow_html=True)

st.title("Dataset Explorer")
st.markdown('<p class="subtitle">Browse the golf ball dataset and visualize YOLO annotations</p>', unsafe_allow_html=True)

# Dataset path configuration
DATA_DIR = project_root / "data" / "raw"


def get_available_splits() -> list[str]:
    """Get available dataset splits (train/valid/test)."""
    splits = []
    for split in ["train", "valid", "test"]:
        split_dir = DATA_DIR / split
        if split_dir.exists() and (split_dir / "images").exists():
            splits.append(split)
    return splits


# Check if dataset exists
if not DATA_DIR.exists():
    st.warning("Dataset not found. Please run the download script first:")
    st.code("uv run python scripts/download_dataset.py", language="bash")
    st.stop()

available_splits = get_available_splits()

if not available_splits:
    st.warning("No dataset splits found. Please download the dataset first.")
    st.code("uv run python scripts/download_dataset.py", language="bash")
    st.stop()

# Cache function to find images with annotations
@st.cache_data
def get_annotated_pairs(split_path: str) -> list[tuple[int, str]]:
    """Find indices of images that have annotations."""
    from utils.parser import parse_yolo_annotation
    pairs = get_image_label_pairs(Path(split_path))
    annotated = []
    for i, (img_path, lbl_path) in enumerate(pairs):
        annotations = parse_yolo_annotation(lbl_path)
        if annotations:
            annotated.append((i, img_path.name))
    return annotated


# Sidebar controls
with st.sidebar:
    st.markdown("## Controls")

    split = st.selectbox("Dataset Split", available_splits)

    # Get image-label pairs for selected split
    pairs = get_image_label_pairs(DATA_DIR / split)

    if not pairs:
        st.error(f"No images found in {split} split")
        st.stop()

    st.markdown(f"**{len(pairs)} images** in {split} split")

    # Filter option
    show_only_annotated = st.checkbox("Show only images with annotations", value=True)

    if show_only_annotated:
        with st.spinner("Finding annotated images..."):
            annotated_pairs = get_annotated_pairs(str(DATA_DIR / split))
        st.markdown(f"**{len(annotated_pairs)}** images with golf balls")

        if not annotated_pairs:
            st.warning("No annotated images found")
            st.stop()

        # Image selection from annotated only
        selected_annotated_idx = st.selectbox(
            "Select Image",
            range(len(annotated_pairs)),
            format_func=lambda x: annotated_pairs[x][1]
        )
        selected_idx = annotated_pairs[selected_annotated_idx][0]
    else:
        # Image selection from all
        image_names = [p[0].name for p in pairs]
        selected_idx = st.selectbox(
            "Select Image",
            range(len(image_names)),
            format_func=lambda x: image_names[x]
        )

    st.markdown("---")

    # Visualization options
    show_bboxes = st.checkbox("Show Bounding Boxes", value=True)
    bbox_color = st.selectbox("Box Color", ["green", "blue", "red", "yellow"])
    line_thickness = st.slider("Line Thickness", 1, 5, 2)

# Load selected image and annotations
image_path, label_path = pairs[selected_idx]

try:
    image, bboxes = load_image_with_annotations(image_path, label_path)
    img_height, img_width = image.shape[:2]
except Exception as e:
    st.error(f"Error loading image: {e}")
    st.stop()

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### Image Preview")

    # Draw bounding boxes if enabled
    display_image = image.copy()
    if show_bboxes and bboxes:
        display_image = draw_bboxes(
            display_image,
            bboxes,
            color=COLORS.get(bbox_color, COLORS["green"]),
            thickness=line_thickness,
            labels=[f"ball {i}" for i in range(len(bboxes))]
        )

    # Convert BGR to RGB for display
    display_image = cv2.cvtColor(display_image, cv2.COLOR_BGR2RGB)
    st.image(display_image, use_container_width=True)

with col2:
    st.markdown("### Image Info")

    st.markdown(f"""
    <div class="tool-card">
        <div class="tool-name">File Details</div>
        <div class="tool-args">
            <span class="arg-key">Name:</span> {image_path.name}<br>
            <span class="arg-key">Size:</span> {img_width} x {img_height}<br>
            <span class="arg-key">Objects:</span> {len(bboxes)}
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Annotations")

    if bboxes:
        for i, bbox in enumerate(bboxes):
            width = bbox.x2 - bbox.x1
            height = bbox.y2 - bbox.y1
            st.markdown(f"""
            <div class="tool-card">
                <div class="tool-name">Object {i + 1}</div>
                <div class="tool-args">
                    <span class="arg-key">Class:</span> {bbox.class_id}<br>
                    <span class="arg-key">Position:</span> ({bbox.x1}, {bbox.y1})<br>
                    <span class="arg-key">Size:</span> {width} x {height} px
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No annotations for this image")

    st.markdown("### Raw YOLO Format")

    if label_path.exists():
        with open(label_path) as f:
            yolo_content = f.read()
        st.code(yolo_content if yolo_content else "(empty)", language="text")
    else:
        st.info("No label file")

# Grid view
st.markdown("---")
st.markdown("### Dataset Grid")

grid_cols = st.slider("Grid Columns", 2, 6, 4)
num_images = st.slider("Number of Images", 4, 20, 12)

# Get pairs to display based on filter
if show_only_annotated:
    grid_pairs = [(pairs[idx][0], pairs[idx][1]) for idx, _ in annotated_pairs[:num_images]]
else:
    grid_pairs = pairs[:num_images]

cols = st.columns(grid_cols)
for i, (img_path, lbl_path) in enumerate(grid_pairs):
    try:
        img, boxes = load_image_with_annotations(img_path, lbl_path)
        if show_bboxes and boxes:
            img = draw_bboxes(img, boxes, color=COLORS.get(bbox_color, COLORS["green"]), thickness=2)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        with cols[i % grid_cols]:
            st.image(img, caption=f"{img_path.name} ({len(boxes)} obj)", use_container_width=True)
    except Exception:
        continue
