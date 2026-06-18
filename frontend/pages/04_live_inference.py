"""Live Inference - Run Roboflow inference on images."""

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from styles import get_carbon_css
from utils.parser import get_image_label_pairs, load_image_with_annotations, parse_yolo_annotation
from utils.augmentation import (
    apply_brightness,
    apply_contrast,
    apply_gaussian_blur,
    apply_noise,
)
from utils.visualization import draw_bboxes, COLORS

st.set_page_config(
    page_title="Live Inference - Aero-Vision",
    page_icon="",
    layout="wide",
)

st.markdown(get_carbon_css(), unsafe_allow_html=True)

st.title("Live Inference")
st.markdown('<p class="subtitle">Run golf ball detection using Roboflow API and test model robustness</p>', unsafe_allow_html=True)

# Check for API key
import os
from dotenv import load_dotenv
load_dotenv()

api_key = os.getenv("ROBOFLOW_API_KEY")

if not api_key:
    st.error("ROBOFLOW_API_KEY not found in .env file")
    st.code("# Add to .env file:\nROBOFLOW_API_KEY=your_api_key_here", language="bash")
    st.stop()

# Initialize inference client
try:
    from utils.inference import GolfBallInference
    inference_client = GolfBallInference(api_key)
    st.sidebar.markdown('<span class="health-indicator"><span class="dot-ok">●</span> API Connected</span>', unsafe_allow_html=True)
except Exception as e:
    st.error(f"Failed to initialize inference client: {e}")
    st.stop()

# Dataset path
DATA_DIR = project_root / "data" / "raw"


# Cache function to find images with annotations
@st.cache_data
def get_annotated_pairs(split_path: str) -> list[tuple[int, str]]:
    """Find indices of images that have annotations."""
    pairs = get_image_label_pairs(Path(split_path))
    annotated = []
    for i, (img_path, lbl_path) in enumerate(pairs):
        annotations = parse_yolo_annotation(lbl_path)
        if annotations:
            annotated.append((i, img_path.name))
    return annotated


# Sidebar
with st.sidebar:
    st.markdown("## Settings")

    confidence_threshold = st.slider(
        "Confidence Threshold",
        0.0, 1.0, 0.5, 0.05,
        help="Minimum confidence for detections"
    )

    st.markdown("---")
    st.markdown("## Image Source")

    source = st.radio("Select source:", ["Dataset", "Upload", "Sample"])

# Get image based on source
image = None
image_name = "unknown"

if source == "Dataset":
    available_splits = []
    for split in ["train", "valid", "test"]:
        split_dir = DATA_DIR / split
        if split_dir.exists() and (split_dir / "images").exists():
            available_splits.append(split)

    if available_splits:
        split = st.sidebar.selectbox("Split", available_splits)
        pairs = get_image_label_pairs(DATA_DIR / split)

        if pairs:
            # Filter option
            show_only_annotated = st.sidebar.checkbox("Only images with objects", value=True)

            if show_only_annotated:
                with st.spinner("Finding annotated images..."):
                    annotated_pairs = get_annotated_pairs(str(DATA_DIR / split))
                st.sidebar.markdown(f"**{len(annotated_pairs)}** images with golf balls")

                if annotated_pairs:
                    selected_annotated_idx = st.sidebar.selectbox(
                        "Image",
                        range(len(annotated_pairs)),
                        format_func=lambda x: annotated_pairs[x][1]
                    )
                    image_idx = annotated_pairs[selected_annotated_idx][0]
                else:
                    st.warning("No annotated images found in this split")
                    image_idx = None
            else:
                image_idx = st.sidebar.selectbox(
                    "Image",
                    range(len(pairs)),
                    format_func=lambda x: pairs[x][0].name
                )

            if image_idx is not None:
                image, gt_bboxes = load_image_with_annotations(pairs[image_idx][0], pairs[image_idx][1])
                image_name = pairs[image_idx][0].name
        else:
            st.warning("No images found in selected split")
    else:
        st.warning("Dataset not found. Please download it first.")
        st.code("uv run python scripts/download_dataset.py", language="bash")

elif source == "Upload":
    uploaded_file = st.sidebar.file_uploader("Upload image", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        image_name = uploaded_file.name
        gt_bboxes = []

else:  # Sample
    # Create a sample golf-ball-like image
    image = np.ones((400, 600, 3), dtype=np.uint8) * 100  # Gray background
    # Add some green for grass
    image[300:, :] = (50, 120, 50)
    # Add a white circle for the ball
    cv2.circle(image, (300, 200), 30, (255, 255, 255), -1)
    image_name = "sample_golf_ball.jpg"
    gt_bboxes = []

if image is None:
    st.info("Please select an image source from the sidebar")
    st.stop()

# Main content
tab1, tab2 = st.tabs(["Single Inference", "Robustness Test"])

with tab1:
    st.markdown("### Single Image Inference")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("**Input Image**")
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)
        st.caption(f"Image: {image_name} ({image.shape[1]}x{image.shape[0]})")

    with col2:
        if st.button("Run Inference", type="primary"):
            with st.spinner("Running inference..."):
                try:
                    results = inference_client.predict(image, confidence_threshold)

                    # Draw predictions
                    annotated = image.copy()
                    for bbox in results["bboxes"]:
                        cv2.rectangle(
                            annotated,
                            (bbox.x1, bbox.y1),
                            (bbox.x2, bbox.y2),
                            (0, 255, 0),
                            2
                        )

                    st.markdown("**Detection Results**")
                    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

                    # Show predictions
                    st.markdown(f"**Detections:** {len(results['predictions'])}")

                    for pred in results["predictions"]:
                        conf = pred.get("confidence", 0)
                        conf_color = "#24a148" if conf >= 0.7 else "#f1c21b" if conf >= 0.5 else "#da1e28"

                        st.markdown(f"""
                        <div class="tool-card">
                            <div class="tool-name">{pred.get('class', 'object')}</div>
                            <div class="tool-args">
                                <span class="arg-key">Confidence:</span> <span style="color: {conf_color}; font-weight: 600;">{conf:.3f}</span><br>
                                <span class="arg-key">Position:</span> ({int(pred['x'])}, {int(pred['y'])})<br>
                                <span class="arg-key">Size:</span> {int(pred['width'])} x {int(pred['height'])}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                except Exception as e:
                    st.error(f"Inference failed: {e}")

with tab2:
    st.markdown("### Robustness Test")
    st.markdown("Test how augmentations affect detection confidence.")

    # Augmentation controls
    aug_col1, aug_col2 = st.columns(2)

    with aug_col1:
        test_brightness = st.slider("Test Brightness", -80, 80, 0, key="test_bright")
        test_contrast = st.slider("Test Contrast", 0.5, 2.0, 1.0, 0.1, key="test_contrast")

    with aug_col2:
        test_blur = st.slider("Test Blur", 1, 15, 1, 2, key="test_blur")
        test_noise = st.slider("Test Noise", 0, 40, 0, key="test_noise")

    if st.button("Run Comparison Test", type="primary"):
        with st.spinner("Running comparison..."):
            # Apply augmentations
            augmented = image.copy()

            if test_brightness != 0:
                augmented = apply_brightness(augmented, test_brightness)
            if test_contrast != 1.0:
                augmented = apply_contrast(augmented, test_contrast)
            if test_blur > 1:
                augmented = apply_gaussian_blur(augmented, test_blur)
            if test_noise > 0:
                augmented = apply_noise(augmented, test_noise)

            try:
                comparison = inference_client.compare_confidence(image, augmented)

                # Display results
                result_col1, result_col2 = st.columns(2)

                with result_col1:
                    st.markdown("**Original**")
                    orig_annotated = image.copy()
                    for bbox in comparison["original_results"]["bboxes"]:
                        cv2.rectangle(orig_annotated, (bbox.x1, bbox.y1), (bbox.x2, bbox.y2), (0, 255, 0), 2)
                    st.image(cv2.cvtColor(orig_annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
                    st.metric("Detections", len(comparison["original_results"]["predictions"]))
                    st.metric("Avg Confidence", f"{comparison['original_avg_confidence']:.3f}")

                with result_col2:
                    st.markdown("**Augmented**")
                    aug_annotated = augmented.copy()
                    for bbox in comparison["augmented_results"]["bboxes"]:
                        cv2.rectangle(aug_annotated, (bbox.x1, bbox.y1), (bbox.x2, bbox.y2), (0, 255, 0), 2)
                    st.image(cv2.cvtColor(aug_annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
                    st.metric("Detections", len(comparison["augmented_results"]["predictions"]))
                    st.metric("Avg Confidence", f"{comparison['augmented_avg_confidence']:.3f}")

                # Delta summary
                st.markdown("---")
                delta_conf = comparison["confidence_delta"]
                delta_det = comparison["detection_delta"]

                delta_color = "#24a148" if delta_conf >= 0 else "#da1e28"

                st.markdown(f"""
                <div class="skill-card">
                    <div class="skill-name">Robustness Summary</div>
                    <div class="skill-desc">
                        Confidence Delta: <span style="color: {delta_color}; font-weight: 600;">{delta_conf:+.3f}</span><br>
                        Detection Delta: {delta_det:+d}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                if delta_conf < -0.1:
                    st.warning("Significant confidence drop detected. Model may be sensitive to this augmentation.")
                elif delta_det < 0:
                    st.warning("Fewer detections after augmentation. Objects may be harder to detect.")
                else:
                    st.success("Model appears robust to this augmentation.")

            except Exception as e:
                st.error(f"Comparison failed: {e}")

# Info
with st.expander("About Inference"):
    st.markdown("""
    **Model:** golf-ball-tracker-sksye/7

    This page uses the Roboflow Inference SDK to run object detection on golf ball images.

    **Robustness Testing:**
    - Apply augmentations to test images
    - Compare detection confidence before/after
    - Identify augmentations that degrade model performance
    - Use insights to improve training data augmentation pipeline
    """)
