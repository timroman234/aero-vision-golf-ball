"""IoU Calculator - Interactive IoU computation and mAP demonstration."""

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from styles import get_carbon_css
from utils.metrics import calculate_iou, classify_detection, generate_map_comparison_matrix
from utils.visualization import draw_iou_overlay

st.set_page_config(
    page_title="IoU Calculator - Aero-Vision",
    page_icon="",
    layout="wide",
)

st.markdown(get_carbon_css(), unsafe_allow_html=True)

st.title("IoU Calculator")
st.markdown('<p class="subtitle">Compute Intersection over Union and understand mAP thresholds</p>', unsafe_allow_html=True)

# Explanation
with st.expander("What is IoU?", expanded=False):
    st.markdown("""
    **Intersection over Union (IoU)** is a metric used to evaluate object detection accuracy.

    ```
    IoU = Area of Intersection / Area of Union
    ```

    - **IoU = 1.0**: Perfect overlap (identical boxes)
    - **IoU = 0.0**: No overlap
    - **IoU >= 0.5**: Typically considered a "good" detection (mAP@0.50)
    - **IoU >= 0.75**: Stricter threshold (mAP@0.75)

    The same detection can be classified as True Positive (TP) at one threshold
    but False Positive (FP) at a stricter threshold.
    """)

# Interactive Calculator
st.markdown("---")
st.markdown("### Interactive Calculator")

col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    st.markdown("**Ground Truth Box (Green)**")
    gt_x1 = st.number_input("GT X1", value=100, min_value=0, max_value=500, key="gt_x1")
    gt_y1 = st.number_input("GT Y1", value=100, min_value=0, max_value=500, key="gt_y1")
    gt_x2 = st.number_input("GT X2", value=200, min_value=0, max_value=500, key="gt_x2")
    gt_y2 = st.number_input("GT Y2", value=200, min_value=0, max_value=500, key="gt_y2")

with col2:
    st.markdown("**Prediction Box (Blue/Red)**")
    pred_x1 = st.number_input("Pred X1", value=110, min_value=0, max_value=500, key="pred_x1")
    pred_y1 = st.number_input("Pred Y1", value=110, min_value=0, max_value=500, key="pred_y1")
    pred_x2 = st.number_input("Pred X2", value=220, min_value=0, max_value=500, key="pred_x2")
    pred_y2 = st.number_input("Pred Y2", value=220, min_value=0, max_value=500, key="pred_y2")

# Calculate IoU
gt_box = (int(gt_x1), int(gt_y1), int(gt_x2), int(gt_y2))
pred_box = (int(pred_x1), int(pred_y1), int(pred_x2), int(pred_y2))

iou_score = calculate_iou(gt_box, pred_box)

with col3:
    st.markdown("**Results**")

    # IoU display
    iou_color = "#24a148" if iou_score >= 0.5 else "#da1e28"
    st.markdown(f"""
    <div style="font-size: 2.5rem; font-weight: 600; color: {iou_color}; text-align: center; margin: 1rem 0;">
        {iou_score:.3f}
    </div>
    <div style="text-align: center; color: #525252; font-size: 0.9rem;">IoU Score</div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Classification at different thresholds
    result_50 = classify_detection(iou_score, 0.50)
    result_75 = classify_detection(iou_score, 0.75)

    color_50 = "#24a148" if result_50 == "TP" else "#da1e28"
    color_75 = "#24a148" if result_75 == "TP" else "#da1e28"

    st.markdown(f"""
    <div class="tool-card">
        <div class="tool-name">mAP@0.50</div>
        <div class="tool-args" style="color: {color_50}; font-weight: 600;">{result_50}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="tool-card">
        <div class="tool-name">mAP@0.75</div>
        <div class="tool-args" style="color: {color_75}; font-weight: 600;">{result_75}</div>
    </div>
    """, unsafe_allow_html=True)

# Visualization
st.markdown("---")
st.markdown("### Visualization")

# Create a blank canvas
canvas_size = 350
canvas = np.ones((canvas_size, canvas_size, 3), dtype=np.uint8) * 255

# Scale boxes to fit canvas (assuming max coord is 500)
scale = canvas_size / 500
scaled_gt = tuple(int(c * scale) for c in gt_box)
scaled_pred = tuple(int(c * scale) for c in pred_box)

# Draw IoU overlay
vis_image = draw_iou_overlay(canvas, scaled_gt, scaled_pred, iou_score)
vis_image = cv2.cvtColor(vis_image, cv2.COLOR_BGR2RGB)

col_vis1, col_vis2 = st.columns([1, 1])

with col_vis1:
    st.image(vis_image, caption="IoU Visualization", use_container_width=True)

with col_vis2:
    st.markdown("""
    **Legend:**
    - Green box: Ground Truth
    - Blue box: Prediction (TP at 0.5)
    - Red box: Prediction (FP at 0.5)
    - Yellow overlay: Intersection area
    """)

    # Area calculations
    gt_area = (gt_x2 - gt_x1) * (gt_y2 - gt_y1)
    pred_area = (pred_x2 - pred_x1) * (pred_y2 - pred_y1)

    inter_x1 = max(gt_x1, pred_x1)
    inter_y1 = max(gt_y1, pred_y1)
    inter_x2 = min(gt_x2, pred_x2)
    inter_y2 = min(gt_y2, pred_y2)

    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    union_area = gt_area + pred_area - inter_area

    st.markdown(f"""
    **Area Breakdown:**
    - Ground Truth: {gt_area:,} px²
    - Prediction: {pred_area:,} px²
    - Intersection: {inter_area:,} px²
    - Union: {union_area:,} px²
    """)

# mAP Comparison Matrix
st.markdown("---")
st.markdown("### mAP Threshold Comparison")

st.markdown("""
This table demonstrates how the same IoU score can result in different classifications
depending on the threshold used. A detection with IoU=0.55 is a True Positive at mAP@0.50
but a False Positive at mAP@0.75.
""")

results = generate_map_comparison_matrix()

# Display as table
import pandas as pd

df = pd.DataFrame(results)
df["ground_truth"] = df["ground_truth"].apply(lambda x: str(x))
df["prediction"] = df["prediction"].apply(lambda x: str(x))
df = df.rename(columns={
    "ground_truth": "Ground Truth",
    "prediction": "Prediction",
    "iou": "IoU",
    "mAP@0.50": "mAP@0.50",
    "mAP@0.75": "mAP@0.75"
})

st.dataframe(
    df.style.applymap(
        lambda x: "color: #24a148; font-weight: bold" if x == "TP" else "color: #da1e28; font-weight: bold",
        subset=["mAP@0.50", "mAP@0.75"]
    ),
    use_container_width=True,
    hide_index=True
)

# Quick presets
st.markdown("---")
st.markdown("### Quick Presets")

preset_col1, preset_col2, preset_col3, preset_col4 = st.columns(4)

with preset_col1:
    if st.button("Perfect Match"):
        st.session_state.gt_x1 = 100
        st.session_state.gt_y1 = 100
        st.session_state.gt_x2 = 200
        st.session_state.gt_y2 = 200
        st.session_state.pred_x1 = 100
        st.session_state.pred_y1 = 100
        st.session_state.pred_x2 = 200
        st.session_state.pred_y2 = 200
        st.rerun()

with preset_col2:
    if st.button("50% Overlap"):
        st.session_state.gt_x1 = 0
        st.session_state.gt_y1 = 0
        st.session_state.gt_x2 = 100
        st.session_state.gt_y2 = 100
        st.session_state.pred_x1 = 50
        st.session_state.pred_y1 = 0
        st.session_state.pred_x2 = 150
        st.session_state.pred_y2 = 100
        st.rerun()

with preset_col3:
    if st.button("Slight Offset"):
        st.session_state.gt_x1 = 100
        st.session_state.gt_y1 = 100
        st.session_state.gt_x2 = 200
        st.session_state.gt_y2 = 200
        st.session_state.pred_x1 = 110
        st.session_state.pred_y1 = 110
        st.session_state.pred_x2 = 220
        st.session_state.pred_y2 = 220
        st.rerun()

with preset_col4:
    if st.button("No Overlap"):
        st.session_state.gt_x1 = 0
        st.session_state.gt_y1 = 0
        st.session_state.gt_x2 = 100
        st.session_state.gt_y2 = 100
        st.session_state.pred_x1 = 200
        st.session_state.pred_y1 = 200
        st.session_state.pred_x2 = 300
        st.session_state.pred_y2 = 300
        st.rerun()
