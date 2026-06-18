"""Aero-Vision Ball Analytics - Main Streamlit Application."""

import sys
from pathlib import Path

import streamlit as st

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from styles import get_carbon_css

st.set_page_config(
    page_title="Aero-Vision Ball Analytics",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(get_carbon_css(), unsafe_allow_html=True)

st.title("Aero-Vision Ball Analytics")
st.markdown('<p class="subtitle">CV Engineering Sandbox for YOLO, IoU & Inference</p>', unsafe_allow_html=True)

st.markdown("""
Welcome to the Aero-Vision Ball Analytics Sandbox. This educational platform provides
hands-on tools for understanding computer vision concepts in the context of golf ball tracking.

---

### Available Modules

Use the sidebar to navigate between modules:
""")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="skill-card">
        <div class="skill-name">Dataset Explorer</div>
        <div class="skill-desc">Browse the golf ball dataset, view YOLO annotations, and visualize bounding boxes overlaid on images.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="skill-card">
        <div class="skill-name">IoU Calculator</div>
        <div class="skill-desc">Interactive tool for computing Intersection over Union between bounding boxes. Understand mAP@0.50 vs mAP@0.75 thresholds.</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="skill-card">
        <div class="skill-name">Augmentation Lab</div>
        <div class="skill-desc">Experiment with photometric and geometric augmentations. See how transforms affect both images and bounding boxes.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="skill-card">
        <div class="skill-name">Live Inference</div>
        <div class="skill-desc">Run real-time golf ball detection using the Roboflow API. Test model robustness with augmented inputs.</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

st.markdown("""
### Getting Started

1. **Download the dataset** by running:
   ```bash
   uv run python scripts/download_dataset.py
   ```

2. **Explore the dataset** using the Dataset Explorer page

3. **Learn about IoU** with the interactive calculator

4. **Experiment with augmentations** to understand data preparation

5. **Test inference** with the live detection module
""")

# Sidebar info
with st.sidebar:
    st.markdown("## About")
    st.markdown("""
    This sandbox is designed for learning computer vision concepts:

    - YOLO annotation format
    - IoU calculation
    - Data augmentation
    - Model inference

    Built with Streamlit and the Roboflow SDK.
    """)
