from __future__ import annotations
import io
import json
import tempfile
from pathlib import Path

import streamlit as st
import numpy as np
import cv2

from rigging_engine.image_processor import load_image, auto_detect_and_split, split_combined_sheet
from rigging_engine.keypoint_extractor import extract_mecanim_2d
from rigging_engine.spatial_lifter import lift_to_3d, apply_symmetry
from rigging_engine.gltf_exporter import export_gltf_file, validate_mecanim_compliance, build_gltf
from rigging_engine.config import MECANIM_BONES

st.set_page_config(
    page_title="2D-to-3D Skeleton Pipeline",
    layout="wide",
)

st.title("2D-to-3D Skeleton Extraction Pipeline")
st.markdown("Upload a front (and optional side) character turnaround to generate a Unity Mecanim-compatible 3D skeleton.")

input_mode = st.radio("Input Mode", ["Discrete Images (Front + Side)", "Combined Sheet"], horizontal=True)

front_file = None
side_file = None
combined_file = None

if input_mode == "Discrete Images (Front + Side)":
    col1, col2 = st.columns(2)
    with col1:
        front_file = st.file_uploader("Front View", type=["png", "jpg", "jpeg"])
    with col2:
        side_file = st.file_uploader("Side View (optional)", type=["png", "jpg", "jpeg"])
else:
    combined_file = st.file_uploader("Combined Turnaround Sheet", type=["png", "jpg", "jpeg"])

if "adjustments" not in st.session_state:
    st.session_state.adjustments = {}
if "points_3d" not in st.session_state:
    st.session_state.points_3d = {}
if "result" not in st.session_state:
    st.session_state.result = None
if "front_img" not in st.session_state:
    st.session_state.front_img = None
if "side_img" not in st.session_state:
    st.session_state.side_img = None

process_col, preview_col = st.columns([1, 2])

with process_col:
    st.subheader("Processing")
    if st.button("Extract Skeleton", type="primary"):
        with st.spinner("Running vision pipeline..."):
            try:
                if input_mode == "Discrete Images (Front + Side)":
                    if front_file is None:
                        st.error("Front view is required.")
                        st.stop()
                    front_bytes = np.frombuffer(front_file.read(), np.uint8)
                    front_img = cv2.imdecode(front_bytes, cv2.IMREAD_COLOR)
                    front_img = cv2.cvtColor(front_img, cv2.COLOR_BGR2RGB)
                    side_img = None
                    if side_file is not None:
                        side_bytes = np.frombuffer(side_file.read(), np.uint8)
                        side_img = cv2.imdecode(side_bytes, cv2.IMREAD_COLOR)
                        side_img = cv2.cvtColor(side_img, cv2.COLOR_BGR2RGB)
                else:
                    if combined_file is None:
                        st.error("Combined sheet is required.")
                        st.stop()
                    combined_bytes = np.frombuffer(combined_file.read(), np.uint8)
                    combined_img = cv2.imdecode(combined_bytes, cv2.IMREAD_COLOR)
                    combined_img = cv2.cvtColor(combined_img, cv2.COLOR_BGR2RGB)
                    front_img, side_img = auto_detect_and_split(combined_img)

                st.session_state.front_img = front_img
                st.session_state.side_img = side_img

                mecanim = extract_mecanim_2d(
                    front_img, side_img,
                    user_adjustments=st.session_state.adjustments or None,
                )
                points = lift_to_3d(mecanim["front"], mecanim["side"])
                symmetric = apply_symmetry(points, primary_side="left")
                st.session_state.points_3d = symmetric

                with tempfile.NamedTemporaryFile(suffix=".gltf", delete=False) as tmp:
                    export_gltf_file(symmetric, tmp.name, y_up=True, global_scale=1.0)
                    tmp.seek(0)
                    st.session_state.gltf_bytes = tmp.read()
                    st.session_state.gltf_path = tmp.name

                gltf = build_gltf(symmetric)
                compliance = validate_mecanim_compliance(gltf)
                st.session_state.compliance = compliance
                st.session_state.result = {
                    "bones_found": len(symmetric),
                    "compliant": compliance["compliant"],
                }
                st.success(f"Extracted {len(symmetric)} bones. Mecanim compliant: {compliance['compliant']}")
            except Exception as e:
                st.error(f"Pipeline failed: {e}")

    st.subheader("Manual Adjustments (2D)")
    st.caption("Override AI-detected joint positions per-bone before 3D lifting.")
    adjust_bone = st.selectbox("Select bone to adjust", [""] + MECANIM_BONES)
    if adjust_bone:
        col_x, col_y = st.columns(2)
        with col_x:
            u = st.slider("X (UV)", 0.0, 1.0, 0.5, 0.01, key=f"adj_x_{adjust_bone}")
        with col_y:
            v = st.slider("Y (UV)", 0.0, 1.0, 0.5, 0.01, key=f"adj_y_{adjust_bone}")
        if st.button(f"Set {adjust_bone}"):
            st.session_state.adjustments[adjust_bone] = (u, v)
            st.rerun()
        if st.button(f"Clear {adjust_bone}"):
            st.session_state.adjustments.pop(adjust_bone, None)
            st.rerun()

    if st.session_state.adjustments:
        with st.expander("Current Adjustments"):
            for bone, (ux, uy) in st.session_state.adjustments.items():
                st.code(f"{bone}: ({ux:.3f}, {uy:.3f})")

with preview_col:
    st.subheader("Preview")

    if st.session_state.front_img is not None:
        f_img = st.session_state.front_img.copy()
        h, w = f_img.shape[:2]
        if st.session_state.points_3d and any("Left" in b or "Right" in b or b == "Head" for b in st.session_state.points_3d):
            for bone, (x, y, z) in st.session_state.points_3d.items():
                px = int((x / 2.0 + 0.5) * w)
                py = int((0.5 - y / 2.0) * h)
                if 0 <= px < w and 0 <= py < h:
                    cv2.circle(f_img, (px, py), 4, (0, 255, 0), -1)
                    cv2.putText(f_img, bone[:4], (px + 5, py - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 0), 1)
        st.image(f_img, caption="Front View with Joint Overlay", use_container_width=True)

    if st.session_state.side_img is not None:
        s_img = st.session_state.side_img.copy()
        st.image(s_img, caption="Side View", use_container_width=True)

    if st.session_state.result:
        st.subheader("Extraction Results")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Bones Extracted", st.session_state.result["bones_found"])
        with col2:
            st.metric("Mecanim Compliant", "✓ Yes" if st.session_state.result["compliant"] else "✗ No")

        if st.session_state.points_3d:
            with st.expander("3D Bone Positions (meters)"):
                data = {k: [round(v, 4) for v in vals] for k, vals in st.session_state.points_3d.items()}
                st.json(data)

        if hasattr(st.session_state, "compliance") and st.session_state.compliance:
            with st.expander("Mecanim Compliance Details"):
                st.json(st.session_state.compliance)

        if hasattr(st.session_state, "gltf_bytes"):
            st.download_button(
                label="Download GLTF Skeleton",
                data=st.session_state.gltf_bytes,
                file_name="skeleton.gltf",
                mime="model/gltf+json",
            )
