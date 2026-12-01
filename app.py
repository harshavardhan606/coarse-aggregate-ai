import streamlit as st
import cv2
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="Coarse Aggregate AI Tester (IS 2386)", layout="wide")
st.title("Coarse Aggregate Gradation, Flakiness & Elongation Analyzer")
st.caption("IS 2386 (Part 1) Computer Vision Pipeline — Calibrated for A3 Sheet (297 × 420 mm)")

SHEET_W_MM, SHEET_H_MM = 297, 420
SCALE = 4
WARP_W, WARP_H = SHEET_W_MM * SCALE, SHEET_H_MM * SCALE
SIEVES = [63, 50, 40, 31.5, 25, 20, 16, 12.5, 10, 6.3]

@st.cache_resource
def load_models():
    fi_bundle = joblib.load("model_fi.pkl")
    ei_bundle = joblib.load("model_ei.pkl")
    return fi_bundle, ei_bundle

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def process_aggregate_image(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask_paper = cv2.inRange(hsv, (0, 0, 140), (180, 65, 255))
    mask_paper = cv2.morphologyEx(mask_paper, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))

    contours, _ = cv2.findContours(mask_paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, None

    sheet_cnt = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(sheet_cnt, True)
    approx = cv2.approxPolyDP(sheet_cnt, 0.02 * peri, True)
    if len(approx) != 4:
        approx = cv2.boxPoints(cv2.minAreaRect(sheet_cnt))

    pts = order_points(approx.reshape(4, 2))
    w_top = np.linalg.norm(pts[1] - pts[0])
    h_left = np.linalg.norm(pts[3] - pts[0])

    if w_top > h_left:
        dst = np.array([[0, 0], [WARP_H, 0], [WARP_H, WARP_W], [0, WARP_W]], dtype="float32")
        M = cv2.getPerspectiveTransform(pts, dst)
        warped = cv2.warpPerspective(img_bgr, M, (WARP_H, WARP_W))
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
    else:
        dst = np.array([[0, 0], [WARP_W, 0], [WARP_W, WARP_H], [0, WARP_H]], dtype="float32")
        M = cv2.getPerspectiveTransform(pts, dst)
        warped = cv2.warpPerspective(img_bgr, M, (WARP_W, WARP_H))

    margin_px = int(12 * SCALE)
    roi = warped[margin_px:WARP_H - int(55 * SCALE), margin_px:WARP_W - margin_px].copy()

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    stone_cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    stones = []
    annotated = roi.copy()
    for cnt in stone_cnts:
        area_mm2 = cv2.contourArea(cnt) / (SCALE ** 2)
        if area_mm2 < 12:
            continue
        (_, _), (w_px, h_px), _ = cv2.minAreaRect(cnt)
        L_mm = max(w_px, h_px) / SCALE
        B_mm = min(w_px, h_px) / SCALE
        if B_mm == 0:
            continue
        perim_mm = cv2.arcLength(cnt, True) / SCALE
        circularity = (4 * np.pi * area_mm2) / (perim_mm ** 2)
        est_mass = area_mm2 ** 1.5

        stones.append({
            "L_mm": L_mm,
            "B_mm": B_mm,
            "area_mm2": area_mm2,
            "aspect_ratio": L_mm / B_mm,
            "circularity": circularity,
            "est_mass": est_mass
        })
        cv2.drawContours(annotated, [cnt], -1, (0, 255, 0), 2)

    df_s = pd.DataFrame(stones)
    total_mass = df_s["est_mass"].sum()

    sieve_rows = []
    passing_dict = {}
    prev_pass = 100.0
    for s in SIEVES:
        pass_mass = df_s[df_s["B_mm"] < s]["est_mass"].sum()
        pct_pass = round((pass_mass / total_mass) * 100, 2)
        pct_ret = round(prev_pass - pct_pass, 2)
        prev_pass = pct_pass
        passing_dict[f"CV_Pass_{s}mm"] = pct_pass
        sieve_rows.append({
            "IS Sieve Size (mm)": str(s),
            "% Retained": max(0.0, pct_ret),
            "Cumulative % Retained": round(100.0 - pct_pass, 2),
            "% Passing": pct_pass
        })

    features = {
        "stone_count": len(df_s),
        "mean_aspect_ratio": df_s["aspect_ratio"].mean(),
        "std_aspect_ratio": df_s["aspect_ratio"].std(),
        "pct_elongated_2d": (df_s["aspect_ratio"] > 1.8).mean() * 100,
        "mean_circularity": df_s["circularity"].mean(),
        "mean_area_mm2": df_s["area_mm2"].mean(),
        **passing_dict
    }
    return features, pd.DataFrame(sieve_rows), annotated

fi_bundle, ei_bundle = load_models()

input_mode = st.radio("Select Input Method:", ["Upload Photo", "Use Phone Camera"], horizontal=True)
img_file = (
    st.file_uploader("Upload aggregate photo on A3 sheet", type=["jpg", "jpeg", "png"])
    if input_mode == "Upload Photo"
    else st.camera_input("Click top-down photo of aggregates on A3 sheet")
)

if img_file is not None:
    file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    with st.spinner("Analyzing aggregate geometry and gradation..."):
        features, df_sieve, annotated = process_aggregate_image(img_bgr)

    if features is None:
        st.error("Could not detect the white A3 sheet. Ensure all 4 corners of the sheet are visible against a darker floor.")
    else:
        X_in = np.array([[features[col] for col in fi_bundle["features"]]])
        pred_fi = fi_bundle["model"].predict(X_in)[0]
        pred_ei = ei_bundle["model"].predict(X_in)[0]

        st.subheader("IS 2386 Test Results")
        c1, c2, c3 = st.columns(3)
        c1.metric("Flakiness Index (FI)", f"{pred_fi:.2f} %")
        c2.metric("Elongation Index (EI)", f"{pred_ei:.2f} %")
        c3.metric("Detected Particles", f"{features['stone_count']} stones")

        col_img, col_tbl = st.columns([1, 1])
        with col_img:
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Segmented Aggregates (Green Contours)", use_container_width=True)
        with col_tbl:
            st.dataframe(df_sieve, use_container_width=True, hide_index=True)

        st.subheader("Particle Size Distribution (Gradation Curve)")
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.semilogx(SIEVES, df_sieve["% Passing"], marker="o", linewidth=2, color="#1f77b4")
        ax.invert_xaxis()
        ax.set_xticks(SIEVES)
        ax.set_xticklabels([str(s) for s in SIEVES])
        ax.set_xlabel("IS Sieve Size (mm) — Log Scale")
        ax.set_ylabel("Percentage Passing (%)")
        ax.set_ylim(0, 105)
        ax.grid(True, which="both", linestyle="--", alpha=0.5)
        st.pyplot(fig)
