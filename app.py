"""AeroVision AI — Stylish & Accurate Streamlit Command Center for Aerial Object Classification & Detection."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import precision_recall_curve, roc_curve
import streamlit as st

from src.config import (
    CLS_DATA_DIR,
    DET_DATA_DIR,
    DEVICE,
    MODEL_SPECS,
    MODELS_DIR,
    PLOTS_DIR,
    RESULTS_DIR,
    YOLO_WEIGHTS,
)
from src.inference import (
    load_classifier,
    load_yolo_detector,
    predict_classification,
    predict_detection,
)

# ---------------------------------------------------------------------------
# Page Config & Custom Aerospace Surveillance Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AeroVision AI | Bird vs Drone Surveillance",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
    --bg-main: #060A13;
    --bg-card: rgba(15, 23, 42, 0.78);
    --border-subtle: rgba(56, 189, 248, 0.20);
    --accent-bird: #38BDF8;
    --accent-drone: #F97316;
    --accent-ok: #10B981;
    --text-primary: #F8FAFC;
    --text-muted: #94A3B8;
}

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

.stApp {
    background: radial-gradient(circle at 15% 10%, rgba(56, 189, 248, 0.08), transparent 35%),
                radial-gradient(circle at 85% 15%, rgba(249, 115, 22, 0.07), transparent 35%),
                linear-gradient(180deg, #060A13 0%, #0B1221 100%);
    color: var(--text-primary);
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #080E1A 0%, #0D1628 100%);
    border-right: 1px solid rgba(56, 189, 248, 0.16);
}

.hero-banner {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.95) 0%, rgba(17, 32, 58, 0.90) 60%, rgba(30, 41, 59, 0.85) 100%);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 16px;
    padding: 1.4rem 1.8rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 12px 35px rgba(0, 0, 0, 0.45);
}

.hero-title {
    font-size: 2.0rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0;
    background: linear-gradient(90deg, #F8FAFC 0%, #38BDF8 55%, #F97316 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-sub {
    color: #94A3B8;
    font-size: 0.96rem;
    margin-top: 0.35rem;
    margin-bottom: 0;
}

.telemetry-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 1rem 1.15rem;
    backdrop-filter: blur(10px);
    box-shadow: 0 6px 20px rgba(2, 6, 23, 0.4);
    height: 100%;
}

.telemetry-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8;
    margin-bottom: 0.25rem;
}

.telemetry-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.15;
}

.telemetry-delta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    margin-top: 0.3rem;
}

.badge-bird {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
    background: rgba(56, 189, 248, 0.16);
    color: #38BDF8;
    border: 1px solid rgba(56, 189, 248, 0.45);
}

.badge-drone {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
    background: rgba(249, 115, 22, 0.16);
    color: #FB923C;
    border: 1px solid rgba(249, 115, 22, 0.45);
}

.badge-ok {
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    background: rgba(16, 185, 129, 0.16);
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.4);
}

.alert-panel-drone {
    background: linear-gradient(90deg, rgba(249, 115, 22, 0.18), rgba(15, 23, 42, 0.85));
    border-left: 4px solid #F97316;
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    margin: 0.6rem 0 1rem 0;
}

.alert-panel-bird {
    background: linear-gradient(90deg, rgba(56, 189, 248, 0.16), rgba(15, 23, 42, 0.85));
    border-left: 4px solid #38BDF8;
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    margin: 0.6rem 0 1rem 0;
}

.mono {
    font-family: 'JetBrains Mono', monospace;
}

div[data-testid="stTabs"] button {
    font-weight: 600;
    font-size: 0.92rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

MODEL_COLORS = {
    "custom_cnn": "#94A3B8",
    "mobilenetv2": "#38BDF8",
    "resnet50": "#A855F7",
    "efficientnet_b0": "#10B981",
}


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_json_artifact(path_str: str) -> dict | None:
    p = Path(path_str)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


@st.cache_data(show_spinner=False)
def load_comparison_df() -> pd.DataFrame | None:
    p = RESULTS_DIR / "model_comparison.csv"
    if p.exists():
        return pd.read_csv(p)
    return None


@st.cache_resource(show_spinner=False)
def get_cached_classifier(model_key: str):
    return load_classifier(model_key)


@st.cache_resource(show_spinner=False)
def get_cached_yolo():
    return load_yolo_detector()


def list_test_samples(limit_per_class: int = 8) -> Dict[str, List[Path]]:
    samples: Dict[str, List[Path]] = {"bird": [], "drone": []}
    for cls in ("bird", "drone"):
        d = CLS_DATA_DIR / "test" / cls
        if d.exists():
            samples[cls] = sorted(d.glob("*.jpg"))[:limit_per_class]
    return samples


def kpi_card(label: str, value: str, delta: str = "", accent: str = "#38BDF8") -> str:
    return f"""
    <div class="telemetry-card">
        <div class="telemetry-label">{label}</div>
        <div class="telemetry-value">{value}</div>
        <div class="telemetry-delta" style="color: {accent};">{delta}</div>
    </div>
    """


def plotly_layout(fig: go.Figure, title: str = "", height: int = 400) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#F8FAFC")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        font=dict(family="Space Grotesk, sans-serif", color="#CBD5E1"),
        height=height,
        margin=dict(l=30, r=25, t=48, b=35),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)", zeroline=False)
    return fig


# ---------------------------------------------------------------------------
# Load Artifacts
# ---------------------------------------------------------------------------
eda_data = load_json_artifact(str(RESULTS_DIR / "eda_summary.json"))
train_data = load_json_artifact(str(RESULTS_DIR / "training_metrics.json"))
yolo_data = load_json_artifact(str(RESULTS_DIR / "yolo_metrics.json"))
best_meta = load_json_artifact(str(MODELS_DIR / "best_classifier_meta.json"))
comp_df = load_comparison_df()

available_models = [k for k, v in MODEL_SPECS.items() if v["checkpoint"].exists()]
best_model_key = (
    best_meta["best_model_key"]
    if best_meta and best_meta.get("best_model_key") in available_models
    else (available_models[0] if available_models else "custom_cnn")
)

# ---------------------------------------------------------------------------
# Sidebar Telemetry & Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛰️ AEROVISION AI")
    st.caption("Airspace Security & Avian Wildlife Intelligence")
    st.markdown("---")

    page = st.radio(
        "Command Module",
        [
            "🎯 Live Surveillance Lab",
            "📊 Model Benchmark & Comparison",
            "📦 YOLOv8 Detection Analytics",
            "🔬 Dataset EDA & Augmentation",
            "🧭 Mission & Capstone Brief",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### ⚙️ System Telemetry")
    st.markdown(
        f"**Compute:** `{str(DEVICE).upper()}`  \n"
        f"**Classifiers Ready:** `{len(available_models)}/4`  \n"
        f"**YOLOv8n Ready:** `{'ONLINE' if YOLO_WEIGHTS.exists() else 'OFFLINE'}`"
    )
    if best_meta:
        st.success(
            f"Best Classifier: **{best_meta['display_name']}**\n\n"
            f"Test Acc: `{best_meta['test_accuracy']*100:.2f}%` | F1: `{best_meta['test_f1_macro']*100:.2f}%`"
        )
    if yolo_data:
        st.info(
            f"YOLOv8n Test **mAP@50**: `{yolo_data['test']['mAP50']*100:.2f}%`\n\n"
            f"Precision: `{yolo_data['test']['precision']*100:.1f}%` | Recall: `{yolo_data['test']['recall']*100:.1f}%`"
        )

    st.markdown("---")
    st.caption("Classes: `0: Bird (Wildlife)` | `1: Drone (UAS)`")

# ---------------------------------------------------------------------------
# Hero Header + Global KPI Strip
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
            <div>
                <h1 class="hero-title">AeroVision AI — Aerial Object Classification & Detection</h1>
                <p class="hero-sub">Deep Learning Airspace Surveillance • Bird vs. Drone Classification (Custom CNN & Transfer Learning) + Real-Time YOLOv8 Localization</p>
            </div>
            <div>
                <span class="badge-bird">BIRD: WILDLIFE</span>
                <span class="badge-drone">DRONE: UAS ALERT</span>
                <span class="badge-ok">SYSTEM READY</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    total_imgs = eda_data["total_classification_images"] if eda_data else 3319
    st.markdown(kpi_card("Dataset Corpus", f"{total_imgs:,}", "Train 2,662 • Val 442 • Test 215", "#38BDF8"), unsafe_allow_html=True)
with c2:
    if best_meta:
        st.markdown(
            kpi_card(
                "Top Classifier",
                f"{best_meta['test_accuracy']*100:.2f}%",
                f"{best_meta['display_name']} • ROC-AUC {best_meta['test_roc_auc']:.4f}",
                "#10B981",
            ),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(kpi_card("Top Classifier", "Pending", "Run training pipeline", "#F97316"), unsafe_allow_html=True)
with c3:
    if yolo_data:
        st.markdown(
            kpi_card(
                "YOLOv8n Test mAP@50",
                f"{yolo_data['test']['mAP50']*100:.2f}%",
                f"mAP@50-95: {yolo_data['test']['mAP50_95']*100:.1f}%",
                "#F97316",
            ),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(kpi_card("YOLOv8n Detector", "Pending", "Run YOLO training", "#F97316"), unsafe_allow_html=True)
with c4:
    if train_data:
        best_res = train_data["models"][best_model_key]
        st.markdown(
            kpi_card(
                "Inference Speed",
                f"{best_res['ms_per_image']:.2f} ms/img",
                f"{best_res['model_size_mb']} MB • {best_res['total_params']/1e6:.2f}M params",
                "#A855F7",
            ),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(kpi_card("Inference Speed", "—", "Awaiting benchmark", "#A855F7"), unsafe_allow_html=True)

st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)


# ===========================================================================
# PAGE 1: LIVE SURVEILLANCE LAB
# ===========================================================================
if page == "🎯 Live Surveillance Lab":
    st.subheader("Interactive Airspace Classification & Object Detection")

    ctrl_col, view_col = st.columns([1.05, 1.95], gap="large")

    with ctrl_col:
        st.markdown("#### 1. Input Source")
        input_mode = st.radio(
            "Select source",
            ["Upload Image(s)", "Unseen Test-Set Sample"],
            horizontal=True,
        )

        uploaded_files = []
        selected_image: Image.Image | None = None
        ground_truth: str | None = None
        source_name: str = ""

        if input_mode == "Upload Image(s)":
            uploaded = st.file_uploader(
                "Upload aerial image(s) (.jpg, .jpeg, .png)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )
            if uploaded:
                uploaded_files = uploaded
                selected_image = ImageOps.exif_transpose(Image.open(uploaded[0])).convert("RGB")
                source_name = uploaded[0].name
        else:
            samples = list_test_samples(limit_per_class=10)
            cls_choice = st.selectbox("Ground-Truth Class", ["bird", "drone"], format_func=lambda x: x.title())
            cls_paths = samples.get(cls_choice, [])
            if cls_paths:
                idx = st.slider("Sample Index (Unseen Test Split)", 1, len(cls_paths), 1) - 1
                chosen_path = cls_paths[idx]
                selected_image = ImageOps.exif_transpose(Image.open(chosen_path)).convert("RGB")
                ground_truth = cls_choice.title()
                source_name = chosen_path.name
            else:
                st.warning("No test-set images found in `data/classification/test`.")

        st.markdown("#### 2. Inference Pipeline")
        pipeline_mode = st.selectbox(
            "Analysis Mode",
            [
                "Dual Pipeline (Classification + YOLOv8)",
                "Multi-Model Consensus (All 4 Classifiers)",
                "Classification Only",
                "YOLOv8 Object Detection Only",
            ],
        )

        selected_model_key = best_model_key
        if pipeline_mode in ("Dual Pipeline (Classification + YOLOv8)", "Classification Only") and available_models:
            selected_model_key = st.selectbox(
                "Classifier Architecture",
                available_models,
                index=available_models.index(best_model_key),
                format_func=lambda k: f"{MODEL_SPECS[k]['display_name']} ({MODEL_SPECS[k]['family']})"
                + (" ★ Best" if k == best_model_key else ""),
            )

        show_gradcam = st.checkbox("Enable Grad-CAM Visual Attention", value=True)
        conf_thresh = st.slider("YOLOv8 Confidence Threshold", 0.10, 0.90, 0.25, 0.05)
        iou_thresh = st.slider("YOLOv8 NMS IoU Threshold", 0.10, 0.90, 0.45, 0.05)

    with view_col:
        if selected_image is None:
            st.info("Upload an aerial image or switch to **Unseen Test-Set Sample** to run live classification & detection.")
        else:
            run_cls = pipeline_mode in (
                "Dual Pipeline (Classification + YOLOv8)",
                "Classification Only",
                "Multi-Model Consensus (All 4 Classifiers)",
            )
            run_det = pipeline_mode in (
                "Dual Pipeline (Classification + YOLOv8)",
                "YOLOv8 Object Detection Only",
            )

            cls_result = None
            consensus_results = []
            det_result = None

            if run_cls and available_models:
                if pipeline_mode == "Multi-Model Consensus (All 4 Classifiers)":
                    for mk in available_models:
                        m, _ = get_cached_classifier(mk)
                        consensus_results.append(predict_classification(selected_image, mk, model=m, with_gradcam=(mk == best_model_key and show_gradcam)))
                    cls_result = next((r for r in consensus_results if r["model_key"] == best_model_key), consensus_results[0])
                else:
                    m, _ = get_cached_classifier(selected_model_key)
                    cls_result = predict_classification(selected_image, selected_model_key, model=m, with_gradcam=show_gradcam)

            if run_det and YOLO_WEIGHTS.exists():
                ym = get_cached_yolo()
                det_result = predict_detection(selected_image, yolo_model=ym, conf_thresh=conf_thresh, iou_thresh=iou_thresh)

            # Operational Airspace Alert Banner
            primary_label = None
            primary_conf = 0.0
            if cls_result:
                primary_label = cls_result["predicted_class"]
                primary_conf = cls_result["confidence"]
            elif det_result and det_result["detections"]:
                top_det = max(det_result["detections"], key=lambda d: d["confidence"])
                primary_label = top_det["class"]
                primary_conf = top_det["confidence"]

            gt_badge = ""
            if ground_truth:
                matched = primary_label == ground_truth
                gt_badge = (
                    f"<span class='badge-ok'>GROUND TRUTH: {ground_truth.upper()} ({'MATCH' if matched else 'MISMATCH'})</span>"
                )

            if primary_label == "Drone":
                st.markdown(
                    f"""
                    <div class="alert-panel-drone">
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                            <div>
                                <strong style="color:#FB923C; font-size:1.05rem;">⚠️ UAS / DRONE SIGNATURE DETECTED ({primary_conf*100:.1f}%)</strong><br>
                                <span style="color:#CBD5E1; font-size:0.88rem;">Recommended Action: Trigger restricted-airspace perimeter alert & track flight trajectory.</span>
                            </div>
                            {gt_badge}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif primary_label == "Bird":
                st.markdown(
                    f"""
                    <div class="alert-panel-bird">
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                            <div>
                                <strong style="color:#38BDF8; font-size:1.05rem;">🕊️ AVIAN / BIRD SIGNATURE DETECTED ({primary_conf*100:.1f}%)</strong><br>
                                <span style="color:#CBD5E1; font-size:0.88rem;">Operational Context: Wildlife protection, ecological monitoring & runway bird-strike prevention.</span>
                            </div>
                            {gt_badge}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Visual Display Panels
            img_cols = st.columns(3 if (det_result and cls_result and cls_result["gradcam_overlay"] is not None) else 2)
            col_idx = 0
            with img_cols[col_idx]:
                st.image(selected_image, caption=f"Input Frame ({source_name})", use_container_width=True)
            col_idx += 1

            if det_result is not None:
                with img_cols[col_idx]:
                    st.image(
                        det_result["annotated_image"],
                        caption=f"YOLOv8n Detections ({det_result['counts']['Total']} objects • {det_result['latency_ms']} ms)",
                        use_container_width=True,
                    )
                col_idx += 1

            if cls_result and cls_result["gradcam_overlay"] is not None and col_idx < len(img_cols):
                with img_cols[col_idx]:
                    st.image(
                        cls_result["gradcam_overlay"],
                        caption=f"Grad-CAM Focus ({cls_result['display_name']})",
                        use_container_width=True,
                    )

            # Probability Gauges & Detection Readout
            if cls_result:
                p_bird = cls_result["probabilities"]["Bird"]
                p_drone = cls_result["probabilities"]["Drone"]
                m1, m2, m3 = st.columns(3)
                m1.metric("Prediction", cls_result["predicted_class"], f"{cls_result['confidence']*100:.2f}% confidence")
                m2.metric("Bird Probability", f"{p_bird*100:.2f}%")
                m3.metric("Drone Probability", f"{p_drone*100:.2f}%", delta=f"{cls_result['latency_ms']} ms")

                bar_fig = go.Figure(
                    go.Bar(
                        x=[p_bird * 100, p_drone * 100],
                        y=["Bird", "Drone"],
                        orientation="h",
                        marker_color=["#38BDF8", "#F97316"],
                        text=[f"{p_bird*100:.2f}%", f"{p_drone*100:.2f}%"],
                        textposition="auto",
                    )
                )
                bar_fig.update_xaxes(range=[0, 105], title="Class Probability (%)")
                st.plotly_chart(plotly_layout(bar_fig, f"{cls_result['display_name']} Confidence Distribution", height=210), use_container_width=True)

            if consensus_results:
                st.markdown("#### Multi-Model Consensus Table")
                cons_df = pd.DataFrame([
                    {
                        "Model": r["display_name"],
                        "Predicted Class": r["predicted_class"],
                        "Confidence (%)": round(r["confidence"] * 100, 2),
                        "P(Bird) %": round(r["probabilities"]["Bird"] * 100, 2),
                        "P(Drone) %": round(r["probabilities"]["Drone"] * 100, 2),
                        "Latency (ms)": r["latency_ms"],
                    }
                    for r in consensus_results
                ])
                st.dataframe(cons_df, use_container_width=True, hide_index=True)

            if det_result is not None:
                st.markdown("#### YOLOv8 Bounding-Box Telemetry")
                if det_result["detections"]:
                    det_df = pd.DataFrame(det_result["detections"])
                    det_df["confidence"] = (det_df["confidence"] * 100).round(2).astype(str) + "%"
                    st.dataframe(det_df, use_container_width=True, hide_index=True)
                else:
                    st.warning("No objects passed the current confidence threshold. Lower the YOLOv8 confidence slider to inspect weak detections.")

            # Batch Scanner if multiple images uploaded
            if len(uploaded_files) > 1:
                st.markdown("---")
                st.markdown(f"#### 📦 Batch Surveillance Scan ({len(uploaded_files)} Images)")
                batch_rows = []
                batch_gallery = []
                cls_m, _ = get_cached_classifier(selected_model_key) if available_models else (None, None)
                ym = get_cached_yolo() if YOLO_WEIGHTS.exists() else None
                for uf in uploaded_files:
                    im = ImageOps.exif_transpose(Image.open(uf)).convert("RGB")
                    c_out = predict_classification(im, selected_model_key, model=cls_m, with_gradcam=False) if cls_m else None
                    d_out = predict_detection(im, yolo_model=ym, conf_thresh=conf_thresh, iou_thresh=iou_thresh) if ym else None
                    batch_rows.append({
                        "Filename": uf.name,
                        "Classifier Pred": c_out["predicted_class"] if c_out else "N/A",
                        "Cls Confidence (%)": round(c_out["confidence"] * 100, 2) if c_out else 0.0,
                        "YOLO Birds": d_out["counts"]["Bird"] if d_out else 0,
                        "YOLO Drones": d_out["counts"]["Drone"] if d_out else 0,
                    })
                    if d_out:
                        batch_gallery.append((uf.name, d_out["annotated_image"]))

                bdf = pd.DataFrame(batch_rows)
                st.dataframe(bdf, use_container_width=True, hide_index=True)
                st.download_button(
                    "⬇️ Download Batch Surveillance CSV",
                    data=bdf.to_csv(index=False).encode("utf-8"),
                    file_name="aerovision_batch_results.csv",
                    mime="text/csv",
                )
                if batch_gallery:
                    g_cols = st.columns(min(3, len(batch_gallery)))
                    for i, (fn, ann_im) in enumerate(batch_gallery[:6]):
                        with g_cols[i % len(g_cols)]:
                            st.image(ann_im, caption=fn, use_container_width=True)


# ===========================================================================
# PAGE 2: MODEL BENCHMARK & COMPARISON
# ===========================================================================
elif page == "📊 Model Benchmark & Comparison":
    st.subheader("Classification Model Evaluation & Comparative Analytics")

    if not train_data or comp_df is None:
        st.warning("Classification metrics not found yet. Run `python -m src.train_classifiers` first.")
    else:
        models_dict = train_data["models"]

        st.markdown("#### 1. Master Benchmark Leaderboard (Test Split: 215 Images)")
        styled_df = comp_df.copy()
        for col in ["Val Accuracy", "Test Accuracy", "Test Precision", "Test Recall", "Test F1-Score", "ROC-AUC"]:
            if col in styled_df.columns:
                styled_df[col] = (styled_df[col] * 100).round(2) if col != "ROC-AUC" else styled_df[col].round(4)
        st.dataframe(styled_df, use_container_width=True, hide_index=True)

        col_a, col_b = st.columns(2, gap="large")
        with col_a:
            metrics_names = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
            fig_bar = go.Figure()
            for key, res in models_dict.items():
                vals = [
                    res["test_accuracy"] * 100,
                    res["test_precision_macro"] * 100,
                    res["test_recall_macro"] * 100,
                    res["test_f1_macro"] * 100,
                    res["test_roc_auc"] * 100,
                ]
                fig_bar.add_trace(
                    go.Bar(
                        name=res["display_name"],
                        x=metrics_names,
                        y=vals,
                        marker_color=MODEL_COLORS.get(key, "#38BDF8"),
                        text=[f"{v:.1f}" for v in vals],
                        textposition="outside",
                    )
                )
            fig_bar.update_layout(barmode="group")
            fig_bar.update_yaxes(range=[60, 106], title="Score (%)")
            st.plotly_chart(plotly_layout(fig_bar, "Test Metrics Comparison Across Architectures", height=420), use_container_width=True)

        with col_b:
            fig_eff = go.Figure()
            for key, res in models_dict.items():
                fig_eff.add_trace(
                    go.Scatter(
                        x=[res["ms_per_image"]],
                        y=[res["test_accuracy"] * 100],
                        mode="markers+text",
                        name=res["display_name"],
                        text=[res["display_name"]],
                        textposition="top center",
                        marker=dict(
                            size=max(18, min(55, res["model_size_mb"] * 0.9)),
                            color=MODEL_COLORS.get(key, "#38BDF8"),
                            line=dict(width=2, color="#F8FAFC"),
                        ),
                        hovertemplate=(
                            f"<b>{res['display_name']}</b><br>"
                            f"Accuracy: {res['test_accuracy']*100:.2f}%<br>"
                            f"Latency: {res['ms_per_image']} ms/img<br>"
                            f"Train Time: {res['training_time_sec']} s<br>"
                            f"Size: {res['model_size_mb']} MB<extra></extra>"
                        ),
                    )
                )
            fig_eff.update_xaxes(title="Inference Latency (ms / image)")
            fig_eff.update_yaxes(title="Test Accuracy (%)")
            st.plotly_chart(plotly_layout(fig_eff, "Accuracy vs. Inference Latency (Bubble = Model Size)", height=420), use_container_width=True)

        st.markdown("#### 2. Training & Validation Curves")
        selected_curve_models = st.multiselect(
            "Select models to plot",
            list(models_dict.keys()),
            default=list(models_dict.keys()),
            format_func=lambda k: models_dict[k]["display_name"],
        )
        if selected_curve_models:
            fig_hist = make_subplots(rows=1, cols=2, subplot_titles=("Validation Accuracy Trajectory", "Validation Loss Trajectory"))
            for key in selected_curve_models:
                hist = models_dict[key]["history"]
                ep = list(range(1, len(hist["val_acc"]) + 1))
                c = MODEL_COLORS.get(key, "#38BDF8")
                fig_hist.add_trace(go.Scatter(x=ep, y=hist["val_acc"], mode="lines+markers", name=f"{models_dict[key]['display_name']} Acc", line=dict(color=c, width=2.4)), row=1, col=1)
                fig_hist.add_trace(go.Scatter(x=ep, y=hist["val_loss"], mode="lines+markers", name=f"{models_dict[key]['display_name']} Loss", line=dict(color=c, width=2.4, dash="dot")), row=1, col=2)
            fig_hist.update_xaxes(title_text="Epoch", row=1, col=1)
            fig_hist.update_xaxes(title_text="Epoch", row=1, col=2)
            fig_hist.update_yaxes(title_text="Accuracy", row=1, col=1)
            fig_hist.update_yaxes(title_text="Loss", row=1, col=2)
            st.plotly_chart(plotly_layout(fig_hist, "Epoch-by-Epoch Validation Dynamics", height=400), use_container_width=True)

        st.markdown("#### 3. Confusion Matrix & ROC / Precision-Recall Analysis")
        cm_col, roc_col = st.columns([1.0, 1.3], gap="large")
        with cm_col:
            inspect_key = st.selectbox(
                "Inspect Confusion Matrix & Class Report",
                list(models_dict.keys()),
                index=list(models_dict.keys()).index(best_model_key),
                format_func=lambda k: models_dict[k]["display_name"],
            )
            cm = np.array(models_dict[inspect_key]["confusion_matrix"])
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=["Pred: Bird", "Pred: Drone"],
                    y=["Actual: Bird", "Actual: Drone"],
                    text=cm,
                    texttemplate="%{text}",
                    textfont=dict(size=20),
                    colorscale=[[0, "#0F172A"], [0.5, "#0284C7"], [1, "#38BDF8"]],
                    showscale=False,
                )
            )
            fig_cm.update_yaxes(autorange="reversed")
            st.plotly_chart(plotly_layout(fig_cm, f"{models_dict[inspect_key]['display_name']} Test Confusion Matrix", height=350), use_container_width=True)

            rep = models_dict[inspect_key]["classification_report"]
            rep_rows = []
            for lbl in ("Bird", "Drone"):
                if lbl in rep:
                    rep_rows.append({
                        "Class": lbl,
                        "Precision": f"{rep[lbl]['precision']*100:.2f}%",
                        "Recall": f"{rep[lbl]['recall']*100:.2f}%",
                        "F1-Score": f"{rep[lbl]['f1-score']*100:.2f}%",
                        "Support": int(rep[lbl]["support"]),
                    })
            st.dataframe(pd.DataFrame(rep_rows), use_container_width=True, hide_index=True)

        with roc_col:
            fig_roc = go.Figure()
            for key, res in models_dict.items():
                fpr, tpr, _ = roc_curve(res["y_true"], res["y_prob"])
                fig_roc.add_trace(
                    go.Scatter(
                        x=fpr,
                        y=tpr,
                        mode="lines",
                        name=f"{res['display_name']} (AUC={res['test_roc_auc']:.4f})",
                        line=dict(color=MODEL_COLORS.get(key, "#38BDF8"), width=2.5),
                    )
                )
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color="#475569", dash="dash")))
            fig_roc.update_xaxes(title="False Positive Rate")
            fig_roc.update_yaxes(title="True Positive Rate")
            st.plotly_chart(plotly_layout(fig_roc, "ROC Curves (Unseen Test Set)", height=450), use_container_width=True)


# ===========================================================================
# PAGE 3: YOLOV8 DETECTION ANALYTICS
# ===========================================================================
elif page == "📦 YOLOv8 Detection Analytics":
    st.subheader("YOLOv8n Object Detection Performance & Diagnostics")

    if not yolo_data:
        st.warning("YOLOv8 metrics not generated yet. Run `python -m src.train_yolo` first.")
    else:
        y1, y2, y3, y4 = st.columns(4)
        y1.markdown(kpi_card("Test mAP@50", f"{yolo_data['test']['mAP50']*100:.2f}%", f"Val: {yolo_data['val']['mAP50']*100:.2f}%", "#10B981"), unsafe_allow_html=True)
        y2.markdown(kpi_card("Test mAP@50-95", f"{yolo_data['test']['mAP50_95']*100:.2f}%", f"Val: {yolo_data['val']['mAP50_95']*100:.2f}%", "#38BDF8"), unsafe_allow_html=True)
        y3.markdown(kpi_card("Test Precision / Recall", f"{yolo_data['test']['precision']*100:.1f}% / {yolo_data['test']['recall']*100:.1f}%", "Box Localization", "#F97316"), unsafe_allow_html=True)
        y4.markdown(kpi_card("Per-Class AP@50", f"B:{yolo_data['test']['per_class_ap50']['Bird']*100:.1f}% | D:{yolo_data['test']['per_class_ap50']['Drone']*100:.1f}%", f"Train Time: {yolo_data['training_time_sec']}s", "#A855F7"), unsafe_allow_html=True)

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

        tab_curves, tab_diag, tab_samples = st.tabs(["📈 Training Results", "🎯 PR / F1 / Confusion", "🖼️ Unseen Test Detections"])
        with tab_curves:
            p = PLOTS_DIR / "yolo_results.png"
            if p.exists():
                st.image(str(p), caption="YOLOv8n Training & Validation Losses + mAP Progression", use_container_width=True)
        with tab_diag:
            dc1, dc2, dc3 = st.columns(3)
            for col, fname, cap in [
                (dc1, "yolo_PR_curve.png", "Precision-Recall Curve"),
                (dc2, "yolo_F1_curve.png", "F1-Confidence Curve"),
                (dc3, "yolo_confusion_matrix_normalized.png", "Normalized Confusion Matrix"),
            ]:
                fp = PLOTS_DIR / fname
                if fp.exists():
                    col.image(str(fp), caption=cap, use_container_width=True)
        with tab_samples:
            sample_dir = PLOTS_DIR / "yolo_samples"
            sample_imgs = sorted(sample_dir.glob("*.jpg")) if sample_dir.exists() else []
            if sample_imgs:
                scols = st.columns(3)
                for idx, sp in enumerate(sample_imgs[:6]):
                    scols[idx % 3].image(str(sp), caption=sp.name, use_container_width=True)
            else:
                st.info("Sample YOLOv8 prediction frames will appear here after running `src.train_yolo`.")


# ===========================================================================
# PAGE 4: DATASET EDA & AUGMENTATION
# ===========================================================================
elif page == "🔬 Dataset EDA & Augmentation":
    st.subheader("Exploratory Data Analysis & Preprocessing Pipeline")

    if not eda_data:
        st.warning("EDA summary not found yet. Run `python -m src.data_pipeline` first.")
    else:
        sc = eda_data["split_counts"]
        splits_df = pd.DataFrame([
            {
                "Split": s.upper(),
                "Bird": sc[s]["bird"],
                "Drone": sc[s]["drone"],
                "Total": sc[s]["bird"] + sc[s]["drone"],
                "Drone Share (%)": round(sc[s]["drone"] / max(sc[s]["bird"] + sc[s]["drone"], 1) * 100, 1),
            }
            for s in ("train", "valid", "test")
        ])

        e1, e2, e3, e4 = st.columns(4)
        e1.markdown(kpi_card("Corrupted Images", str(eda_data["corrupted_files_count"]), "PIL verification passed", "#10B981"), unsafe_allow_html=True)
        e2.markdown(kpi_card("Train Imbalance Ratio", f"{eda_data['train_imbalance_ratio']}:1", "Handled via class-weighted loss", "#38BDF8"), unsafe_allow_html=True)
        dims = eda_data["image_dimensions"]
        e3.markdown(kpi_card("Source Resolution", f"{dims['min_width']}x{dims['min_height']}", f"Resized to 224x224 (Cls) / 416x416 (YOLO)", "#F97316"), unsafe_allow_html=True)
        e4.markdown(kpi_card("Mean File Size", f"{dims['mean_file_size_kb']} KB", "RGB .jpg format", "#A855F7"), unsafe_allow_html=True)

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

        ec1, ec2 = st.columns([1.15, 1.0], gap="large")
        with ec1:
            fig_split = go.Figure()
            fig_split.add_trace(go.Bar(name="Bird", x=splits_df["Split"], y=splits_df["Bird"], marker_color="#38BDF8", text=splits_df["Bird"], textposition="auto"))
            fig_split.add_trace(go.Bar(name="Drone", x=splits_df["Split"], y=splits_df["Drone"], marker_color="#F97316", text=splits_df["Drone"], textposition="auto"))
            fig_split.update_layout(barmode="group")
            st.plotly_chart(plotly_layout(fig_split, "Dataset Distribution Across Train / Valid / Test", height=360), use_container_width=True)
        with ec2:
            st.markdown("#### Split Summary Table")
            st.dataframe(splits_df, use_container_width=True, hide_index=True)
            st.markdown("#### Preprocessing & Augmentation Stack")
            st.markdown(
                """
                - **Normalization:** Pixel values scaled to `[0, 1]` (`ToTensor`), plus ImageNet channel standardization for Transfer Learning backbones.
                - **Spatial Resize:** Fixed `224 × 224` input for CNN classifiers; `416 × 416` for YOLOv8.
                - **Data Augmentation:** RandomResizedCrop (`0.78–1.0`), Horizontal Flip (`p=0.5`), Rotation (`±20°`), ColorJitter (brightness/contrast/saturation), RandomAffine translation & zoom.
                """
            )

        t1, t2, t3 = st.tabs(["🖼️ Sample Grid", "🌀 Augmentation Showcase", "📦 YOLOv8 Box Stats"])
        with t1:
            if (PLOTS_DIR / "eda_sample_grid.png").exists():
                st.image(str(PLOTS_DIR / "eda_sample_grid.png"), use_container_width=True)
        with t2:
            if (PLOTS_DIR / "eda_augmentation_showcase.png").exists():
                st.image(str(PLOTS_DIR / "eda_augmentation_showcase.png"), use_container_width=True)
        with t3:
            if (PLOTS_DIR / "eda_yolo_bbox_stats.png").exists():
                st.image(str(PLOTS_DIR / "eda_yolo_bbox_stats.png"), use_container_width=True)
            yolo_st = eda_data.get("yolo_detection_stats", {})
            if yolo_st:
                st.json(yolo_st)


# ===========================================================================
# PAGE 5: MISSION & CAPSTONE BRIEF
# ===========================================================================
else:
    st.subheader("Mission Architecture, Business Use Cases & Capstone Summary")
    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown(
            """
            #### 📌 Problem Statement
            Build a deep-learning aerial vision pipeline capable of **binary classification** (**Bird** vs. **Drone**) using a Custom CNN and Transfer Learning backbones, paired with **YOLOv8 object detection** for real-time bounding-box localization in cluttered sky scenes.

            #### 🌍 Real-Time Business Use Cases
            1. **Wildlife Protection:** Detect birds near wind farms & turbines to trigger deterrent or curtailment protocols.
            2. **Security & Defense Surveillance:** Identify unauthorized drones (UAS) in restricted airspace for rapid alerts.
            3. **Airport Bird-Strike Prevention:** Monitor runway corridors for flock activity to reduce aviation hazards.
            4. **Environmental Research:** Automated ecological census of bird populations without UAS misclassification.
            """
        )
    with col2:
        st.markdown(
            """
            #### 🏗️ Modular Pipeline Architecture
            - `src/data_pipeline.py` — Dataset verification, EDA, normalization (`[0, 1]`), augmentation, inverse-frequency class weights.
            - `src/models.py` — Custom 4-stage BatchNorm CNN + MobileNetV2, ResNet50, EfficientNet-B0 + Grad-CAM attention.
            - `src/train_classifiers.py` — Two-phase transfer learning, EarlyStopping, ModelCheckpoint, CosineAnnealingLR.
            - `src/train_yolo.py` — YOLOv8n training, `data_local.yaml` generation, val/test mAP benchmarking.
            - `src/inference.py` & `app.py` — Real-time Streamlit Command Center with batch scanning & explainability.
            """
        )
    report_p = Path("MODEL_COMPARISON_REPORT.md")
    if report_p.exists():
        with st.expander("📄 Read Full Model Comparison Report", expanded=False):
            st.markdown(report_p.read_text(encoding="utf-8"))
