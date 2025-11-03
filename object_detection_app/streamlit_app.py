
import streamlit as st
import cv2
from PIL import Image
import numpy as np
import pandas as pd
from ultralytics import YOLO
import json

# Import your functions here (or copy them)

st.set_page_config(page_title="Room-wise Object Detection", layout="wide")

st.title("🏠 Room-wise Unique Object Detection System")
st.markdown("---")

# Sidebar
st.sidebar.header("Configuration")
model_path = st.sidebar.text_input(
    "Model Path",
    "runs/detect/homeobjects_unique_detector/weights/best.pt",
    key="cfg_model_path",
)
confidence = st.sidebar.slider(
    "Confidence Threshold", 0.0, 1.0, 0.5, 0.05, key="cfg_confidence"
)

# Load model
@st.cache_resource
def load_model(path: str):
    return YOLO(path)

try:
    model = load_model(model_path)
    st.sidebar.success("✓ Model loaded successfully")
except Exception as e:
    st.sidebar.error(f"✗ Failed to load model: {e}")
    st.stop()


def results_to_dataframe(res) -> pd.DataFrame:
    """Convert a single Ultralytics result to a pandas DataFrame."""
    names = res.names if hasattr(res, "names") and res.names else getattr(model, "names", {})
    rows = []
    if getattr(res, "boxes", None) is not None and res.boxes is not None:
        for b in res.boxes:
            cls_id = int(b.cls[0].item()) if b.cls is not None else -1
            conf = float(b.conf[0].item()) if b.conf is not None else None
            xyxy = b.xyxy[0].tolist() if b.xyxy is not None else [None, None, None, None]
            rows.append(
                {
                    "class_id": cls_id,
                    "class_name": names.get(cls_id, str(cls_id)),
                    "confidence": round(conf, 3) if conf is not None else None,
                    "x1": int(xyxy[0]) if xyxy[0] is not None else None,
                    "y1": int(xyxy[1]) if xyxy[1] is not None else None,
                    "x2": int(xyxy[2]) if xyxy[2] is not None else None,
                    "y2": int(xyxy[3]) if xyxy[3] is not None else None,
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by="confidence", ascending=False)
    return df


def annotate_result(res) -> np.ndarray:
    """Get an RGB annotated image from a single Ultralytics result."""
    annotated_bgr = res.plot()  # returns BGR ndarray
    annotated_rgb = annotated_bgr[:, :, ::-1]
    return annotated_rgb

# Main interface
tab1, tab2, tab3 = st.tabs(["📷 Single Image", "📁 Batch Processing", "📊 Analytics"])

with tab1:
    st.header("Upload and Analyze Single Image")
    
    uploaded_file = st.file_uploader(
        "Choose an image", type=['jpg', 'jpeg', 'png'], key="single_uploader"
    )
    
    if uploaded_file:
        # Display original image
        image = Image.open(uploaded_file)
        st.image(image, caption="Original Image", use_column_width=True)
        
        if st.button("🔍 Detect Objects", key="btn_detect_single"):
            # Run YOLO inference
            with st.spinner("Running detection..."):
                res_list = model.predict(image, conf=confidence)
                res = res_list[0]
                df = results_to_dataframe(res)
                annotated = annotate_result(res)

            st.success("Processing complete!")

            # Show results
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Detection Results")
                if df.empty:
                    st.info("No objects detected above the threshold.")
                else:
                    st.dataframe(df, use_container_width=True)

            with col2:
                st.subheader("Visualized Output")
                st.image(annotated, caption="Detections", use_column_width=True)

            # Store to session state for Analytics
            st.session_state["last_single_df"] = df
            st.session_state["last_single_counts"] = df["class_name"].value_counts() if not df.empty else pd.Series(dtype=int)

with tab2:
    st.header("Batch Image Processing")
    
    uploaded_files = st.file_uploader(
        "Upload multiple images",
        type=['jpg', 'jpeg', 'png'],
        accept_multiple_files=True,
        key="batch_uploader",
    )
    
    if uploaded_files:
        st.write(f"Uploaded {len(uploaded_files)} images")
        
        if st.button("🚀 Process All Images", key="btn_process_batch"):
            all_rows = []
            image_panels = []
            with st.spinner("Processing batch..."):
                for f in uploaded_files:
                    img = Image.open(f).convert("RGB")
                    res = model.predict(img, conf=confidence)[0]
                    df = results_to_dataframe(res)
                    df["image"] = getattr(f, 'name', 'image')
                    all_rows.append(df)
                    annotated = annotate_result(res)
                    image_panels.append((getattr(f, 'name', 'image'), annotated, df))

            summary_df = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
            st.success(f"Processed {len(uploaded_files)} images")

            # Visualize per-image results
            for name, annotated, df in image_panels:
                st.subheader(f"Results: {name}")
                c1, c2 = st.columns([2, 1])
                with c1:
                    st.image(annotated, caption=name, use_column_width=True)
                with c2:
                    if df.empty:
                        st.info("No detections.")
                    else:
                        st.dataframe(df.drop(columns=["image"]), use_container_width=True)

            # Show summary
            st.subheader("Summary: detections by class")
            if summary_df.empty:
                st.info("No detections in batch.")
            else:
                counts = summary_df.groupby("class_name").size().sort_values(ascending=False)
                st.bar_chart(counts)
            # Save for Analytics tab
            st.session_state["last_batch_summary"] = summary_df if not summary_df.empty else pd.DataFrame()

with tab3:
    st.header("Analytics Dashboard")
    
    # Simple analytics from last run (single or batch)
    if "last_batch_summary" in st.session_state and not st.session_state["last_batch_summary"].empty:
        df_sum = st.session_state["last_batch_summary"]
        st.subheader("Detections by class (last batch)")
        counts = df_sum.groupby("class_name").size().sort_values(ascending=False)
        st.bar_chart(counts)
    elif "last_single_counts" in st.session_state and not st.session_state["last_single_counts"].empty:
        st.subheader("Detections by class (last single image)")
        st.bar_chart(st.session_state["last_single_counts"])
    else:
        st.info("Run detection on an image or batch to see analytics here.")
