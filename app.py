from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model
from src.data_utils import read_video, CLASSES

st.set_page_config(page_title="Human Activity Recognition", page_icon="🎥", layout="wide")
st.title("🎥 AI-Based Human Activity Recognition")
st.write("Upload a short video to classify the activity using a CNN + LSTM model.")

model_path = Path("models/activity_cnn_lstm.keras")
if not model_path.exists():
    st.warning("The trained model is not available yet. Follow the README training steps first.")
    st.info("This app requires a trained model; it does not claim predictions before training.")
    st.stop()

@st.cache_resource
def get_model():
    return load_model(model_path)

uploaded = st.file_uploader("Choose a video", type=["mp4", "avi", "mov", "mkv"])
if uploaded:
    suffix = Path(uploaded.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        video_path = tmp.name
    st.video(uploaded)
    if st.button("Analyze activity", type="primary"):
        with st.spinner("Analyzing video..."):
            clip = read_video(video_path)
            probabilities = get_model().predict(np.expand_dims(clip, 0), verbose=0)[0]
            idx = int(np.argmax(probabilities))
            label = CLASSES[idx]
            confidence = float(probabilities[idx])
        st.subheader(f"Detected activity: {label.title()}")
        st.metric("Model confidence", f"{confidence:.1%}")
        chart = pd.DataFrame({"Activity": CLASSES, "Probability": probabilities})
        st.bar_chart(chart.set_index("Activity"))
        if label == "falling" and confidence >= 0.60:
            st.error("Possible fall detected. Please verify the video and check on the person.")
        else:
            st.success("Analysis complete. This is an AI prediction, not a safety guarantee.")
        st.caption("Predictions can be wrong. Do not use this demo as a substitute for emergency monitoring.")
