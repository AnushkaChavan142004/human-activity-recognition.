import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from src.data_utils import read_video, CLASSES

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--model", default="models/activity_cnn_lstm.keras")
    args = parser.parse_args()

    model = load_model(args.model)
    clip = read_video(args.video)
    probabilities = model.predict(np.expand_dims(clip, 0), verbose=0)[0]
    index = int(np.argmax(probabilities))
    result = {
        "activity": CLASSES[index],
        "confidence": float(probabilities[index]),
        "probabilities": {name: float(prob) for name, prob in zip(CLASSES, probabilities)}
    }
    print(json.dumps(result, indent=2))
    if result["activity"] == "falling" and result["confidence"] >= 0.60:
        print("WARNING: Possible fall detected. Please verify the video.")

if __name__ == "__main__":
    main()
