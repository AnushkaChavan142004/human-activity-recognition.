# AI-Based Human Activity Recognition (CNN + LSTM)

A beginner-friendly deep-learning project that classifies short videos into four activities:
**walking, running, sitting, and falling**. A CNN extracts visual features from each frame,
and an LSTM learns patterns across the frame sequence. A Streamlit interface lets a user
upload a video and view the predicted class and confidence scores.

## Important
This repository contains a learning/demo implementation. It is **not a validated fall-detection
or medical/safety system**. Predictions depend on the quality and representativeness of your
training videos. Never rely on it for emergency monitoring.

## Project structure

```text
human-activity-recognition/
├── app.py
├── train.py
├── predict.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data_utils.py
│   └── model.py
├── data/
│   └── raw/
│       ├── walking/
│       ├── running/
│       ├── sitting/
│       └── falling/
└── models/                 # created after training; model file is not included
```

## 1. Install

Use Python 3.10 or 3.11 for broad TensorFlow compatibility.

### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run ` .venv\\Scripts\\activate.bat ` from Command Prompt instead.

## 2. Add your dataset

Place short labeled video clips in the matching folders:

- `data/raw/walking/`
- `data/raw/running/`
- `data/raw/sitting/`
- `data/raw/falling/`

Supported formats: MP4, AVI, MOV, MKV. Use consented, appropriately licensed videos.
Keep clips short and make sure each clip mainly contains the folder's activity.
Try to collect multiple people, camera angles, backgrounds, and lighting conditions.
A practical starting point is 30–50 clips per class; more varied data is better.

## 3. Train the model

From the project root:

```bash
python train.py --epochs 20 --batch-size 8
```

The best model is saved to `models/activity_cnn_lstm.keras`.

## 4. Run the dashboard

```bash
streamlit run app.py
```

A browser tab opens. Upload a video and click **Analyze activity**.

## 5. Predict from the command line

```bash
python predict.py --video path/to/your_video.mp4
```

## How it works

1. OpenCV reads a video and samples 16 frames.
2. Frames are resized to 64 × 64 and normalized.
3. A CNN extracts features from each frame.
4. An LSTM learns temporal patterns between frames.
5. A softmax layer returns probabilities for the four activity classes.

## Limitations and responsible use

- This model needs labeled training videos before it can make meaningful predictions.
- Small or biased datasets can cause poor generalization and false alarms/missed falls.
- A single video may contain more than one activity; this baseline predicts one overall class.
- Confidence is not the same as real-world certainty.
- Do not use this project as a medical device or as the only means of detecting a fall.

## GitHub upload

Create a new GitHub repository, for example `human-activity-recognition`.
Upload the project files and folders. Do not upload `.venv`, private videos, or personal data.
The trained model is generated locally and is ignored by Git by default.
