# Nepali Sign Language Recognition System (NSL)

A computer vision and machine learning project that recognizes Nepali Sign Language hand gestures in real time using a webcam.

## Features
- Real-time hand detection and tracking using MediaPipe.
- Extraction of 21 hand landmarks per hand.
- Gesture data collection and preprocessing.
- Random Forest-based gesture classification.
- Real-time gesture prediction through a Tkinter desktop interface.
- Nepali Unicode text display.

## Tech Stack
- **Programming:** Python
- **Computer Vision:** OpenCV, MediaPipe
- **Machine Learning:** Scikit-learn (Random Forest)
- **Data Processing:** NumPy
- **Model Persistence:** Joblib
- **Interface:** Tkinter, Pillow

## Workflow
1. **Data Collection:** Capture and store hand landmark coordinates for different gestures.
2. **Feature Extraction:** Extract 3D coordinates from 21 landmarks per hand.
3. **Model Training:** Train a Random Forest classifier using the collected gesture dataset.
4. **Real-Time Recognition:** Detect hand gestures through a webcam and display predicted labels.

## Installation

```bash
git clone https://github.com/Kriii1ii/NSL.git
cd NSL

pip install opencv-python mediapipe numpy scikit-learn joblib pillow
```

## Usage

```bash
# Collect gesture samples
python src/collect_gesture_data.py

# Train the classification model
python src/train_model.py

# Run real-time recognition
python src/real_time_predict.py
```

## Future Improvements
- Expand the gesture dataset.
- Improve recognition accuracy and robustness.
- Explore continuous sign sequence recognition.
