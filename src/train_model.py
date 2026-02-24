import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ===== CONFIG =====
DATASET_PATH = "/Users/kritikaacharya/Downloads/NSL 2/dataset"
gestures = os.listdir(DATASET_PATH)

MAX_HANDS = 2
LANDMARKS_PER_HAND = 21 * 3
FEATURE_LENGTH = MAX_HANDS * LANDMARKS_PER_HAND  # 126

X = []
y = []

# ===== LOAD DATA =====
for gesture in gestures:
    gesture_path = os.path.join(DATASET_PATH, gesture)
    # Skip non-directory files like .DS_Store
    if not os.path.isdir(gesture_path):
        continue
    for file in os.listdir(gesture_path):
        if file.endswith(".npy"):
            landmarks = np.load(os.path.join(gesture_path, file))
            
            # Pad missing hand if needed
            if len(landmarks) < FEATURE_LENGTH:
                landmarks = np.pad(landmarks, (0, FEATURE_LENGTH - len(landmarks)), 'constant')
            
            X.append(landmarks)
            y.append(gesture)

X = np.array(X)
y = np.array(y)

print(f"Loaded dataset: {X.shape[0]} samples, feature length {X.shape[1]}")

# ===== ENCODE LABELS =====
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# ===== SPLIT DATA =====
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, shuffle=True
)

print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")

# ===== TRAIN MODEL =====
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)

# ===== TEST MODEL =====
y_pred = clf.predict(X_test)
print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# ===== SAVE MODEL =====
joblib.dump(clf, "nsl_model.pkl")
joblib.dump(le, "label_encoder.pkl")
print("Model and label encoder saved successfully!")
