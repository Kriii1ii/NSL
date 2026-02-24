import cv2
import mediapipe as mp
import numpy as np
import os
import time

# ===== CONFIG =====
GESTURE = input("Enter gesture name (नमस्ते, sick, number, reading, धन्यवाद): ")
SAMPLES = 300           # Total samples per gesture
DATASET_PATH = "dataset"
DELAY = 0.2             # Delay in seconds between samples

# ===== SETUP =====
if not os.path.exists(os.path.join(DATASET_PATH, GESTURE)):
    os.makedirs(os.path.join(DATASET_PATH, GESTURE))

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,   # Track up to 2 hands
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

count = 0
print(f"Collecting data for: {GESTURE}")
print("Press 'q' to quit")

last_capture_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    landmarks = []

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

        # Automatically save sample every DELAY seconds
        if landmarks and (time.time() - last_capture_time) > DELAY:
            npy_path = os.path.join(DATASET_PATH, GESTURE, f"{GESTURE}_{count}.npy")
            np.save(npy_path, np.array(landmarks))
            count += 1
            last_capture_time = time.time()
            print(f"Saved sample {count}/{SAMPLES}")

    cv2.putText(frame, f"Samples: {count}/{SAMPLES}",
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)
    
    cv2.imshow("Collecting NSL Data", frame)

    if count >= SAMPLES or cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Finished collecting {count} samples for {GESTURE}")
