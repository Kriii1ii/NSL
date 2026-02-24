import joblib
import numpy as np

# Paths to your saved model and encoder
MODEL_PATH = "/Users/aakritiguragain/Desktop/NSL/nsl_model.pkl"
ENCODER_PATH = "/Users/aakritiguragain/Desktop/NSL/label_encoder.pkl"

# Load model and label encoder
model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)

# Example: replace this with your actual feature vector for a gesture
# It should have the same shape as your training features (e.g., 126,)
sample_features = np.random.rand(126)  # <-- replace with real data

# Reshape to (1, n_features) for prediction
sample_features = sample_features.reshape(1, -1)

# Predict class probabilities
probabilities = model.predict_proba(sample_features)[0]

# Predict class index
predicted_index = np.argmax(probabilities)

# Map index to label
predicted_label = label_encoder.inverse_transform([predicted_index])[0]

# Print results
print("Predicted class:", predicted_label)
print("Class probabilities:")
for cls, prob in zip(label_encoder.classes_, probabilities):
    print(f"{cls}: {prob:.4f}")
