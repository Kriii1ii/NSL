import joblib

# Load your label encoder
le = joblib.load("label_encoder.pkl") 

# Inspect the classes
print("Classes recognized by LabelEncoder:")
print(le.classes_)

