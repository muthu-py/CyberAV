import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

# ---------------------
# Load and merge datasets
# ---------------------
datasets = {
    "DoS_dataset.csv": "attack",
    "Fuzzy_dataset.csv": "attack",
    "RPM_dataset.csv": "normal",
    "gear_dataset.csv": "normal"
}

frames = []
for file, label in datasets.items():
    df = pd.read_csv(file)
    df["label"] = label
    frames.append(df)

data = pd.concat(frames, ignore_index=True)
print(f"✅ Combined dataset shape: {data.shape}")

# ---------------------
# Preprocess features
# ---------------------
# Keep only numeric payload columns
byte_cols = [col for col in data.columns if col.strip().isdigit() or col.strip().startswith('D')]
if not byte_cols:
    byte_cols = [c for c in data.columns if c not in ["Timestamp", "ID", "label"]]

X = data[byte_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
y = LabelEncoder().fit_transform(data["label"])

# ---------------------
# Split train/test
# ---------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------------
# Train model
# ---------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ---------------------
# Evaluate
# ---------------------
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.imshow(cm, cmap='Blues')
plt.title("Confusion Matrix")
plt.colorbar()
plt.show()

# ---------------------
# Save model
# ---------------------
import joblib
joblib.dump(model, "cyberattack_detector.pkl")
print("✅ Model saved as cyberattack_detector.pkl")
