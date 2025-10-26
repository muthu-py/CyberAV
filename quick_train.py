#!/usr/bin/env python3
"""
Quick and simple CAN attack detection training
Minimal preprocessing, maximum simplicity
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load data with labels
# print("Loading datasets...")

# Load each dataset with labels
dos_data = pd.read_csv("Attack_data/DoS_dataset.csv", header=None, nrows=50000)  # Limit for speed
dos_data['label'] = 1  # Attack

fuzzy_data = pd.read_csv("Attack_data/Fuzzy_dataset.csv", header=None, nrows=50000)
fuzzy_data['label'] = 1  # Attack

gear_data = pd.read_csv("Attack_data/gear_dataset.csv", header=None, nrows=50000) 
gear_data['label'] = 1  # Attack

rpm_data = pd.read_csv("Attack_data/RPM_dataset.csv", header=None, nrows=50000)
rpm_data['label'] = 1  # Attack

# Load normal run data (only normal dataset)
try:
    normal_data = pd.read_csv("normal_run_data/normal_run_data.txt", header=None, nrows=50000)
    normal_data['label'] = 0  # Normal
except Exception as e:
    print(f"Warning: failed to load normal_run_data/normal_run_data.txt ({e}). Using RPM as normal is not desired.")
    # Fallback: create empty normal frame if missing
    normal_data = pd.DataFrame(columns=list(range(0, 12)))
    normal_data['label'] = 0

# Combine all data
print("Combining datasets...")
all_data = pd.concat([dos_data, fuzzy_data, gear_data, rpm_data, normal_data], ignore_index=True)

print(f"Total samples: {len(all_data)}")
print(f"Attack samples: {sum(all_data['label'])}")
print(f"Normal samples: {len(all_data) - sum(all_data['label'])}")

# Simple feature extraction - use first 8 payload columns
feature_cols = list(range(8))  # Use first 8 columns as features

# Convert hex strings to numeric values
def hex_to_numeric(val):
    try:
        # Remove any non-hex characters and convert
        clean_val = str(val).strip().replace(' ', '')
        if clean_val and all(c in '0123456789abcdefABCDEF' for c in clean_val):
            return int(clean_val, 16)
        else:
            return 0
    except:
        return 0

# Apply conversion to feature columns
X = all_data[feature_cols].applymap(hex_to_numeric)
y = all_data['label']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
print("Training RandomForest...")
model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(model, "quick_can_model.joblib")
print("\nModel saved as 'quick_can_model.joblib'")

# Show feature importance
feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 5 Most Important Features:")
print(feature_importance.head())
