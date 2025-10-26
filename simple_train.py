#!/usr/bin/env python3
"""
Simple CAN bus attack detection model training
Works directly with the CSV files without complex preprocessing
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib
import os

def load_can_data():
    """Load and combine all CAN dataset files"""
    datasets = {
        "Attack_data/DoS_dataset.csv": 1,      # Attack
        "Attack_data/Fuzzy_dataset.csv": 1,    # Attack  
        "Attack_data/gear_dataset.csv": 1,     # Attack
        "Attack_data/RPM_dataset.csv": 1       # Attack
    }
    
    all_data = []
    
    for filename, label in datasets.items():
        if os.path.exists(filename):
            print(f"Loading {filename}...")
            try:
                # Read CSV with no header
                df = pd.read_csv(filename, header=None)
                
                # Add labels
                df['label'] = label
                df['source'] = filename
                
                # Take a sample to avoid memory issues (first 100k rows)
                df = df.head(100000)
                all_data.append(df)
                print(f"  Loaded {len(df)} rows")
                
            except Exception as e:
                print(f"Error loading {filename}: {e}")
        else:
            print(f"File not found: {filename}")
    
    # Load normal run data as the only normal source
    normal_path = os.path.join("normal_run_data", "normal_run_data.txt")
    if os.path.exists(normal_path):
        try:
            print(f"Loading {normal_path}...")
            normal_df = pd.read_csv(normal_path, header=None)
            normal_df['label'] = 0
            normal_df['source'] = normal_path
            # Sample to manage memory
            normal_df = normal_df.head(100000)
            all_data.append(normal_df)
            print(f"  Loaded {len(normal_df)} rows (normal)")
        except Exception as e:
            print(f"Warning: failed to load {normal_path}: {e}")
    else:
        print(f"Warning: {normal_path} not found. No explicit normal data loaded.")

    if not all_data:
        raise ValueError("No data files found!")

    return pd.concat(all_data, ignore_index=True)

def extract_features(df):
    """Extract simple features from CAN data"""
    print("Extracting features...")
    
    # Basic features from the first few columns
    features = pd.DataFrame()
    
    # Timestamp features
    if len(df.columns) > 0:
        features['timestamp'] = pd.to_numeric(df.iloc[:, 0], errors='coerce')
        features['timestamp_diff'] = features['timestamp'].diff().fillna(0)
    
    # CAN ID features  
    if len(df.columns) > 1:
        # Convert hex CAN ID to numeric
        can_ids = df.iloc[:, 1].astype(str).str.replace(r'[^0-9a-fA-F]', '', regex=True)
        features['can_id'] = can_ids.apply(lambda x: int(x, 16) if x else 0)
        features['can_id_unique'] = features['can_id'].nunique()
    
    # DLC (Data Length Code)
    if len(df.columns) > 2:
        features['dlc'] = pd.to_numeric(df.iloc[:, 2], errors='coerce').fillna(0)
    
    # Payload features (columns 3-10)
    payload_cols = df.iloc[:, 3:11] if len(df.columns) > 3 else pd.DataFrame()
    if not payload_cols.empty:
        # Convert payload to numeric
        payload_numeric = payload_cols.apply(lambda x: pd.to_numeric(x, errors='coerce').fillna(0))
        
        # Statistical features
        features['payload_mean'] = payload_numeric.mean(axis=1)
        features['payload_std'] = payload_numeric.std(axis=1)
        features['payload_sum'] = payload_numeric.sum(axis=1)
        features['payload_max'] = payload_numeric.max(axis=1)
        features['payload_min'] = payload_numeric.min(axis=1)
        
        # Individual byte features
        for i in range(min(8, len(payload_cols.columns))):
            features[f'byte_{i}'] = payload_numeric.iloc[:, i]
    
    # Fill any remaining NaN values
    features = features.fillna(0)
    
    print(f"Extracted {features.shape[1]} features")
    return features

def train_models(X, y):
    """Train both supervised and unsupervised models"""
    print("Training models...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 1. RandomForest (Supervised)
    print("Training RandomForest...")
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    
    # Evaluate RandomForest
    y_pred_rf = rf.predict(X_test)
    print("\n=== RandomForest Results ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_rf))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred_rf))
    
    # 2. IsolationForest (Unsupervised)
    print("\nTraining IsolationForest...")
    iso = IsolationForest(contamination=0.1, random_state=42)
    iso.fit(X_train_scaled)
    
    # Evaluate IsolationForest
    y_pred_iso = iso.predict(X_test_scaled)
    y_pred_iso_binary = (y_pred_iso == -1).astype(int)  # Convert to binary
    
    print("\n=== IsolationForest Results ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred_iso_binary):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_iso_binary))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred_iso_binary))
    
    # Save models
    joblib.dump(rf, "rf_model_simple.joblib")
    joblib.dump(iso, "iso_model_simple.joblib")
    joblib.dump(scaler, "scaler_simple.joblib")
    
    print("\nModels saved:")
    print("  - rf_model_simple.joblib")
    print("  - iso_model_simple.joblib") 
    print("  - scaler_simple.joblib")
    
    return rf, iso, scaler

def main():
    """Main training pipeline"""
    print("=== CAN Bus Attack Detection Model Training ===\n")
    
    # Load data
    data = load_can_data()
    print(f"\nTotal data shape: {data.shape}")
    print(f"Label distribution:\n{data['label'].value_counts()}")
    
    # Extract features
    X = extract_features(data)
    y = data['label'].values
    
    # Train models
    rf, iso, scaler = train_models(X, y)
    
    print("\n=== Training Complete ===")
    print("You can now use these models to detect CAN bus attacks!")

if __name__ == "__main__":
    main()
