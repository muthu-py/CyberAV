#!/usr/bin/env python3
"""
Test script for CAN bus attack detection models
Tests both the simple model and quick model with custom inputs
"""

import pandas as pd
import numpy as np
import joblib
import os

def load_models():
    """Load both trained models (silent)."""
    models = {}
    if os.path.exists("models_approach_2/rf_model_simple.joblib"):
        models['rf_simple'] = joblib.load("models_approach_2/rf_model_simple.joblib")
    if os.path.exists("models_approach_2/scaler_simple.joblib"):
        models['scaler_simple'] = joblib.load("models_approach_2/scaler_simple.joblib")
    if os.path.exists("models_approach_2/iso_model_simple.joblib"):
        models['iso_simple'] = joblib.load("models_approach_2/iso_model_simple.joblib")
    if os.path.exists("models_approach_2/quick_can_model.joblib"):
        models['quick'] = joblib.load("models_approach_2/quick_can_model.joblib")
    return models

def hex_to_numeric(val):
    """Convert hex string to numeric value"""
    try:
        clean_val = str(val).strip().replace(' ', '')
        if clean_val and all(c in '0123456789abcdefABCDEF' for c in clean_val):
            return int(clean_val, 16)
        else:
            return 0
    except:
        return 0

def prepare_quick_model_input(can_data):
    """Prepare input for quick model (first 8 columns as features)"""
    # Convert hex strings to numeric
    features = []
    for i in range(8):
        if i < len(can_data):
            features.append(hex_to_numeric(can_data[i]))
        else:
            features.append(0)
    
    return np.array(features).reshape(1, -1)

def prepare_simple_model_input(can_data):
    """Prepare input for simple model (more comprehensive features)"""
    features = {}
    
    # Timestamp (if provided)
    if len(can_data) > 0:
        try:
            features['timestamp'] = float(can_data[0])
        except:
            features['timestamp'] = 0.0
    else:
        features['timestamp'] = 0.0
    
    # CAN ID
    if len(can_data) > 1:
        can_id_hex = str(can_data[1]).replace(' ', '')
        features['can_id'] = hex_to_numeric(can_id_hex)
    else:
        features['can_id'] = 0
    
    # DLC
    if len(can_data) > 2:
        try:
            features['dlc'] = int(can_data[2])
        except:
            features['dlc'] = 0
    else:
        features['dlc'] = 0
    
    # Payload features (columns 3-10)
    payload_values = []
    for i in range(3, min(11, len(can_data))):
        payload_values.append(hex_to_numeric(can_data[i]))
    
    # Pad with zeros if needed
    while len(payload_values) < 8:
        payload_values.append(0)
    
    # Statistical features
    features['payload_mean'] = np.mean(payload_values)
    features['payload_std'] = np.std(payload_values)
    features['payload_sum'] = np.sum(payload_values)
    features['payload_max'] = np.max(payload_values)
    features['payload_min'] = np.min(payload_values)
    
    # Individual byte features
    for i in range(8):
        features[f'byte_{i}'] = payload_values[i] if i < len(payload_values) else 0
    
    # Convert to array in the expected order (18 features total)
    feature_order = [
        'can_id', 'dlc', 'payload_len', 'payload_entropy', 'num_mean', 'num_std', 
        'iat', 'cnt_last_1s', 'byte_0', 'byte_1', 'byte_2', 'byte_3', 
        'byte_4', 'byte_5', 'byte_6', 'byte_7', 'timestamp', 'payload_mean'
    ]
    
    # Add missing features
    features['payload_len'] = len(payload_values)
    features['payload_entropy'] = 0.0  # Simplified entropy calculation
    features['num_mean'] = features['payload_mean']
    features['num_std'] = features['payload_std']
    features['iat'] = 0.0  # Inter-arrival time (simplified)
    features['cnt_last_1s'] = 1.0  # Message count in last 1s (simplified)
    
    feature_array = np.array([features.get(f, 0) for f in feature_order]).reshape(1, -1)
    return feature_array

def test_custom_inputs():
    """Test models with two fixed CAN bus inputs and concise output."""
    models = load_models()
    if not models:
        print("No models found! Please train models first.")
        return

    # Test Case 1: Normal-like message
    normal_input = [
        "1478191030.045114", "0316", "8",
        "05", "22", "68", "09", "22", "20", "00", "75", "R"
    ]
    # Test Case 2: DoS-like message
    attack_input = [
        "1478198376.389427", "0316", "8",
        "05", "21", "68", "09", "21", "21", "00", "6f", "R"
    ]

    for name, data in [("Normal", normal_input), ("Attack", attack_input)]:
        # Quick model
        if 'quick' in models:
            qi = prepare_quick_model_input(data)
            qpred = models['quick'].predict(qi)[0]
            print(f"Model=Quick, Input={data}, Output={'ATTACK' if qpred == 1 else 'NORMAL'}")
        # Simple RF
        if 'rf_simple' in models:
            si = prepare_simple_model_input(data)
            spred = models['rf_simple'].predict(si)[0]
            print(f"Model=SimpleRF, Input={data}, Output={'ATTACK' if spred == 1 else 'NORMAL'}")
        # Simple ISO
        if 'iso_simple' in models and 'scaler_simple' in models:
            si = prepare_simple_model_input(data)
            si_s = models['scaler_simple'].transform(si)
            ipred = models['iso_simple'].predict(si_s)[0]
            print(f"Model=SimpleISO, Input={data}, Output={'ATTACK' if ipred == -1 else 'NORMAL'}")

def batch_test():
    """Test models with multiple inputs at once (concise)."""
    models = load_models()
    if not models:
        print("No models found!")
        return

    # Test multiple inputs (no headings)
    test_inputs = [
        {
            "name": "Normal",
            "data": ["1478191030.045114", "0316", "8", "05", "22", "68", "09", "22", "20", "00", "75", "R"],
            "expected": "NORMAL"
        },
        {
            "name": "Attack_DoS", 
            "data": ["1478198376.389427", "0316", "8", "05", "21", "68", "09", "21", "21", "00", "6f", "R"],
            "expected": "ATTACK"
        },
        {
            "name": "Attack_Fuzzy",
            "data": ["1478195721.903877", "0545", "8", "d8", "00", "00", "8a", "00", "00", "00", "00", "R"],
            "expected": "ATTACK"
        },
        {
            "name": "Attack_Gear",
            "data": ["1478193190.056566", "0140", "8", "00", "00", "00", "00", "10", "29", "2a", "24", "R"],
            "expected": "ATTACK"
        }
    ]
    
    results = []
    
    for test_case in test_inputs:
        result = {"name": test_case['name'], "expected": test_case['expected']}
        
        # Test quick model
        if 'quick' in models:
            quick_input = prepare_quick_model_input(test_case['data'])
            quick_pred = models['quick'].predict(quick_input)[0]
            quick_result = 'ATTACK' if quick_pred == 1 else 'NORMAL'
            result['quick_pred'] = quick_result
            result['quick_correct'] = quick_result == test_case['expected']
            print(f"Model=Quick, Input={test_case['data']}, Output={quick_result}")
        
        # Test simple RF model
        if 'rf_simple' in models:
            simple_input = prepare_simple_model_input(test_case['data'])
            simple_pred = models['rf_simple'].predict(simple_input)[0]
            simple_result = 'ATTACK' if simple_pred == 1 else 'NORMAL'
            result['simple_rf_pred'] = simple_result
            result['simple_rf_correct'] = simple_result == test_case['expected']
            print(f"Model=SimpleRF, Input={test_case['data']}, Output={simple_result}")
        
        results.append(result)
    
    # Summary (accuracy only)
    if 'quick' in models:
        quick_accuracy = sum(1 for r in results if r.get('quick_correct', False)) / len(results)
        print(f"Accuracy(Quick)={quick_accuracy:.2%}")
    
    if 'rf_simple' in models:
        simple_accuracy = sum(1 for r in results if r.get('simple_rf_correct', False)) / len(results)
        print(f"Accuracy(SimpleRF)={simple_accuracy:.2%}")

def main():
    """Main testing function (concise output).""" 
    # Run tests (concise)
    test_custom_inputs()
    batch_test()

if __name__ == "__main__":
    main()
