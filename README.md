# CAN Bus Attack Detection System

A machine learning-based system for detecting cyber attacks on automotive CAN (Controller Area Network) buses using multiple approaches and models.

## 📁 Project Structure

```
Car-Hacking-Dataset/
├── Attack_data/                    # Attack datasets
│   ├── DoS_dataset.csv            # Denial of Service attacks
│   ├── Fuzzy_dataset.csv          # Random data injection attacks
│   ├── gear_dataset.csv           # Gear manipulation attacks
│   └── RPM_dataset.csv            # RPM spoofing attacks
├── normal_run_data/               # Normal CAN traffic
│   └── normal_run_data.txt
├── models_approach_2/            # Trained models directory
│   ├── rf_model_simple.joblib    # RandomForest model
│   ├── iso_model_simple.joblib   # IsolationForest model
│   ├── scaler_simple.joblib      # Feature scaler
│   └── quick_can_model.joblib    # Quick RandomForest model
├── simple_train.py               # Comprehensive training script
├── quick_train.py                # Fast training script
├── test_models.py                # Model testing script
└── README.md                     # This file
```

## 🚀 Quick Start

### 1. Train Models

**Comprehensive Approach (Recommended):**
```bash
python simple_train.py
```
- Trains 2 models: RandomForest + IsolationForest
- Uses 18 comprehensive features
- Processes 100k samples per dataset
- Saves models to root directory

**Quick Approach:**
```bash
python quick_train.py
```
- Trains 1 RandomForest model
- Uses 8 simple features
- Processes 50k samples per dataset
- Faster training and inference

### 2. Test Models
```bash
python test_models.py
```
- Tests all available models
- Uses predefined test cases
- Shows accuracy metrics

## 🔧 Model Comparison

| Model | Features | Trees | Purpose | Best For |
|-------|----------|-------|---------|----------|
| **Simple RF** | 18 rich features | 100 | Supervised classification | Known attack patterns |
| **Quick RF** | 8 simple features | 50 | Supervised classification | Fast prototyping |
| **Simple ISO** | 18 scaled features | 100 | Unsupervised anomaly detection | Unknown attacks |

### Feature Engineering

**Simple Model Features (18):**
- Timestamp & timestamp differences
- CAN ID (hex to numeric conversion)
- DLC (Data Length Code)
- Payload statistics (mean, std, sum, max, min)
- Individual byte values (8 bytes)
- Additional derived features

**Quick Model Features (8):**
- Raw payload bytes (first 8 columns)
- Hex to numeric conversion only

## 📊 Dataset Information

### Attack Types
- **DoS (Denial of Service)**: Flooding attacks
- **Fuzzy**: Random data injection
- **Gear**: Gear manipulation attacks
- **RPM**: Engine RPM spoofing

### Data Format
Each CAN message contains:
- Timestamp
- CAN ID (hex)
- DLC (Data Length Code)
- Payload bytes (8 bytes max)
- Direction flag

### Labeling
- `0`: Normal traffic
- `1`: Attack traffic (all attack types combined)

## 🎯 Key Concepts Discussed

### Security Considerations
- **False Positive Management**: Critical for automotive safety
- **Real-time Constraints**: Millisecond response requirements
- **Attack Sophistication**: From simple injection to AI-powered attacks
- **Temporal Patterns**: Timing-based attack detection

### Missing Concepts (Future Improvements)
1. **Multi-class Classification**: Separate attack types instead of binary
2. **Temporal Analysis**: Message frequency and timing patterns
3. **Online Learning**: Adapt to new attack patterns
4. **Adversarial Robustness**: Defense against evasion attacks
5. **Context Awareness**: Vehicle state and environmental factors

### Advanced Features to Consider
- Message frequency analysis
- CAN ID entropy calculation
- Payload entropy measurement
- Sequence pattern recognition
- Cross-validation for robust evaluation

## 🔍 Model Performance

### Training Characteristics
- **Simple RF**: Higher accuracy, slower training
- **Quick RF**: Lower accuracy, faster training
- **Simple ISO**: Can detect unknown attacks, requires scaling

### Evaluation Metrics
- Accuracy scores
- Classification reports
- Confusion matrices
- Feature importance analysis

## 🛠️ Technical Details

### Dependencies
```python
pandas
numpy
scikit-learn
joblib
```

### Model Parameters
- **RandomForest**: 100 estimators, max_depth=10
- **IsolationForest**: contamination=0.1
- **Train/Test Split**: 70/30 with stratification

### Data Processing
- Hex string to numeric conversion
- Missing value handling
- Feature scaling (for IsolationForest)
- Memory management (sampling large datasets)

## 🚨 Important Notes

### Path Consistency
- All scripts use `Attack_data/` prefix for attack datasets
- Models save to root directory (not subdirectories)
- Test script looks in `models_approach_2/` directory

### Limitations
- Binary classification (all attacks = 1)
- No temporal sequence analysis
- Limited to batch processing
- No real-time deployment considerations