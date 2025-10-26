#!/usr/bin/env python3
"""
Load + preprocess Car-Hacking style CSVs and train RF + IsolationForest baselines.
Place this script in the same folder as your CSVs (e.g. Dos_dataset.csv, Fuzzy_dataset.csv, gear_dataset.csv).
"""

import glob, os, re, math
from collections import Counter, deque
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib

# ---------- Helpers for parsing ----------
hex_re = re.compile(r'^[0-9a-fA-F]+$')
float_re = re.compile(r'^-?\d+\.\d+$')
int_re = re.compile(r'^-?\d+$')

def try_parse_token(token):
    """Try to parse a payload token.
    Returns (is_numeric, numeric_value, raw_byte_int_or_None, token_str)
    - numeric_value: float when token looks decimal (21.1)
    - raw_byte_int: int(0..255) when token looks like hex or decimal integer fitting in a byte
    """
    token = str(token).strip()
    if token == '':
        return (False, None, None, token)
    # remove common non-data suffixes/prefixes (like trailing commas)
    token = token.strip(',;')
    # Remove trailing R/T flags if accidentally joined
    if token in {'R','T'}:
        return (False, None, None, token)
    # If it contains a dot -> treat as float numeric (e.g., "21.1")
    if float_re.match(token):
        try:
            val = float(token)
            # also provide a rounded byte rep if inside 0-255
            b = int(round(val)) if 0 <= round(val) <= 255 else None
            return (True, val, b, token)
        except:
            return (False, None, None, token)
    # If pure integer decimal
    if int_re.match(token):
        try:
            v = int(token)
            # If small enough, treat as byte
            b = v if 0 <= v <= 255 else None
            return (True, float(v), b, token)
        except:
            pass
    # If looks like hex
    if hex_re.match(token):
        try:
            bi = int(token, 16)
            b = bi if 0 <= bi <= 255 else (bi & 0xFF)
            return (True, float(b), b, token)
        except:
            pass
    # Mixed or weird token: try strip non-hex and re-check
    cleaned = re.sub(r'[^0-9a-fA-F]', '', token)
    if len(cleaned) >= 1 and hex_re.match(cleaned):
        try:
            bi = int(cleaned, 16)
            b = bi if 0 <= bi <= 255 else (bi & 0xFF)
            return (True, float(b), b, token)
        except:
            pass
    return (False, None, None, token)

def payload_entropy(byte_list):
    if not byte_list:
        return 0.0
    cnt = Counter(byte_list)
    probs = [c/len(byte_list) for c in cnt.values()]
    return -sum(p * math.log2(p) for p in probs)

# ---------- Load all CSVs ----------
csv_files = sorted(glob.glob("*dataset*.csv")) + sorted(glob.glob("*.csv"))
# filter to likely dataset names (user folder might have many csvs) - prefer names with dataset
csv_files = [f for f in csv_files if os.path.basename(f).lower().find("dataset")!=-1] or csv_files

if not csv_files:
    raise SystemExit("No CSV files found in current folder. Place Dos_dataset.csv / Fuzzy_dataset.csv etc. here.")

print("Found CSV files:", csv_files)

frames = []
for fname in csv_files:
    print("Loading:", fname)
    file_frame_count = 0
    # Many Car-hacking CSVs are space separated or whitespace separated with no header.
    # We'll attempt both: try pandas read_csv with sep=None (python engine) then fallback to whitespace parsing.
    try:
        df = pd.read_csv(fname, sep=None, engine='python', header=None, comment='#', nrows=10)
        # If we got columns but no header, we'll detect there is no header and read raw lines
        # Better approach: parse file line-by-line to preserve tokens
        use_raw = True
    except Exception:
        use_raw = True

    # parse file line-by-line for robustness
    with open(fname, 'r', errors='ignore') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            # some files have header lines at top; skip if non-data
            # data lines usually start with a numeric timestamp
            # Try comma separation first (CSV format), then fallback to whitespace
            if ',' in line:
                parts = line.split(',')
            else:
                parts = re.split(r'\s+', line)
            if len(parts) < 3:
                continue
            # try parse first token as float (timestamp)
            try:
                ts = float(parts[0])
            except:
                # maybe header - skip
                continue
            # next token usually CAN ID (hex)
            can_id_token = parts[1]
            # next is DLC
            dlc_token = parts[2] if len(parts) > 2 else ''
            # the rest until trailing R/T is payload tokens
            # find trailing R/T token position if present
            trailing = None
            if parts[-1] in ('R','T'):
                trailing = parts[-1]
                payload_tokens = parts[3:-1]
            else:
                payload_tokens = parts[3:]
            # parse can_id hex -> int (if possible)
            try:
                can_id_int = int(re.sub(r'[^0-9a-fA-F]','', can_id_token), 16)
            except:
                # fallback if contains non-hex, strip non-hex and parse
                try:
                    cleaned = re.sub(r'[^0-9a-fA-F]','', can_id_token)
                    can_id_int = int(cleaned, 16) if cleaned else -1
                except:
                    can_id_int = -1
            # parse dlc as int if possible, else length of payload
            try:
                dlc = int(dlc_token)
            except:
                dlc = len(payload_tokens)
            # parse each payload token
            bytes_list = []
            numeric_vals = []
            raw_tokens = []
            for t in payload_tokens:
                isnum, numval, byteval, raw = try_parse_token(t)
                raw_tokens.append(raw)
                if byteval is not None:
                    bytes_list.append(int(byteval))
                if isnum and numval is not None:
                    numeric_vals.append(float(numval))
            frames.append({
                'src_file': os.path.basename(fname),
                'timestamp': ts,
                'can_id_hex': can_id_token,
                'can_id': can_id_int,
                'dlc': dlc,
                'raw_payload_tokens': ' '.join(raw_tokens),
                'payload_bytes': bytes_list,
                'payload_numeric_values': numeric_vals
            })
            file_frame_count += 1
    
    print(f"  Parsed {file_frame_count} frames from {fname}")

# build DataFrame
df_all = pd.DataFrame(frames)
print("Parsed frames:", len(df_all))

# ---------- Feature extraction ----------
# Basic payload features
# The payload_bytes column is already created during parsing, so we can use it directly
if 'payload_bytes' in df_all.columns:
    df_all['payload_len'] = df_all['payload_bytes'].apply(len)
    df_all['payload_entropy'] = df_all['payload_bytes'].apply(payload_entropy)
else:
    print("Warning: No payload_bytes column found, skipping payload feature generation.")
    df_all['payload_len'] = 0
    df_all['payload_entropy'] = 0.0
# numeric summary if numeric values were parsed
df_all['num_mean'] = df_all['payload_numeric_values'].apply(lambda v: float(np.mean(v)) if v else 0.0)
df_all['num_std'] = df_all['payload_numeric_values'].apply(lambda v: float(np.std(v)) if v else 0.0)

# byte-level features: first 8 bytes (or -1)
for i in range(8):
    df_all[f'byte_{i}'] = df_all['payload_bytes'].apply(lambda b, i=i: b[i] if i < len(b) else -1)

# sort by timestamp and compute inter-arrival time
df_all = df_all.sort_values('timestamp').reset_index(drop=True)
df_all['iat'] = df_all['timestamp'].diff().fillna(0.0)

# rolling/window count: number of messages in last 1 second
window_s = 1.0
dq = deque()
counts = []
# We'll count total messages in last 1s; you can also count per CAN ID if needed
for idx, row in df_all.iterrows():
    t = row['timestamp']
    dq.append(t)
    while dq and (t - dq[0]) > window_s:
        dq.popleft()
    counts.append(len(dq))
df_all['cnt_last_1s'] = counts

# label mapping:
# If dataset contains separate files for attack traces, mark those as label=1, else try to infer label column
def infer_label(row):
    # If original filename contains 'dos' or 'fuzzy' or 'gear', mark as attack (simple heuristic)
    name = row['src_file'].lower()
    if any(k in name for k in ['dos','fuzzy','gear','attack']):
        return 1
    # fallback: if there's a 'Class' or 'Label' column present in original parse, use it (not implemented above)
    return 0

df_all['label'] = df_all.apply(infer_label, axis=1)

# select feature columns
feature_cols = ['can_id','dlc','payload_len','payload_entropy','num_mean','num_std','iat','cnt_last_1s'] + [f'byte_{i}' for i in range(8)]
# fill NaNs
X_df = df_all[feature_cols].fillna(-1)

# Save processed CSV
proc_out = "processed_can_dataset.csv"
df_all.to_csv(proc_out, index=False)
print("Saved processed dataset to", proc_out)

# ---------- Train simple baselines ----------
# make sure labels have both classes
y = df_all['label'].values
if len(set(y)) < 2:
    print("Warning: labels are not mixed (only one class). The heuristic labeled based on filename; check files or provide explicit labels.")
else:
    X = X_df.values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # RandomForest supervised baseline
    rf = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)
    print("Training RandomForest...")
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    print("\nRandomForest classification report:")
    print(classification_report(y_test, y_pred, digits=4))
    print("Confusion matrix:\n", classification_matrix := confusion_matrix(y_test, y_pred))
    print("Accuracy:", accuracy_score(y_test, y_pred))

    joblib.dump(rf, "rf_model.joblib")
    joblib.dump(scaler, "scaler.joblib")
    print("Saved rf_model.joblib and scaler.joblib")

    # IsolationForest unsupervised baseline -- train on X_train_s
    iso = IsolationForest(n_estimators=150, contamination=0.12, random_state=42)
    iso.fit(X_train_s)
    iso_pred = iso.predict(X_test_s)
    iso_bin = (iso_pred == -1).astype(int)
    print("\nIsolationForest (mapped) classification report:")
    print(classification_report(y_test, iso_bin, digits=4))
    print("Confusion matrix:\n", confusion_matrix(y_test, iso_bin))
    joblib.dump(iso, "iso_model.joblib")
    print("Saved iso_model.joblib")

print("Done. Example rows:")
print(df_all.head(10).to_string(index=False))
