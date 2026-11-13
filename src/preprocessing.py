import os
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

RAW_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

TRAIN_FILE = os.path.join(RAW_DIR, "UNSW_NB15_training-set.csv")
TEST_FILE = os.path.join(RAW_DIR, "UNSW_NB15_testing-set.csv")

def preprocess_unsw_nb15():
    print("=" * 60)
    print("[*] Stage 2: Data Preprocessing & Feature Engineering")
    print("=" * 60)

    # 1. Load raw datasets
    print("[+] Loading raw CSV files...")
    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)
    print(f"    - Raw Train: {train_df.shape[0]:,} rows, {train_df.shape[1]} cols")
    print(f"    - Raw Test:  {test_df.shape[0]:,} rows, {test_df.shape[1]} cols")

    # 2. Standardize attack_cat strings (handle spaces, typos, NaNs)
    for df in [train_df, test_df]:
        df['attack_cat'] = df['attack_cat'].astype(str).str.strip()
        df['attack_cat'] = df['attack_cat'].replace({'nan': 'Normal', 'Backdoors': 'Backdoor'})
        if 'id' in df.columns:
            df.drop(columns=['id'], inplace=True)

    # 3. Separate targets
    target_col = 'attack_cat'
    bin_target_col = 'label'

    y_train_str = train_df[target_col].values
    y_test_str = test_df[target_col].values

    y_train_bin = train_df[bin_target_col].values
    y_test_bin = test_df[bin_target_col].values

    # Feature matrices (exclude targets)
    drop_cols = [target_col, bin_target_col]
    X_train_df = train_df.drop(columns=drop_cols)
    X_test_df = test_df.drop(columns=drop_cols)

    # 4. Encode multi-class target labels
    label_encoder = LabelEncoder()
    # Ensure classes are sorted consistently
    unique_classes = sorted(list(set(y_train_str).union(set(y_test_str))))
    label_encoder.fit(unique_classes)

    y_train = label_encoder.transform(y_train_str)
    y_test = label_encoder.transform(y_test_str)

    class_names = list(label_encoder.classes_)
    class_mapping = {int(i): str(name) for i, name in enumerate(class_names)}
    print(f"\n[+] Identified {len(class_names)} unique attack categories:")
    for idx, name in class_mapping.items():
        cnt = (y_train == idx).sum()
        print(f"    Class {idx}: {name:<16} (Train count: {cnt:,})")

    # 5. Handle categorical features (proto, service, state)
    cat_cols = ['proto', 'service', 'state']
    num_cols = [c for c in X_train_df.columns if c not in cat_cols]

    print(f"\n[+] Processing {len(cat_cols)} categorical features & {len(num_cols)} numerical features...")
    
    # Safe categorical encoding
    for c in cat_cols:
        le = LabelEncoder()
        # Combine unique values from train and test to handle unseen values gracefully
        combined_vals = list(set(X_train_df[c].astype(str)).union(set(X_test_df[c].astype(str))))
        le.fit(combined_vals)
        X_train_df[c] = le.transform(X_train_df[c].astype(str))
        X_test_df[c] = le.transform(X_test_df[c].astype(str))

    # 6. Clean numerical values (replace infs/nans)
    X_train_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    X_test_df.replace([np.inf, -np.inf], np.nan, inplace=True)

    X_train_df.fillna(0, inplace=True)
    X_test_df.fillna(0, inplace=True)

    # 7. MinMax Scaling (0 to 1) fitted ONLY on train data (prevents data leakage)
    print("[+] Normalizing continuous features with MinMaxScaler [0, 1]...")
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train_df)
    X_test = scaler.transform(X_test_df)

    feature_names = list(X_train_df.columns)

    # 8. Save preprocessed artifacts
    train_npz = os.path.join(PROCESSED_DIR, "train_data.npz")
    test_npz = os.path.join(PROCESSED_DIR, "test_data.npz")
    meta_json = os.path.join(PROCESSED_DIR, "metadata.json")

    np.savez_compressed(
        train_npz,
        X=X_train.astype(np.float32),
        y=y_train.astype(np.int64),
        y_bin=y_train_bin.astype(np.int64)
    )

    np.savez_compressed(
        test_npz,
        X=X_test.astype(np.float32),
        y=y_test.astype(np.int64),
        y_bin=y_test_bin.astype(np.int64)
    )

    metadata = {
        "num_features": len(feature_names),
        "feature_names": feature_names,
        "num_classes": len(class_names),
        "class_mapping": class_mapping,
        "train_samples": int(X_train.shape[0]),
        "test_samples": int(X_test.shape[0])
    }

    with open(meta_json, "w") as f:
        json.dump(metadata, f, indent=4)

    print("\n" + "=" * 60)
    print(f"[✓] Preprocessing Complete!")
    print(f"    - Saved Train Matrix: {train_npz} ({os.path.getsize(train_npz)/(1024*1024):.2f} MB)")
    print(f"    - Saved Test Matrix:  {test_npz} ({os.path.getsize(test_npz)/(1024*1024):.2f} MB)")
    print(f"    - Saved Metadata:     {meta_json}")
    print("=" * 60)

if __name__ == "__main__":
    preprocess_unsw_nb15()

