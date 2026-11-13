import os
import json
import time
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score

PROCESSED_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "processed")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def run_baselines():
    print("=" * 70)
    print("[*] Stage 2: Baseline Model Training on Raw Imbalanced Dataset")
    print("=" * 70)

    # 1. Load preprocessed data
    print("[+] Loading preprocessed feature matrices...")
    train_data = np.load(os.path.join(PROCESSED_DIR, "train_data.npz"))
    test_data = np.load(os.path.join(PROCESSED_DIR, "test_data.npz"))

    X_train, y_train = train_data["X"], train_data["y"]
    X_test, y_test = test_data["X"], test_data["y"]

    with open(os.path.join(PROCESSED_DIR, "metadata.json"), "r") as f:
        meta = json.load(f)
    
    class_mapping = meta["class_mapping"]
    class_names = [class_mapping[str(i)] for i in range(len(class_mapping))]

    print(f"    - Training Shape: {X_train.shape} (10 classes)")
    print(f"    - Testing Shape:  {X_test.shape}")

    models = {
        "DecisionTree": DecisionTreeClassifier(random_state=42),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=100, n_jobs=-1, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    }

    results = {}
    summary_rows = []

    for name, model in models.items():
        print(f"\n[+] Training {name} Classifier...")
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0
        print(f"    - Fitted in {train_time:.2f} seconds.")

        print(f"    - Evaluating on 82,332 test samples...")
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        report = classification_report(
            y_test, y_pred,
            target_names=class_names,
            output_dict=True,
            zero_division=0
        )

        results[name] = report
        print(f"    - Accuracy:    {acc * 100:.2f}%")
        print(f"    - Macro F1:    {macro_f1 * 100:.2f}%")
        print(f"    - Weighted F1: {weighted_f1 * 100:.2f}%")

        # Extract per-class F1 for summary table
        for c_idx, c_name in enumerate(class_names):
            metrics = report[c_name]
            summary_rows.append({
                "Model": name,
                "Class_ID": c_idx,
                "Attack_Class": c_name,
                "Precision": round(metrics["precision"], 4),
                "Recall": round(metrics["recall"], 4),
                "F1_Score": round(metrics["f1-score"], 4),
                "Support": int(metrics["support"])
            })

    # Save detailed CSV
    df_results = pd.DataFrame(summary_rows)
    csv_path = os.path.join(RESULTS_DIR, "baseline_results.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"\n[✓] Baseline metrics saved to: {csv_path}")

    # Print comparative F1 table across all models
    pivot_f1 = df_results.pivot(index="Attack_Class", columns="Model", values="F1_Score")
    print("\n" + "=" * 70)
    print("[*] F1-Score Comparison Across Classes (Notice Rare Class Failure):")
    print("=" * 70)
    print(pivot_f1.to_string())
    print("=" * 70)

if __name__ == "__main__":
    run_baselines()

