import os
import json
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, f_classif

PROCESSED_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "processed")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

class NoiseAwareFeatureFilter:
    """
    Novelty 2: Noise-Aware Feature Attention & Filtering Layer.
    Calculates feature signal-to-noise ratio (SNR) using mutual information 
    and variance analysis, softly attenuating noisy/overlapping features.
    """
    def __init__(self, alpha=0.15, threshold=0.01):
        self.alpha = alpha
        self.threshold = threshold
        self.feature_weights = None

    def fit(self, X, y):
        print("[+] Fitting Noise-Aware Attention Layer on feature space...", flush=True)
        n_samples, n_features = X.shape

        # Subsample for efficient mutual info estimation on large dataset
        sub_idx = np.random.choice(n_samples, size=min(n_samples, 20000), replace=False)
        X_sub, y_sub = X[sub_idx], y[sub_idx]

        # 1. Compute Mutual Information Saliency
        mi = mutual_info_classif(X_sub, y_sub, random_state=42)
        
        # 2. Compute ANOVA F-value (Variance across classes vs within classes)
        f_scores, _ = f_classif(X_sub, y_sub)
        f_scores = np.nan_to_num(f_scores, nan=0.0)
        
        # Normalize scores
        mi_norm = (mi - mi.min()) / (mi.max() - mi.min() + 1e-8)
        f_norm = (f_scores - f_scores.min()) / (f_scores.max() - f_scores.min() + 1e-8)

        # Composite Signal-to-Noise Ratio (SNR) weight vector
        snr = 0.6 * mi_norm + 0.4 * f_norm
        
        # Soft attention weighting: w = sigmoid(scaled SNR) + base threshold
        weights = 1.0 / (1.0 + np.exp(-10.0 * (snr - 0.2)))
        # Soft floor to avoid zeroing out completely
        weights = np.clip(weights, self.threshold, 1.0)
        self.feature_weights = weights

        print(f"    - Mean Feature Attenuation Weight: {np.mean(weights):.4f}", flush=True)
        print(f"    - Attenuated/Down-weighted Features: {np.sum(weights < 0.2)} features", flush=True)
        print(f"    - High-Signal Salient Features:     {np.sum(weights >= 0.8)} features", flush=True)
        return self

    def transform(self, X):
        return X * self.feature_weights

    def fit_transform(self, X, y):
        self.fit(X, y)
        return self.transform(X)

