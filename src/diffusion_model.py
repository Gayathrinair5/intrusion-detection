import os
import math
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Set seed for academic reproducibility
torch.manual_seed(42)
np.random.seed(42)

PROCESSED_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "processed")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =====================================================================
# 1. Sinusoidal Positional Embedding for Diffusion Timesteps
# =====================================================================
class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)

# =====================================================================
# 2. Residual Block with Conditional Modulation
# =====================================================================
class ResBlock(nn.Module):
    def __init__(self, hidden_dim, cond_dim, dropout=0.05):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.cond_proj = nn.Linear(cond_dim, hidden_dim)

    def forward(self, x, cond):
        h = self.fc1(self.act(self.norm1(x)))
        h = h + self.cond_proj(cond)
        h = self.fc2(self.drop(self.act(self.norm2(h))))
        return x + h

# =====================================================================
# 3. Conditional Tabular Diffusion Backbone (TabDDPM)
# =====================================================================
class TabDDPM(nn.Module):
    def __init__(self, num_features=42, num_classes=10, hidden_dim=192, time_dim=64, class_dim=64):
        super().__init__()
        self.num_features = num_features
        self.time_embed = nn.Sequential(
            SinusoidalEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU()
        )
        self.class_embed = nn.Embedding(num_classes, class_dim)
        cond_dim = time_dim + class_dim

        self.in_proj = nn.Linear(num_features, hidden_dim)
        self.block1 = ResBlock(hidden_dim, cond_dim)
        self.block2 = ResBlock(hidden_dim, cond_dim)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, num_features)

    def forward(self, x, t, c):
        t_emb = self.time_embed(t)
        c_emb = self.class_embed(c)
        cond = torch.cat([t_emb, c_emb], dim=-1)

        h = self.in_proj(x)
        h = self.block1(h, cond)
        h = self.block2(h, cond)
        h = self.out_norm(h)
        return self.out_proj(h)

# =====================================================================
# 4. Accelerated DDIM Engine (Song et al., ICLR 2021)
# =====================================================================
class DDIMEngine:
    def __init__(self, model, num_timesteps=200, beta_start=1e-4, beta_end=0.02, device=DEVICE):
        self.model = model.to(device)
        self.device = device
        self.T = num_timesteps
        
        # Linear beta schedule
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    def q_sample(self, x_0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_0)
        sqrt_alphas_t = self.sqrt_alphas_cumprod[t].unsqueeze(-1)
        sqrt_one_minus_alphas_t = self.sqrt_one_minus_alphas_cumprod[t].unsqueeze(-1)
        return sqrt_alphas_t * x_0 + sqrt_one_minus_alphas_t * noise

    def compute_loss(self, x_0, c):
        batch_size = x_0.shape[0]
        t = torch.randint(0, self.T, (batch_size,), device=self.device).long()
        noise = torch.randn_like(x_0)
        x_t = self.q_sample(x_0, t, noise)
        pred_noise = self.model(x_t, t, c)
        return nn.functional.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def ddim_sample(self, num_samples, class_id, ddim_steps=25, num_features=42):
        """Accelerated deterministic sampling trajectory in S steps."""
        self.model.eval()
        # Uniformly spaced timesteps [0, ..., T-1]
        times = torch.linspace(0, self.T - 1, steps=ddim_steps, device=self.device).long()
        times_list = times.tolist()

        x_t = torch.randn(num_samples, num_features, device=self.device)
        c = torch.full((num_samples,), class_id, device=self.device, dtype=torch.long)

        for i in reversed(range(len(times_list))):
            t_curr = times_list[i]
            t_prev = times_list[i - 1] if i > 0 else 0
            
            t_tensor = torch.full((num_samples,), t_curr, device=self.device, dtype=torch.long)
            pred_noise = self.model(x_t, t_tensor, c)

            alpha_curr = self.alphas_cumprod[t_curr]
            alpha_prev = self.alphas_cumprod[t_prev] if i > 0 else torch.tensor(1.0, device=self.device)

            # Predict x_0 from current noise estimate
            pred_x0 = (x_t - torch.sqrt(1.0 - alpha_curr) * pred_noise) / torch.sqrt(alpha_curr)
            pred_x0 = torch.clamp(pred_x0, 0.0, 1.0)

            # Direct DDIM deterministic leap to t_prev
            dir_xt = torch.sqrt(1.0 - alpha_prev) * pred_noise
            x_t = torch.sqrt(alpha_prev) * pred_x0 + dir_xt

        return torch.clamp(x_t, 0.0, 1.0)

# =====================================================================
# 5. Base Paper Benchmark Quality Metrics (RMSE, MAE, PRD)
# =====================================================================
def compute_generation_metrics(real_samples, synthetic_samples):
    h = np.mean(real_samples, axis=0)
    s = np.mean(synthetic_samples, axis=0)
    
    rmse = np.sqrt(np.mean((h - s) ** 2))
    mae = np.mean(np.abs(h - s))
    prd = (np.sqrt(np.sum((h - s) ** 2)) / np.sqrt(np.sum(h ** 2) + 1e-8)) * 100.0
    return float(prd), float(rmse), float(mae)

# =====================================================================
# 6. Main Pipeline
# =====================================================================
def run_fast_diffusion():
    print("=" * 70, flush=True)
    print(f"[*] Stage 3: Fast-Sampling Conditional Tabular Diffusion (DDIM) on {DEVICE}", flush=True)
    print("=" * 70, flush=True)

    # Load preprocessed training data
    train_data = np.load(os.path.join(PROCESSED_DIR, "train_data.npz"))
    X_train, y_train = train_data["X"], train_data["y"]
    
    with open(os.path.join(PROCESSED_DIR, "metadata.json"), "r") as f:
        meta = json.load(f)
    class_mapping = meta["class_mapping"]

    # Focus on the minority/failing classes
    # 0: Analysis, 1: Backdoor, 8: Shellcode, 9: Worms
    rare_targets = {
        0: 4000,  # Analysis: original 2,000 -> add 2,000
        1: 4000,  # Backdoor: original 1,746 -> add 2,254
        8: 4000,  # Shellcode: original 1,133 -> add 2,867
        9: 3500   # Worms: original 130 -> add 3,370 (+2,500% boost!)
    }

    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)

    model = TabDDPM(num_features=X_train.shape[1], num_classes=len(class_mapping), hidden_dim=192)
    engine = DDIMEngine(model, num_timesteps=200, device=DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)

    # Training loop
    num_epochs = 8
    print(f"[+] Training TabDDPM for {num_epochs} fast epochs...", flush=True)
    t0 = time.time()
    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_x, batch_c in train_loader:
            batch_x, batch_c = batch_x.to(DEVICE), batch_c.to(DEVICE)
            optimizer.zero_grad()
            loss = engine.compute_loss(batch_x, batch_c)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        print(f"    - Epoch {epoch}/{num_epochs} | MSE Diffusion Loss: {avg_loss:.5f}", flush=True)
    
    print(f"[✓] Training completed in {time.time() - t0:.2f} seconds.", flush=True)

    # Save model weights
    torch.save(model.state_dict(), os.path.join(RESULTS_DIR, "tabddpm_model.pt"))

    # Fast DDIM Sampling for rare classes
    synthetic_X_list = []
    synthetic_y_list = []
    quality_metrics = {}

    print("\n" + "=" * 70, flush=True)
    print("[*] Generating High-Fidelity Synthetic Samples with DDIM (25 Steps):", flush=True)
    print("=" * 70, flush=True)

    t_sample_start = time.time()
    for c_id, target_total in rare_targets.items():
        c_name = class_mapping[str(c_id)]
        current_count = int((y_train == c_id).sum())
        needed = max(0, target_total - current_count)

        if needed > 0:
            print(f"[+] Class {c_id} ({c_name:<12}): Original = {current_count:>5,} | Generating = {needed:>5,}...", flush=True)
            samples = engine.ddim_sample(needed, class_id=c_id, ddim_steps=25, num_features=X_train.shape[1])
            synth_class_X = samples.cpu().numpy()
            synth_class_y = np.full(needed, c_id, dtype=np.int64)

            synthetic_X_list.append(synth_class_X)
            synthetic_y_list.append(synth_class_y)

            # Compute fidelity metrics against real class data
            real_class_X = X_train[y_train == c_id]
            prd, rmse, mae = compute_generation_metrics(real_class_X, synth_class_X)
            quality_metrics[c_name] = {"PRD": prd, "RMSE": rmse, "MAE": mae}
            print(f"    -> Metric: PRD = {prd:.2f}% | RMSE = {rmse:.4f} | MAE = {mae:.4f}", flush=True)

    print(f"[✓] All synthetic samples generated in {time.time() - t_sample_start:.2f} seconds!", flush=True)

    # Combine original and synthetic
    all_synth_X = np.concatenate(synthetic_X_list, axis=0)
    all_synth_y = np.concatenate(synthetic_y_list, axis=0)

    X_train_augmented = np.concatenate([X_train, all_synth_X], axis=0)
    y_train_augmented = np.concatenate([y_train, all_synth_y], axis=0)

    # Save augmented dataset
    aug_path = os.path.join(PROCESSED_DIR, "train_diffusion_augmented.npz")
    np.savez_compressed(aug_path, X=X_train_augmented.astype(np.float32), y=y_train_augmented.astype(np.int64))
    
    # Save quality metrics
    metrics_path = os.path.join(RESULTS_DIR, "diffusion_quality_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(quality_metrics, f, indent=4)

    print("\n" + "=" * 70, flush=True)
    print(f"[✓] Stage 3 Complete! Dataset Balanced:", flush=True)
    print(f"    - Original Train Samples:  {len(y_train):,}", flush=True)
    print(f"    - Synthetic Samples Added: {len(all_synth_y):,}", flush=True)
    print(f"    - Total Augmented Samples: {len(y_train_augmented):,}", flush=True)
    print(f"    - Output: {aug_path}", flush=True)
    print("=" * 70, flush=True)

if __name__ == "__main__":
    run_fast_diffusion()
