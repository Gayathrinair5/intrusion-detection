import os
import sys
import ssl
import urllib.request
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")
os.makedirs(DATA_DIR, exist_ok=True)

URLS = {
    "UNSW_NB15_training-set.csv": "https://huggingface.co/datasets/Mouwiya/UNSW-NB15/resolve/main/UNSW_NB15_training-set.csv",
    "UNSW_NB15_testing-set.csv": "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/UNSW_NB15_testing-set.csv"
}

def download_file(url, output_path):
    print(f"\n[*] Starting download for: {os.path.basename(output_path)}", flush=True)
    temp_path = output_path + ".tmp"
    
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    )
    
    with urllib.request.urlopen(req, context=ctx) as response:
        total_size = int(response.info().get("Content-Length", 0))
        downloaded = 0
        chunk_size = 128 * 1024  # 128 KB
        
        with open(temp_path, "wb") as f:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    percent = (downloaded / total_size) * 100
                    print(f"\r    -> Progress: {downloaded / (1024*1024):.1f} MB / {total_size / (1024*1024):.1f} MB ({percent:.1f}%)", end="", flush=True)
                else:
                    print(f"\r    -> Downloaded: {downloaded / (1024*1024):.1f} MB", end="", flush=True)

    if os.path.exists(output_path):
        os.remove(output_path)
    os.rename(temp_path, output_path)
    print(f"\n[+] Successfully saved {os.path.basename(output_path)} ({os.path.getsize(output_path)/(1024*1024):.2f} MB)", flush=True)

def verify_datasets():
    print("\n" + "="*60, flush=True)
    print("[*] Dataset Verification & Imbalance Analysis", flush=True)
    print("="*60, flush=True)
    
    for filename in URLS.keys():
        filepath = os.path.join(DATA_DIR, filename)
        if not os.path.exists(filepath):
            print(f"[!] Warning: {filename} does not exist yet.", flush=True)
            continue
        
        file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
        df = pd.read_csv(filepath)
        print(f"\nDataset File: {filename}", flush=True)
        print(f"  * Total Records (Rows): {len(df):,}", flush=True)
        print(f"  * Total Features (Columns): {df.shape[1]}", flush=True)
        print(f"  * File Size: {file_size_mb:.2f} MB", flush=True)
        
        if "attack_cat" in df.columns:
            print("\n  [Class Distribution - The Core Imbalance Problem]:", flush=True)
            val_counts = df["attack_cat"].value_counts()
            for cat, cnt in val_counts.items():
                pct = (cnt / len(df)) * 100
                print(f"    - {cat:<18}: {cnt:>7,} ({pct:6.2f}%)", flush=True)

if __name__ == "__main__":
    for filename, url in URLS.items():
        destination = os.path.join(DATA_DIR, filename)
        if os.path.exists(destination) and os.path.getsize(destination) > 10 * 1024 * 1024:
            print(f"[+] {filename} already exists and is complete ({os.path.getsize(destination)/(1024*1024):.2f} MB).", flush=True)
        else:
            download_file(url, destination)
            
    verify_datasets()
