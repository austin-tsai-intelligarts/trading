import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from stock_data_loader import download_data, StockDataset
from stock_model import StockProbabilityModel
import numpy as np

def inspect():
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {DEVICE}")

    # 1. Load Data
    print("Loading data...")
    # Use fallback tickers if symbols.txt fails/empty, or just reuse logic
    import os
    if os.path.exists("symbols.txt"):
        with open("symbols.txt", "r") as f:
            tickers = [line.strip() for line in f if line.strip()]
    else:
        tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "NVDA"]
    
    # Limit tickers to speed up loading if cache exists
    # tickers = tickers[:50] 
    
    data_frames = download_data(tickers, start_date=None)
    dataset = StockDataset(data_frames)
    
    if len(dataset) == 0:
        print("Dataset empty.")
        return

    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    
    # 2. Load Model
    model = StockProbabilityModel().to(DEVICE)
    if os.path.exists("best_stock_model.pth"):
        model.load_state_dict(torch.load("best_stock_model.pth", map_location=DEVICE))
        print("Model loaded.")
    else:
        print("No model found!")
        return

    model.eval()
    
    # 3. Evaluate
    sigmoid = nn.Sigmoid()
    
    all_pos_probs = []
    all_neg_probs = []
    
    print("Evaluating samples...")
    with torch.no_grad():
        for i, (bx, by) in enumerate(loader):
            bx = bx.to(DEVICE)
            by = by.to(DEVICE) # (B, 60, 100)
            
            logits = model(bx)
            probs = sigmoid(logits)
            
            # Mask for positives (target > 0.5? or just > 0? Target is prob map 0..1)
            # Let's treat target > 0.5 as "Hit"
            
            pos_mask = by > 0.1 # effectively non-zero
            neg_mask = by <= 0.1
            
            pos_probs = probs[pos_mask]
            neg_probs = probs[neg_mask]
            
            if pos_probs.numel() > 0:
                all_pos_probs.append(pos_probs.cpu().numpy())
            if neg_probs.numel() > 0:
                all_neg_probs.append(neg_probs.cpu().numpy())
            
            if i > 100: break # Check 100 batches
            
    if all_pos_probs:
        all_pos_probs = np.concatenate(all_pos_probs)
        print(f"Avg Prob on Positive Targets: {all_pos_probs.mean():.4f}")
        print(f"Median Prob on Positive Targets: {np.median(all_pos_probs):.4f}")
    
    if all_neg_probs:
        # Sample negs because there are too many
        all_neg_probs = np.concatenate(all_neg_probs)
        if len(all_neg_probs) > 1000000:
             all_neg_probs = np.random.choice(all_neg_probs, 1000000)
             
        print(f"Avg Prob on Negative Targets: {all_neg_probs.mean():.4f}")
        print(f"Median Prob on Negative Targets: {np.median(all_neg_probs):.4f}")

if __name__ == "__main__":
    inspect()
