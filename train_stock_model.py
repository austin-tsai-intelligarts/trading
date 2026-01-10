import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from stock_data_loader import download_data, StockDataset
from stock_model import StockProbabilityModel
import os
import subprocess
import matplotlib.pyplot as plt
import numpy as np
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        
        # Alpha balancing: alpha for class 1, (1-alpha) for class 0
        # targets is 0 or 1
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        
        focal_loss = alpha_t * (1-pt)**self.gamma * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        else:
            return focal_loss.sum()

def get_sp500_tickers():
    if not os.path.exists("symbols.txt"):
        print("symbols.txt not found. Generating...")
        # Check if gen script exists
        if os.path.exists("gen_sp500_symbols.py"):
            try:
                subprocess.run(["python3", "gen_sp500_symbols.py"], check=True)
            except Exception as e:
                print(f"Failed to generate symbols: {e}")
                return []
        else:
             print("gen_sp500_symbols.py missing.")
             return []
             
    if os.path.exists("symbols.txt"):
        with open("symbols.txt", "r") as f:
            tickers = [line.strip() for line in f if line.strip()]
        return tickers
    return []

def visualize_ar(model, batch_x, batch_y_map, batch_y_idx, batch_idx, epoch):
    if plt.get_backend() != 'agg':
        plt.switch_backend('agg')

def visualize_ar(model, batch_x, batch_y_map, batch_y_idx, batch_idx, epoch):
    if plt.get_backend() != 'agg':
        plt.switch_backend('agg')

    B = batch_x.size(0)
    if B == 0: return

    # 1. Select 3 Samples: High Vol, Low Vol, Random
    # Calculate Volatility (Std Dev of Center of Mass)
    bins = torch.arange(500, device=batch_x.device).float()
    row_sums = batch_y_map.sum(dim=2) + 1e-8
    weighted_sum = (batch_y_map * bins).sum(dim=2)
    centers = weighted_sum / row_sums # (B, 60)
    volatility = centers.std(dim=1) # (B,)
    
    idx_high = torch.argmax(volatility).item()
    idx_low = torch.argmin(volatility).item()
    
    # Pick random not high/low
    candidates = [i for i in range(B) if i != idx_high and i != idx_low]
    if not candidates: candidates = [idx_high] # Fallback if B < 3
    idx_rand = np.random.choice(candidates)
    
    indices = [idx_high, idx_low, idx_rand]
    labels = ["High Volatility", "Low Volatility", "Random"]
    
    # 2. Inference Loop for 3 samples
    model.eval()
    results = [] # (input_seq, target_map, pred_map, max_pred, energy_gt, energy_pred)
    
    with torch.no_grad():
        for idx in indices:
            src = batch_x[idx].unsqueeze(0) # (1, 60, 7)
            # BOS
            bos_vec = torch.zeros(1, 1, 501, device=batch_x.device)
            bos_vec[:, :, 500] = 1.0
            
            curr_seq = bos_vec
            pred_map_list = []
            
            for _ in range(60):
                logits = model(src, curr_seq)
                last_logits = logits[:, -1, :]
                probs = torch.sigmoid(last_logits[:, :500])
                pred_map_list.append(probs.cpu().numpy())
                
                # Feedback: Bernoulli Sampling
                next_input = torch.zeros(1, 1, 501, device=batch_x.device)
                next_input[:, :, :500] = torch.bernoulli(probs)
                curr_seq = torch.cat([curr_seq, next_input], dim=1)
                
            pred_map = np.concatenate(pred_map_list, axis=0) # (60, 500)
            target_map = batch_y_map[idx].detach().cpu().numpy()
            input_seq = batch_x[idx, :, 0].detach().cpu().numpy()
            
            # Stats
            max_pred = pred_map.max()
            avg_energy_pred = pred_map.sum(axis=1).mean()
            avg_energy_gt = target_map.sum(axis=1).mean()
            
            results.append((input_seq, target_map, pred_map, max_pred, avg_energy_gt, avg_energy_pred))
            
    model.train()
    
    # 3. Plotting (3 Samples x 2 Rows: GT/Pred) OR 3 Columns x 2 Rows
    # Let's do 2 Rows x 3 Columns (Cols=Samples, Rows=GT/Pred)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharex=True, sharey=True)
    # Plotting
    
    future_len = 60
    min_price, max_price = 0.5, 2.0
    
    for i, (input_seq, target_map, pred_map, max_pred, en_gt, en_pred) in enumerate(results):
        lbl = labels[i]
        
        # Rescale Input for Visualization: (val / 10.0) + 1.0 -> absolute ratio
        vis_input_seq = (input_seq / 10.0) + 1.0
        
        input_len = len(input_seq)
        t_input = np.arange(-input_len, 0)
        
        # Row 0: Ground Truth
        ax_gt = axes[0, i]
        ax_gt.set_title(f"{lbl} | GT (Energy: {en_gt:.1f})")
        ax_gt.plot(t_input, vis_input_seq, color='cyan', linewidth=1.5, alpha=0.7)
        ax_gt.imshow(target_map.T, aspect='auto', origin='lower',
                   extent=[0, future_len, min_price, max_price], cmap='viridis', vmin=0, vmax=1)
        ax_gt.axvline(0, color='white', linestyle='--')
        
        # Row 1: Prediction
        ax_pred = axes[1, i]
        ax_pred.set_title(f"Pred (Max: {max_pred:.2f} | Energy: {en_pred:.1f})")
        ax_pred.plot(t_input, vis_input_seq, color='cyan', linewidth=1.5, alpha=0.7)
        ax_pred.imshow(pred_map.T, aspect='auto', origin='lower',
                   extent=[0, future_len, min_price, max_price], cmap='viridis', vmin=0, vmax=1)
        ax_pred.axvline(0, color='white', linestyle='--')
        
    axes[0, 0].set_ylabel("Price")
    axes[1, 0].set_ylabel("Price")
    axes[0, 0].set_ylim(0.92, 1.05) 
    
    
    plt.tight_layout()
    plt.savefig("current_training_heatmap.png")
    plt.close(fig)
    
    # Debug Input Diversity
    input_diff_1_2 = np.linalg.norm(results[0][0] - results[1][0])
    input_diff_2_3 = np.linalg.norm(results[1][0] - results[2][0])
    
    print(f"  Saved Triple Vis (High/Low/Rand). Max Preds: {[r[3] for r in results]}")
    print(f"  Input Diffs (Norm): H-L={input_diff_1_2:.4f}, L-R={input_diff_2_3:.4f}")

def train():
    # 1. Config
    BATCH_SIZE = 64 # Increased batch size for larger data
    EPOCHS = 10 # Just 1 epoch for quick verification
    LEARNING_RATE = 0.0005 # Stable LR
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {DEVICE}")
    
    # 2. Data
    print("Fetching S&P 500 List...")
    tickers = get_sp500_tickers()
    if not tickers:
        print("Fallback to manual list.")
        tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "NVDA"] # Fallback
    else:
        print(f"Found {len(tickers)} tickers.")

    
    print("Downloading data (Full History)...")
    # Using start_date=None to trigger period="max" in updated loader
    # Force download=False (default) to use cache if we have it, 
    # but for "Full History" we might want to ensure we aren't using the old short cache.
    # However, since we just added logic to handle cache, let's assume if it's there it's what we want 
    # OR we can clear cache manually. 
    # For now, I will NOT force download to save time if run repeatedly, but since previous cache was short, 
    # I recommend the user deletes 'data_cache' or I pass force_download=True once.
    # I'll pass start_date=None.
    
    data_frames = download_data(tickers, start_date=None)
    
    print("Creating dataset...")
    full_dataset = StockDataset(data_frames)
    
    if len(full_dataset) == 0:
        print("Error: Dataset is empty.")
        return

    # Split Train/Val
    train_size = int(0.9 * len(full_dataset)) # 90/10 split for massive data
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    # Use num_workers? subset?
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
    
    # 3. Model
    # num_bins=500 (Data bins). Model adds 1 for BOS internally -> 501 input dims.
    # SCALE UP: d_model=512, nhead=8, num_layers=6
    model = StockProbabilityModel(
        input_dim=7, 
        d_model=128, 
        nhead=4, 
        num_layers=2, 
        num_bins=500
    ).to(DEVICE)
    if os.path.exists("best_stock_model.pth"):
         print("Loading existing model...")
         try:
            model.load_state_dict(torch.load("best_stock_model.pth", map_location=DEVICE))
         except:
            print("Failed to load existing model, starting fresh.")

    # AR: Classification (CrossEntropy)
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Validation metrics
    best_val_loss = float('inf')
    
    # AR: Multi-Label (BCEWithLogitsLoss)
    criterion = nn.BCEWithLogitsLoss()
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Validation metrics
    best_val_loss = float('inf')
    
    # --- FULL TRAINING LOOP (SIGMOID) ---
    print("!!! STARTING FULL DATASET TRAINING (SIGMOID) - FUNCTIONAL SMALL MODEL !!!")
    print(f"Model Config: d_model={128}, nhead={4}, layers={2}")
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        batch_count = 0
        correct_train = 0
        total_train = 0
        
        for batch_x, batch_y_map, batch_y_idx in train_loader:
             batch_x = batch_x.to(DEVICE)
             batch_y_map = batch_y_map.to(DEVICE)
             batch_y_idx = batch_y_idx.to(DEVICE)
             
             
             # Sigmoid Targets: Raw Binary
             target_probs = batch_y_map
             
             # Teacher Forcing Input (Dense Sigmoid)
             B, T, _ = batch_y_map.shape
             bos_vec = torch.zeros(B, 1, 501, device=DEVICE)
             bos_vec[:, :, 500] = 1.0 # BOS flag
             
             probs_pad = F.pad(target_probs, (0, 1), "constant", 0)
             tgt_input = torch.cat([bos_vec, probs_pad[:, :-1, :]], dim=1) # (B, 60, 501)
             
             # MODE COLLAPSE FIX: TARGET MASKING (Force Encoder Attention)
             if model.training:
                 # Randomly mask 30% of time steps (vectors) to Zero (except BOS at index 0)
                 # mask: (B, 60, 1) -> 1=Keep, 0=Mask
                 # BOS (t=0) is always kept because noise_mask[:, 1:, :] handles t=1..59
                 mask = (torch.rand(B, 59, 1, device=DEVICE) > 0.3).float() # Keep 70%
                 tgt_input[:, 1:, :] = tgt_input[:, 1:, :] * mask
             
             optimizer.zero_grad()
             # Forward
             logits = model(batch_x, tgt_input) # (B, 60, 501)
             
             # Loss (Flatten)
             logits_500 = logits[:, :, :500]
             loss = criterion(logits_500, target_probs)
             
             loss.backward()
             optimizer.step()
             
             train_loss += loss.item() * batch_x.size(0)
             
             # Stats (Positive Prob)
             with torch.no_grad():
                 preds_prob = torch.sigmoid(logits_500)
                 mean_pos_prob = preds_prob[target_probs==1].mean().item()
             
             total_train += B * T
             
             batch_count += 1
             if batch_count % 1000 == 0:
                 print(f"Epoch {epoch+1} | Batch {batch_count}/{len(train_loader)} | Loss: {loss.item():.4f} | Pos Prob: {mean_pos_prob:.4f}")
                 
                 visualize_ar(model, batch_x, batch_y_map, batch_y_idx, batch_count, epoch)
             
        train_loss /= len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch_x, batch_y_map, batch_y_idx in val_loader:
                batch_x = batch_x.to(DEVICE)
                batch_y_map = batch_y_map.to(DEVICE)
                batch_y_idx = batch_y_idx.to(DEVICE)
                
                target_probs = batch_y_map
                
                B, T, _ = batch_y_map.shape
                bos_vec = torch.zeros(B, 1, 501, device=DEVICE)
                bos_vec[:, :, 500] = 1.0
                probs_pad = F.pad(target_probs, (0, 1), "constant", 0)
                tgt_input = torch.cat([bos_vec, probs_pad[:, :-1, :]], dim=1)
                
                logits = model(batch_x, tgt_input)
                
                logits_500 = logits[:, :, :500]
                loss = criterion(logits_500, target_probs)
                
                val_loss += loss.item() * batch_x.size(0)
                
        val_loss /= len(val_loader.dataset)
        
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_stock_model.pth")
            print("  Values improved, model saved.")
            
    print("Training Complete.")

if __name__ == "__main__":
    train()
