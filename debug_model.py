import torch
import torch.nn as nn
import torch.optim as optim
from stock_model import StockProbabilityModel
from train_stock_model import FocalLoss
import torch.nn.functional as F
import numpy as np

def debug_overfit():
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {DEVICE}")
    
    
    # 2. Create Dummy Batch (Single Sample repeated)
    
    # 2. Create Dummy Batch (Single Sample repeated)
    # Batch size 4
    B, T, D = 4, 60, 7
    dummy_x = torch.randn(B, T, D).to(DEVICE)
    
    # Target: Thick Diagonal (Range)
    # Simulate a price range moving up
    dummy_y = torch.zeros(B, 60, 500).to(DEVICE)
    for t in range(60):
        # Center moves from 200 to 260
        center = 200 + t
        # Width 5 (center-2 to center+2)
        idx_start = max(0, center - 2)
        idx_end = min(499, center + 3)
        dummy_y[:, t, idx_start:idx_end] = 1.0
        
    print("Created dummy batch with THICK DIAGONAL target (Width 5).")
    
    # 3. Model & Loss
    # num_bins=501 for AR (500 data + 1 BOS)
    model = StockProbabilityModel(input_dim=7, d_model=256, num_bins=501).to(DEVICE)
    model.train()
    
    # Optimizer attached to correct model
    optimizer = optim.Adam(model.parameters(), lr=0.005) 
    
    criterion = FocalLoss(alpha=0.95, gamma=2.0)
    
    criterion = FocalLoss(alpha=0.95, gamma=2.0)
    
    print("\n--- Starting Overfit Test (100 Steps) ---")
    for step in range(100):
        optimizer.zero_grad()
        
        # Prepare Input (Teacher Forcing)
        # BOS Vector: (B, 1, 501)
        bos_vec = torch.zeros(B, 1, 501, device=DEVICE)
        bos_vec[:, :, 500] = 1.0
        
        # Pad Target: (B, 60, 500) -> (B, 60, 501)
        y_pad = F.pad(dummy_y, (0, 1), "constant", 0)
        
        # Input: [BOS, y0, ... y58]
        tgt_input = torch.cat([bos_vec, y_pad[:, :-1, :]], dim=1)
        
        logits = model(dummy_x, tgt_input)
        
        # Calculate Loss on first 500 dims
        loss = criterion(logits[:, :, :500], dummy_y)
        loss.backward()
        
        # Check Gradients
        grad_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                grad_norm += p.grad.norm().item()
        
        optimizer.step()
        
        if step % 10 == 0 or step == 99:
            probs = torch.sigmoid(logits[:, :, :500])
            mean_p = probs.mean().item()
            max_p = probs.max().item()
            
            # Check overlap with target
            # Simple metric: Mean prob on target mask vs background mask
            mask_tgt = (dummy_y > 0.5)
            mask_bg = (dummy_y < 0.5)
            
            p_tgt = probs[mask_tgt].mean().item() if mask_tgt.any() else 0
            p_bg = probs[mask_bg].mean().item() if mask_bg.any() else 0
            
            print(f"Step {step:03d} | Loss: {loss.item():.6f} | Norm: {grad_norm:.4f} | TgtP: {p_tgt:.4f} | BgP: {p_bg:.4f}")

    print("--- Testing Generation (Greedy) ---")
    model.eval()
    with torch.no_grad():
        # Clean generation from scratch
        curr_seq = torch.zeros(1, 1, 501, device=DEVICE)
        curr_seq[:, :, 500] = 1.0 # BOS
        
        src = dummy_x[0:1] # Use first sample
        
        gen_map = []
        for t in range(60):
            logits = model(src, curr_seq)
            last_logits = logits[:, -1, :500]
            probs = torch.sigmoid(last_logits)
            
            # Threshold > 0.5
            pred_bin_activity = (probs > 0.5).float()
            
            gen_map.append(pred_bin_activity.cpu().numpy())
            
            # Prepare next input
            next_in = torch.zeros(1, 1, 501, device=DEVICE)
            next_in[:, :, :500] = pred_bin_activity # Feedback predictions
            
            curr_seq = torch.cat([curr_seq, next_in], dim=1)
            
        gen_map = np.concatenate(gen_map, axis=0) # (60, 500)
        print(f"Generated Map Sum: {gen_map.sum()} (Expected ~300 for 60x5)")
        # Check if it hit the diagonal (approx)
        # Just check middle
        mid_activity = gen_map[30, 230] # Should be 1
        print(f"Activity at [30, 230] (Expected 1.0): {mid_activity}")

if __name__ == "__main__":
    debug_overfit()
