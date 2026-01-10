import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (Batch, Seq_Len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return x

class StockProbabilityModel(nn.Module):
    def __init__(self, input_dim=7, d_model=256, nhead=4, num_layers=4, future_window=60, num_bins=500, dropout=0.1):
        super(StockProbabilityModel, self).__init__()
        self.future_window = future_window
        self.num_bins = num_bins
        self.d_model = d_model
        
        # 1. Input Projection (Encoder)
        self.input_proj = nn.Linear(input_dim, d_model)
        
        # 2. Positional Encoding
        self.pos_encoder = PositionalEncoding(d_model)
        
        # 3. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=512, dropout=0.1, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 4. Target Projection (Decoder Input)
        # For AR generation, we input the previous step's probability distribution (Dense Vector)
        # Input: (Batch, T, Num_Bins=500+1) -> Output: (Batch, T, d_model)
        # 500 bins + 1 dimension for BOS flag
        self.tgt_proj = nn.Linear(num_bins + 1, d_model)
        
        
        # 5. Transformer Decoder
        # Decoder attends to itself (Self-Attn) and to the Encoder Memory (Cross-Attn)
        decoder_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=512, dropout=0.1, batch_first=True)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # 6. Output Head
        # Projects each decoder time step to the bin distribution
        self.output_head = nn.Sequential(
            nn.Linear(d_model, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_bins)
        )
        
        # 7. RetinaNet Initialization - DISABLED for Overfit Test with BCE
        # Standard initialization allows faster movement from 0.5
        # prior_prob = 0.01
        # bias_value = -math.log((1 - prior_prob) / prior_prob)
        # last_layer = self.output_head[3]
        # nn.init.constant_(last_layer.bias, bias_value)
        # nn.init.normal_(last_layer.weight, std=0.01)

    def generate_square_subsequent_mask(self, sz, device):
        mask = (torch.triu(torch.ones((sz, sz), device=device)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, src, tgt):
        # src: (Batch, Seq_Len_In, Features)
        # tgt: (Batch, Seq_Len_Out) -> These are Token IDs (0..499)
        
        # --- ENCODER ---
        src = self.input_proj(src)
        src = src * math.sqrt(self.d_model)
        src = self.pos_encoder(src)
        memory = self.transformer_encoder(src)
        
        # --- DECODER ---
        # 1. Project Target Vectors (Dense Input)
        tgt = self.tgt_proj(tgt)
        tgt = tgt * math.sqrt(self.d_model)
        tgt = self.pos_encoder(tgt) # Add PE to Target Sequence
        
        # 2. Causal Mask
        seq_len = tgt.size(1)
        tgt_mask = self.generate_square_subsequent_mask(seq_len, src.device)
        
        # 3. Decode
        # memory is (Batch, SrcLen, d_model)
        # tgt is (Batch, TgtLen, d_model)
        decoder_out = self.transformer_decoder(tgt, memory, tgt_mask=tgt_mask)
        
        # --- OUTPUT ---
        output = self.output_head(decoder_out)
        
        return output
