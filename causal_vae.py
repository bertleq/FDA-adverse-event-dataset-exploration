import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import pickle
import os
import numpy as np
from tqdm import tqdm
from differential_attention import DiffTransformerBlock

# Configuration
DATA_DIR = '/Users/quentinhubert/Downloads/faers_ascii_2025q1/processed'
LATENT_DIM = 64
HIDDEN_DIM = 256
NUM_HEADS = 4
NUM_LAYERS = 2
BATCH_SIZE = 64
EPOCHS = 5
LR = 0.001

class CausalDataset(Dataset):
    def __init__(self, data_path, vocab_path):
        self.df = pd.read_pickle(data_path)
        with open(vocab_path, 'rb') as f:
            self.vocab = pickle.load(f)
        self.vocab_size = len(self.vocab) + 1
        self.vocab_map = self.vocab
        self.unk_id = self.vocab['<UNK>']
        
    def tokens_to_ids(self, tokens):
        return [self.vocab_map.get(t, self.unk_id) for t in tokens]

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        cond_tokens = row['demo_tokens'] + row['drug_tokens'] + row['indi_tokens']
        cond_ids = self.tokens_to_ids(cond_tokens)
        target_tokens = row['reac_tokens'] + row['outc_tokens']
        target_ids = self.tokens_to_ids(target_tokens)
        
        if not cond_ids: cond_ids = [0]
        if not target_ids: target_ids = [0]
        
        return torch.tensor(cond_ids, dtype=torch.long), torch.tensor(target_ids, dtype=torch.long)

def collate_fn(batch):
    conds, targets = zip(*batch)
    max_cond = min(max(len(c) for c in conds), 256)
    max_target = min(max(len(t) for t in targets), 256)
    
    padded_conds = torch.zeros(len(conds), max_cond, dtype=torch.long)
    cond_masks = torch.zeros(len(conds), max_cond, dtype=torch.float32)
    
    padded_targets = torch.zeros(len(targets), max_target, dtype=torch.long)
    target_masks = torch.zeros(len(targets), max_target, dtype=torch.float32)
    
    for i, (c, t) in enumerate(zip(conds, targets)):
        lc = min(len(c), max_cond)
        padded_conds[i, :lc] = c[:lc]
        cond_masks[i, :lc] = 1.0
        
        lt = min(len(t), max_target)
        padded_targets[i, :lt] = t[:lt]
        target_masks[i, :lt] = 1.0
        
    return padded_conds, cond_masks, padded_targets, target_masks

class CausalVAE(nn.Module):
    def __init__(self, vocab_size, hidden_dim, latent_dim, num_heads, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        
        # Encoder
        self.encoder_layers = nn.ModuleList([
            DiffTransformerBlock(hidden_dim, num_heads) for _ in range(num_layers)
        ])
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        
        # Decoder
        self.latent_proj = nn.Linear(latent_dim, hidden_dim)
        self.decoder_layers = nn.ModuleList([
            DiffTransformerBlock(hidden_dim, num_heads) for _ in range(num_layers)
        ])
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
        
    def encode(self, cond, target, cond_mask, target_mask):
        b = cond.shape[0]
        cond_emb = self.embedding(cond)
        target_emb = self.embedding(target)
        
        # Concatenate [CLS, Cond, Target]
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls_tokens, cond_emb, target_emb], dim=1)
        
        # Mask
        cls_mask = torch.ones(b, 1).to(cond.device)
        mask = torch.cat([cls_mask, cond_mask, target_mask], dim=1)
        mask = mask.unsqueeze(1).unsqueeze(2)
        
        for layer in self.encoder_layers:
            x = layer(x, mask)
            
        cls_out = x[:, 0]
        return self.fc_mu(cls_out), self.fc_logvar(cls_out)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z, cond, cond_mask):
        b = cond.shape[0]
        cond_emb = self.embedding(cond)
        z_emb = self.latent_proj(z).unsqueeze(1) # [batch, 1, dim]
        
        # Input to decoder: [z, Cond]
        x = torch.cat([z_emb, cond_emb], dim=1)
        
        # Mask
        z_mask = torch.ones(b, 1).to(cond.device)
        mask = torch.cat([z_mask, cond_mask], dim=1)
        mask = mask.unsqueeze(1).unsqueeze(2)
        
        for layer in self.decoder_layers:
            x = layer(x, mask)
            
        # We want to predict target. 
        # In VAE for text, we usually decode step-by-step or predict whole sequence.
        # Here we are predicting a "bag" of reactions.
        # Let's use the output corresponding to 'z' (first token) to predict the bag?
        # Or average over the sequence?
        # Let's use the first token (z) to predict the global reaction profile (Multi-label).
        
        out = x[:, 0]
        logits = self.fc_out(out)
        return logits
    
    def forward(self, cond, target, cond_mask, target_mask):
        mu, logvar = self.encode(cond, target, cond_mask, target_mask)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z, cond, cond_mask)
        return logits, mu, logvar

def loss_function(logits, target_ids, mu, logvar):
    # Multi-label classification
    target_multi_hot = torch.zeros_like(logits)
    target_multi_hot.scatter_(1, target_ids, 1)
    target_multi_hot[:, 0] = 0
    
    bce = nn.functional.binary_cross_entropy_with_logits(logits, target_multi_hot, reduction='sum')
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return bce + kld, bce, kld

def main():
    print("Loading data...")
    train_dataset = CausalDataset(os.path.join(DATA_DIR, 'train.pkl'), os.path.join(DATA_DIR, 'vocab.pkl'))
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    print(f"Using device: {device}")
    
    model = CausalVAE(train_dataset.vocab_size, HIDDEN_DIM, LATENT_DIM, NUM_HEADS, NUM_LAYERS).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    print("Starting training...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for cond, cond_mask, target, target_mask in pbar:
            cond, cond_mask = cond.to(device), cond_mask.to(device)
            target, target_mask = target.to(device), target_mask.to(device)
            
            optimizer.zero_grad()
            logits, mu, logvar = model(cond, target, cond_mask, target_mask)
            loss, bce, kld = loss_function(logits, target, mu, logvar)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        print(f"Epoch {epoch+1} Avg Loss: {total_loss / len(train_loader):.4f}")
        
    torch.save(model.state_dict(), os.path.join(DATA_DIR, 'causal_vae.pth'))
    print("Model saved.")

if __name__ == "__main__":
    main()
