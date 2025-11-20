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
EPOCHS_VAE = 3
EPOCHS_DIFF = 5
LR = 0.001
TIMESTEPS = 100

class DiffusionDataset(Dataset):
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

class ReactionVAE(nn.Module):
    def __init__(self, vocab_size, hidden_dim, latent_dim, num_heads, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        
        self.encoder_layers = nn.ModuleList([
            DiffTransformerBlock(hidden_dim, num_heads) for _ in range(num_layers)
        ])
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        
        self.latent_proj = nn.Linear(latent_dim, hidden_dim)
        self.decoder_layers = nn.ModuleList([
            DiffTransformerBlock(hidden_dim, num_heads) for _ in range(num_layers)
        ])
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
        
    def encode(self, x, mask):
        b = x.shape[0]
        x_emb = self.embedding(x)
        
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x_emb = torch.cat([cls_tokens, x_emb], dim=1)
        
        cls_mask = torch.ones(b, 1).to(x.device)
        mask = torch.cat([cls_mask, mask], dim=1).unsqueeze(1).unsqueeze(2)
        
        for layer in self.encoder_layers:
            x_emb = layer(x_emb, mask)
            
        cls_out = x_emb[:, 0]
        return self.fc_mu(cls_out), self.fc_logvar(cls_out)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        # Decode from z alone? Or z -> Sequence?
        # We want to predict bag of reactions.
        # Let's just use z to predict logits directly via Transformer?
        # But Transformer needs sequence.
        # Let's project z to hidden and pass through layers (self-attention on 1 token is trivial).
        # Maybe we need a query sequence?
        # For simplicity, let's just use z as the only token and predict logits.
        
        z_emb = self.latent_proj(z).unsqueeze(1) # [batch, 1, dim]
        mask = torch.ones(z.shape[0], 1).to(z.device).unsqueeze(1).unsqueeze(2)
        
        for layer in self.decoder_layers:
            z_emb = layer(z_emb, mask)
            
        return self.fc_out(z_emb[:, 0])
    
    def forward(self, x, mask):
        mu, logvar = self.encode(x, mask)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z)
        return logits, mu, logvar

class ConditionalDiffusion(nn.Module):
    def __init__(self, vocab_size, hidden_dim, latent_dim, num_heads, num_layers, timesteps):
        super().__init__()
        self.timesteps = timesteps
        self.cond_embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.time_embed = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.latent_proj = nn.Linear(latent_dim, hidden_dim)
        
        self.layers = nn.ModuleList([
            DiffTransformerBlock(hidden_dim, num_heads) for _ in range(num_layers)
        ])
        
        self.out_proj = nn.Linear(hidden_dim, latent_dim)
        
    def forward(self, z_t, t, cond, cond_mask):
        b = z_t.shape[0]
        
        # Embeddings
        z_emb = self.latent_proj(z_t).unsqueeze(1) # [batch, 1, dim]
        t_emb = self.time_embed(t.view(-1, 1).float() / self.timesteps).unsqueeze(1) # [batch, 1, dim]
        cond_emb = self.cond_embedding(cond) # [batch, seq, dim]
        
        # Input: [z_t, t, cond]
        x = torch.cat([z_emb, t_emb, cond_emb], dim=1)
        
        # Mask
        z_mask = torch.ones(b, 1).to(cond.device)
        t_mask = torch.ones(b, 1).to(cond.device)
        mask = torch.cat([z_mask, t_mask, cond_mask], dim=1).unsqueeze(1).unsqueeze(2)
        
        for layer in self.layers:
            x = layer(x, mask)
            
        # Output corresponding to z_t (first token)
        out = x[:, 0]
        return self.out_proj(out)

def train_vae(model, loader, device, epochs):
    optimizer = optim.Adam(model.parameters(), lr=LR)
    print("Training Reaction VAE...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        pbar = tqdm(loader, desc=f"VAE Epoch {epoch+1}/{epochs}")
        for _, _, target, target_mask in pbar:
            target, target_mask = target.to(device), target_mask.to(device)
            optimizer.zero_grad()
            logits, mu, logvar = model(target, target_mask)
            
            target_multi_hot = torch.zeros_like(logits)
            target_multi_hot.scatter_(1, target, 1)
            target_multi_hot[:, 0] = 0
            
            bce = nn.functional.binary_cross_entropy_with_logits(logits, target_multi_hot, reduction='sum')
            kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss = bce + kld
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
    return model

def train_diffusion(diff_model, vae_model, loader, device, epochs):
    optimizer = optim.Adam(diff_model.parameters(), lr=LR)
    vae_model.eval()
    print("Training Diffusion Model...")
    
    for epoch in range(epochs):
        diff_model.train()
        total_loss = 0
        pbar = tqdm(loader, desc=f"Diff Epoch {epoch+1}/{epochs}")
        for cond, cond_mask, target, target_mask in pbar:
            cond, cond_mask = cond.to(device), cond_mask.to(device)
            target, target_mask = target.to(device), target_mask.to(device)
            
            with torch.no_grad():
                mu, logvar = vae_model.encode(target, target_mask)
                z_0 = vae_model.reparameterize(mu, logvar)
                
            t = torch.randint(0, diff_model.timesteps, (z_0.size(0),), device=device)
            noise = torch.randn_like(z_0)
            alpha = 1 - (t.float() / diff_model.timesteps).view(-1, 1)
            z_t = alpha * z_0 + (1 - alpha) * noise
            
            optimizer.zero_grad()
            noise_pred = diff_model(z_t, t, cond, cond_mask)
            loss = nn.functional.mse_loss(noise_pred, noise)
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
    return diff_model

def main():
    print("Loading data...")
    train_dataset = DiffusionDataset(os.path.join(DATA_DIR, 'train.pkl'), os.path.join(DATA_DIR, 'vocab.pkl'))
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    print(f"Using device: {device}")
    
    vae = ReactionVAE(train_dataset.vocab_size, HIDDEN_DIM, LATENT_DIM, NUM_HEADS, NUM_LAYERS).to(device)
    vae = train_vae(vae, train_loader, device, EPOCHS_VAE)
    torch.save(vae.state_dict(), os.path.join(DATA_DIR, 'reaction_vae.pth'))
    
    diff = ConditionalDiffusion(train_dataset.vocab_size, HIDDEN_DIM, LATENT_DIM, NUM_HEADS, NUM_LAYERS, TIMESTEPS).to(device)
    diff = train_diffusion(diff, vae, train_loader, device, EPOCHS_DIFF)
    torch.save(diff.state_dict(), os.path.join(DATA_DIR, 'diffusion.pth'))
    
    print("Models saved.")

if __name__ == "__main__":
    main()
