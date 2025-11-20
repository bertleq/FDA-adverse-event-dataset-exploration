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
EMBED_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
BATCH_SIZE = 64
EPOCHS = 5
LR = 0.001

class PatientDataset(Dataset):
    def __init__(self, data_path, vocab_path):
        self.df = pd.read_pickle(data_path)
        with open(vocab_path, 'rb') as f:
            self.vocab = pickle.load(f)
        self.vocab_size = len(self.vocab) + 1
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        tokens = self.df.iloc[idx]['all_ids']
        if len(tokens) < 2:
            return torch.tensor(tokens, dtype=torch.long), torch.tensor(tokens, dtype=torch.long)
            
        target_idx = np.random.randint(0, len(tokens))
        target = tokens[target_idx]
        context = tokens[:target_idx] + tokens[target_idx+1:]
        
        if len(context) == 0:
            context = [0]
            
        return torch.tensor(context, dtype=torch.long), torch.tensor(target, dtype=torch.long)

def collate_fn(batch):
    contexts, targets = zip(*batch)
    max_len = max(len(c) for c in contexts)
    # Limit max len to avoid OOM with Transformers if needed, e.g. 256
    max_len = min(max_len, 256)
    
    padded_contexts = torch.zeros(len(contexts), max_len, dtype=torch.long)
    masks = torch.zeros(len(contexts), max_len, dtype=torch.float32) # 1 for valid, 0 for pad
    
    for i, c in enumerate(contexts):
        l = min(len(c), max_len)
        padded_contexts[i, :l] = c[:l]
        masks[i, :l] = 1.0
        
    return padded_contexts, torch.stack(targets), masks

class SparseEmbedder(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        
        self.layers = nn.ModuleList([
            DiffTransformerBlock(embed_dim, num_heads) for _ in range(num_layers)
        ])
        
        self.fc = nn.Linear(embed_dim, vocab_size)
        
    def forward(self, x, mask=None):
        # x: [batch, seq_len]
        b, s = x.shape
        x_emb = self.embedding(x) # [batch, seq_len, dim]
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x_emb = torch.cat((cls_tokens, x_emb), dim=1)
        
        # Adjust mask
        if mask is not None:
            # Add 1 for CLS
            cls_mask = torch.ones(b, 1).to(mask.device)
            mask = torch.cat((cls_mask, mask), dim=1)
            # Make mask broadcastable for attention: [batch, 1, 1, seq_len] or similar
            # DiffAttn expects mask where 0 is masked out
            mask = mask.unsqueeze(1).unsqueeze(2) # [batch, 1, 1, seq_len+1]
        
        for layer in self.layers:
            x_emb = layer(x_emb, mask)
            
        # Pool CLS
        cls_out = x_emb[:, 0]
        logits = self.fc(cls_out)
        return logits

def main():
    print("Loading data...")
    train_dataset = PatientDataset(os.path.join(DATA_DIR, 'train.pkl'), os.path.join(DATA_DIR, 'vocab.pkl'))
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    print(f"Using device: {device}")
    
    model = SparseEmbedder(train_dataset.vocab_size, EMBED_DIM, NUM_HEADS, NUM_LAYERS).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    
    print("Starting training...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for contexts, targets, masks in pbar:
            contexts, targets, masks = contexts.to(device), targets.to(device), masks.to(device)
            
            optimizer.zero_grad()
            logits = model(contexts, masks)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': total_loss / (pbar.n + 1)})
            
        print(f"Epoch {epoch+1} Loss: {total_loss / len(train_loader):.4f}")
        
    torch.save(model.state_dict(), os.path.join(DATA_DIR, 'sparse_embedder.pth'))
    print("Model saved.")

if __name__ == "__main__":
    main()
