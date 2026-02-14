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
import pickle

# Configuration
DATA_DIR = 'processed'
EMBED_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
BATCH_SIZE = 64
EPOCHS = 25
LR = 0.0001
PAD_ID = 0
MASK_ID = 1
IGNORE_INDEX = -100

class PatientDataset(Dataset):
    def __init__(self, data_path, vocab_path, mask_ratio=0.15):
        self.df = pd.read_pickle(data_path)
        with open(vocab_path, 'rb') as f:
            self.vocab = pickle.load(f)

        # +2 for PAD and MASK
        self.vocab_size = len(self.vocab) + 2
        self.mask_ratio = mask_ratio

    def mask_tokens(self, tokens):
        tokens = tokens.copy()
        n = len(tokens)

        num_mask = max(1, int(self.mask_ratio * n))
        mask_idxs = np.random.choice(n, num_mask, replace=False)

        masked_tokens = tokens.copy()
        labels = [IGNORE_INDEX] * n

        for idx in mask_idxs:
            labels[idx] = tokens[idx]
            masked_tokens[idx] = MASK_ID  # 👈 REAL MASK TOKEN

        return masked_tokens, labels

    def __getitem__(self, idx):
        tokens = self.df.iloc[idx]["all_ids"]

        if len(tokens) < 2:
            return None

        v1, l1 = self.mask_tokens(tokens)
        v2, l2 = self.mask_tokens(tokens)

        return (
            torch.tensor(v1, dtype=torch.long),
            torch.tensor(l1, dtype=torch.long),
            torch.tensor(v2, dtype=torch.long),
            torch.tensor(l2, dtype=torch.long),
        )

    def __len__(self):
        return len(self.df)


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    v1, l1, v2, l2 = zip(*batch)

    def pad_inputs(seqs):
        max_len = min(max(len(s) for s in seqs), 256)
        x = torch.zeros(len(seqs), max_len, dtype=torch.long)
        mask = torch.zeros(len(seqs), max_len, dtype=torch.float32)

        for i, s in enumerate(seqs):
            l = min(len(s), max_len)
            x[i, :l] = s[:l]
            mask[i, :l] = 1.0
        return x, mask, max_len

    def pad_labels(labels, max_len):
        y = torch.full(
            (len(labels), max_len),
            IGNORE_INDEX,
            dtype=torch.long,
        )
        for i, l in enumerate(labels):
            l = l[:max_len]
            y[i, :len(l)] = l
        return y

    x1, m1, max_len1 = pad_inputs(v1)
    x2, m2, max_len2 = pad_inputs(v2)

    y1 = pad_labels(l1, max_len1)
    y2 = pad_labels(l2, max_len2)

    return x1, m1, y1, x2, m2, y2


def contrastive_loss(z1, z2, temperature=0.1):
    z1 = nn.functional.normalize(z1, dim=1)
    z2 = nn.functional.normalize(z2, dim=1)

    logits = z1 @ z2.T / temperature
    labels = torch.arange(z1.size(0), device=z1.device)

    return nn.CrossEntropyLoss()(logits, labels)
    
class SparseEmbedder(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers, dropout=0.1):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,        # includes PAD + MASK
            embed_dim,
            padding_idx=PAD_ID
        )

        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))

        self.layers = nn.ModuleList([
            DiffTransformerBlock(embed_dim, num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

        self.mlm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x, mask):
        b, s = x.shape

        x = self.embedding(x)
        x = self.dropout(x)

        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1)

        cls_mask = torch.ones(b, 1, device=x.device)
        mask = torch.cat([cls_mask, mask], dim=1)
        attn_mask = mask.unsqueeze(1).unsqueeze(2)

        for layer in self.layers:
            x = layer(x, attn_mask)

        x = self.norm(x)

        cls_emb = x[:, 0]
        token_emb = x[:, 1:]

        logits = self.mlm_head(token_emb)
        return logits, cls_emb

def main():
    print("Loading data...")

    train_dataset = PatientDataset(
        os.path.join(DATA_DIR, "train.pkl"),
        os.path.join(DATA_DIR, "vocab.pkl"),
        mask_ratio=0.15,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=True,  # important for contrastive loss
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.backends.mps.is_available():
        device = torch.device("mps")

    print(f"Using device: {device}")

    model = SparseEmbedder(
        vocab_size=train_dataset.vocab_size,
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        dropout=0.1,
    ).to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=1e-4,           # lower LR for transformers
        weight_decay=1e-4,
    )

    mlm_criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

    print("Starting training...")
    loss_lst = []
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        total_mlm = 0.0
        total_ctr = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for x1, m1, y1, x2, m2, y2 in pbar:
            x1, m1, y1 = x1.to(device), m1.to(device), y1.to(device)
            x2, m2, y2 = x2.to(device), m2.to(device), y2.to(device)

            optimizer.zero_grad()

            # Forward passes
            logits1, z1 = model(x1, m1)
            logits2, z2 = model(x2, m2)

            # MLM loss (token-level)
            mlm_loss_1 = mlm_criterion(
                logits1.view(-1, logits1.size(-1)),
                y1.view(-1),
            )
            mlm_loss_2 = mlm_criterion(
                logits2.view(-1, logits2.size(-1)),
                y2.view(-1),
            )
            mlm_loss = 0.5 * (mlm_loss_1 + mlm_loss_2)

            # Contrastive loss (CLS-level)
            ctr_loss = contrastive_loss(z1, z2)

            # Total loss
            loss = mlm_loss + ctr_loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_mlm += mlm_loss.item()
            total_ctr += ctr_loss.item()

            pbar.set_postfix({
                "loss": total_loss / (pbar.n + 1),
                "mlm": total_mlm / (pbar.n + 1),
                "ctr": total_ctr / (pbar.n + 1),
            })
        print(
            f"Epoch {epoch+1} | "
            f"Loss: {total_loss / len(train_loader):.4f} | "
            f"MLM: {total_mlm / len(train_loader):.4f} | "
            f"CTR: {total_ctr / len(train_loader):.4f}"
        )
        loss_lst.append({"Epoch":epoch+1,
            "Loss": total_loss / len(train_loader),
            "MLM": total_mlm / len(train_loader),
            "CTR" : total_ctr / len(train_loader)})
        
        torch.save(
                model.state_dict(),
                os.path.join(DATA_DIR, f"sparse_embedder.pth"),
            )
        with open(os.path.join(DATA_DIR, "loss_sparse_embedder.pth"), "wb") as f:
            pickle.dump(loss_lst, f)
    print("Model saved.")


if __name__ == "__main__":
    main()
