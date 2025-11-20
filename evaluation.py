import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
import pickle
import os
import numpy as np
from tqdm import tqdm

# Import models
from sparse_embedder import SparseEmbedder, PatientDataset, collate_fn as sparse_collate
from causal_vae import CausalVAE, CausalDataset, collate_fn as causal_collate
from diffusion_embedder import ReactionVAE, ConditionalDiffusion, DiffusionDataset, collate_fn as diff_collate

# Configuration
DATA_DIR = '/Users/quentinhubert/Downloads/faers_ascii_2025q1/processed'
BATCH_SIZE = 32
K = 10

def evaluate_sparse(model, loader, device, k=10):
    model.eval()
    total_precision = 0
    count = 0
    
    print("Evaluating Sparse Embedder...")
    # We use CausalDataset for evaluation to get patient split
    dataset = CausalDataset(os.path.join(DATA_DIR, 'test.pkl'), os.path.join(DATA_DIR, 'vocab.pkl'))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=causal_collate)
    
    with torch.no_grad():
        for cond, cond_mask, target, target_mask in tqdm(loader):
            cond, cond_mask = cond.to(device), cond_mask.to(device)
            target = target.to(device)
            
            # Sparse Model Forward: Predict from Condition
            logits = model(cond, cond_mask)
            
            _, topk_indices = torch.topk(logits, k, dim=1)
            
            for i in range(len(target)):
                true_reacs = set(target[i].tolist())
                true_reacs.discard(0)
                if not true_reacs: continue
                pred_reacs = set(topk_indices[i].tolist())
                total_precision += len(true_reacs.intersection(pred_reacs)) / k
                count += 1
                
    return total_precision / count if count > 0 else 0

def evaluate_causal(model, loader, device, k=10):
    model.eval()
    total_precision = 0
    count = 0
    
    print("Evaluating Causal VAE...")
    with torch.no_grad():
        for cond, cond_mask, target, target_mask in tqdm(loader):
            cond, cond_mask = cond.to(device), cond_mask.to(device)
            target = target.to(device)
            
            # Sample z ~ N(0,1)
            z = torch.randn(cond.size(0), model.fc_mu.out_features).to(device)
            
            # Decode
            logits = model.decode(z, cond, cond_mask)
            
            _, topk_indices = torch.topk(logits, k, dim=1)
            
            for i in range(len(target)):
                true_reacs = set(target[i].tolist())
                true_reacs.discard(0)
                if not true_reacs: continue
                pred_reacs = set(topk_indices[i].tolist())
                total_precision += len(true_reacs.intersection(pred_reacs)) / k
                count += 1
                
    return total_precision / count if count > 0 else 0

def evaluate_diffusion(diff_model, vae_model, loader, device, k=10):
    diff_model.eval()
    vae_model.eval()
    total_precision = 0
    count = 0
    
    print("Evaluating Diffusion Model...")
    with torch.no_grad():
        for cond, cond_mask, target, target_mask in tqdm(loader):
            cond, cond_mask = cond.to(device), cond_mask.to(device)
            target = target.to(device)
            
            z = torch.randn(cond.size(0), diff_model.out_proj.out_features).to(device)
            
            for t in reversed(range(diff_model.timesteps)):
                t_batch = torch.full((cond.size(0),), t, device=device, dtype=torch.long)
                noise_pred = diff_model(z, t_batch, cond, cond_mask)
                z = z - noise_pred
                
            logits = vae_model.decode(z)
            
            _, topk_indices = torch.topk(logits, k, dim=1)
            
            for i in range(len(target)):
                true_reacs = set(target[i].tolist())
                true_reacs.discard(0)
                if not true_reacs: continue
                pred_reacs = set(topk_indices[i].tolist())
                total_precision += len(true_reacs.intersection(pred_reacs)) / k
                count += 1
                
    return total_precision / count if count > 0 else 0

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    print(f"Using device: {device}")
    
    with open(os.path.join(DATA_DIR, 'vocab.pkl'), 'rb') as f:
        vocab = pickle.load(f)
    vocab_size = len(vocab) + 1
    
    test_dataset = CausalDataset(os.path.join(DATA_DIR, 'test.pkl'), os.path.join(DATA_DIR, 'vocab.pkl'))
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, collate_fn=causal_collate)
    
    # 1. Sparse Embedder
    try:
        sparse = SparseEmbedder(vocab_size, 128, 4, 2).to(device)
        sparse.load_state_dict(torch.load(os.path.join(DATA_DIR, 'sparse_embedder.pth'), map_location=device))
        p_sparse = evaluate_sparse(sparse, test_loader, device, K)
        print(f"Sparse Embedder Precision@{K}: {p_sparse:.4f}")
    except Exception as e:
        print(f"Failed to evaluate Sparse Embedder: {e}")

    # 2. Causal VAE
    try:
        cvae = CausalVAE(vocab_size, 256, 64, 4, 2).to(device)
        cvae.load_state_dict(torch.load(os.path.join(DATA_DIR, 'causal_vae.pth'), map_location=device))
        p_cvae = evaluate_causal(cvae, test_loader, device, K)
        print(f"Causal VAE Precision@{K}: {p_cvae:.4f}")
    except Exception as e:
        print(f"Failed to evaluate Causal VAE: {e}")
        
    # 3. Diffusion
    try:
        vae = ReactionVAE(vocab_size, 256, 64, 4, 2).to(device)
        vae.load_state_dict(torch.load(os.path.join(DATA_DIR, 'reaction_vae.pth'), map_location=device))
        
        diff = ConditionalDiffusion(vocab_size, 256, 64, 4, 2, 100).to(device)
        diff.load_state_dict(torch.load(os.path.join(DATA_DIR, 'diffusion.pth'), map_location=device))
        
        p_diff = evaluate_diffusion(diff, vae, test_loader, device, K)
        print(f"Diffusion Model Precision@{K}: {p_diff:.4f}")
    except Exception as e:
        print(f"Failed to evaluate Diffusion Model: {e}")

if __name__ == "__main__":
    main()
