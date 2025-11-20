import pandas as pd
import pickle
import os
import numpy as np

DATA_DIR = '/Users/quentinhubert/Downloads/faers_ascii_2025q1/processed'

def check():
    print("Loading vocab...")
    with open(os.path.join(DATA_DIR, 'vocab.pkl'), 'rb') as f:
        vocab = pickle.load(f)
    print(f"Vocab len: {len(vocab)}")
    print(f"Max vocab index: {max(vocab.values())}")
    
    print("Loading train data...")
    df = pd.read_pickle(os.path.join(DATA_DIR, 'train.pkl'))
    
    all_ids = [i for sublist in df['all_ids'] for i in sublist]
    if not all_ids:
        print("No ids found!")
        return
        
    max_id = max(all_ids)
    print(f"Max id in data: {max_id}")
    
    if max_id >= len(vocab) + 1:
        print("ERROR: Max id exceeds vocab size!")
    else:
        print("Indices look OK.")

if __name__ == "__main__":
    check()
