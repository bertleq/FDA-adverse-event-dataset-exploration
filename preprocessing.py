import pandas as pd
import numpy as np
import os
import pickle
from collections import Counter
from sklearn.model_selection import train_test_split

# Configuration
DATA_DIR = '/Users/quentinhubert/Downloads/faers_ascii_2025q1/ASCII'
OUTPUT_DIR = '/Users/quentinhubert/Downloads/faers_ascii_2025q1/processed'
MIN_FREQ = 5  # Minimum frequency for a token to be included

def load_data(file_name, cols, dtypes=None):
    path = os.path.join(DATA_DIR, file_name)
    print(f"Loading {path}...")
    # FAERS files are '$' delimited
    try:
        df = pd.read_csv(path, sep='$', usecols=cols, dtype=dtypes, encoding='latin1', low_memory=False)
        return df
    except Exception as e:
        print(f"Error loading {file_name}: {e}")
        return None

def preprocess_demo():
    # Demographics: primaryid, age, age_cod, sex, wt, wt_cod
    cols = ['primaryid', 'age', 'age_cod', 'sex', 'wt', 'wt_cod']
    df = load_data('DEMO25Q1.txt', cols)
    
    # Normalize Age to Years
    def normalize_age(row):
        try:
            age = float(row['age'])
        except:
            return np.nan
        unit = str(row['age_cod'])
        if unit == 'DY': return age / 365.25
        if unit == 'WK': return age / 52.1775
        if unit == 'MON': return age / 12.0
        if unit == 'YR': return age
        if unit == 'DEC': return age * 10.0
        return age # Assume YR if unknown but valid number

    df['age_yr'] = df.apply(normalize_age, axis=1)
    
    # Bin Age
    bins = [0, 1, 5, 12, 18, 30, 45, 60, 75, 90, 120]
    labels = ['INFANT', 'TODDLER', 'CHILD', 'TEEN', 'ADULT_YOUNG', 'ADULT_MID', 'ADULT_OLDER', 'SENIOR', 'ELDERLY', 'VERY_ELDERLY']
    df['age_bin'] = pd.cut(df['age_yr'], bins=bins, labels=labels)
    
    # Tokens
    tokens = []
    for _, row in df.iterrows():
        t = []
        if pd.notna(row['sex']): t.append(f"DEMO_SEX_{row['sex']}")
        if pd.notna(row['age_bin']): t.append(f"DEMO_AGE_{row['age_bin']}")
        tokens.append(t)
    
    df['demo_tokens'] = tokens
    # Ensure one row per primaryid
    df = df.drop_duplicates(subset=['primaryid'])
    return df[['primaryid', 'demo_tokens']]

def preprocess_drug():
    # Drugs: primaryid, drugname, role_cod
    cols = ['primaryid', 'drugname', 'role_cod']
    df = load_data('DRUG25Q1.txt', cols)
    
    # Clean drug names
    df['drugname'] = df['drugname'].astype(str).str.upper().str.strip()
    
    # Filter for Primary Suspect (PS) or Secondary Suspect (SS) if desired, 
    # but user asked for "drugs" generally. We will include role in token.
    # e.g. DRUG_PS_ASPIRIN
    
    df['token'] = 'DRUG_' + df['role_cod'].astype(str) + '_' + df['drugname']
    
    # Group by primaryid and deduplicate tokens
    grouped = df.groupby('primaryid')['token'].apply(lambda x: list(set(x))).reset_index()
    grouped.rename(columns={'token': 'drug_tokens'}, inplace=True)
    return grouped

def preprocess_reac():
    # Reactions: primaryid, pt (Preferred Term)
    cols = ['primaryid', 'pt']
    df = load_data('REAC25Q1.txt', cols)
    
    df['pt'] = df['pt'].astype(str).str.upper().str.strip()
    df['token'] = 'REAC_' + df['pt']
    
    grouped = df.groupby('primaryid')['token'].apply(lambda x: list(set(x))).reset_index()
    grouped.rename(columns={'token': 'reac_tokens'}, inplace=True)
    return grouped

def preprocess_indi():
    # Indications: primaryid, indi_pt
    cols = ['primaryid', 'indi_pt']
    df = load_data('INDI25Q1.txt', cols)
    
    df['indi_pt'] = df['indi_pt'].astype(str).str.upper().str.strip()
    df['token'] = 'INDI_' + df['indi_pt']
    
    grouped = df.groupby('primaryid')['token'].apply(lambda x: list(set(x))).reset_index()
    grouped.rename(columns={'token': 'indi_tokens'}, inplace=True)
    return grouped

def preprocess_outc():
    # Outcomes: primaryid, outc_cod
    cols = ['primaryid', 'outc_cod']
    df = load_data('OUTC25Q1.txt', cols)
    
    df['outc_cod'] = df['outc_cod'].astype(str).str.upper().str.strip()
    df['token'] = 'OUTC_' + df['outc_cod']
    
    grouped = df.groupby('primaryid')['token'].apply(lambda x: list(set(x))).reset_index()
    grouped.rename(columns={'token': 'outc_tokens'}, inplace=True)
    return grouped

def build_vocab(all_tokens):
    counter = Counter([t for sublist in all_tokens for t in sublist])
    # Filter rare tokens
    filtered_items = [t for t, c in counter.items() if c >= MIN_FREQ]
    vocab = {t: i+1 for i, t in enumerate(filtered_items)} # 0 is padding
    vocab['<UNK>'] = len(vocab) + 1
    return vocab

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    print("Processing Demographics...")
    demo_df = preprocess_demo()
    
    print("Processing Drugs...")
    drug_df = preprocess_drug()
    
    print("Processing Reactions...")
    reac_df = preprocess_reac()
    
    print("Processing Indications...")
    indi_df = preprocess_indi()
    
    print("Processing Outcomes...")
    outc_df = preprocess_outc()
    
    print("Merging data...")
    # Merge all on primaryid
    # Start with DEMO as base
    full_df = demo_df.merge(drug_df, on='primaryid', how='left')
    full_df = full_df.merge(reac_df, on='primaryid', how='left')
    full_df = full_df.merge(indi_df, on='primaryid', how='left')
    full_df = full_df.merge(outc_df, on='primaryid', how='left')
    
    # Fill NaNs with empty lists
    for col in ['drug_tokens', 'reac_tokens', 'indi_tokens', 'outc_tokens']:
        full_df[col] = full_df[col].apply(lambda x: x if isinstance(x, list) else [])
        
    # Combine all tokens for vocab building
    full_df['all_tokens'] = full_df['demo_tokens'] + full_df['drug_tokens'] + full_df['reac_tokens'] + full_df['indi_tokens'] + full_df['outc_tokens']
    
    print("Building Vocabulary...")
    vocab = build_vocab(full_df['all_tokens'])
    print(f"Vocabulary size: {len(vocab)}")
    
    # Convert tokens to indices
    def tokens_to_ids(tokens, vocab):
        return [vocab.get(t, vocab['<UNK>']) for t in tokens]
    
    full_df['all_ids'] = full_df['all_tokens'].apply(lambda x: tokens_to_ids(x, vocab))
    
    # Split data
    train_df, test_df = train_test_split(full_df, test_size=0.2, random_state=42)
    
    # Save
    print("Saving processed data...")
    with open(os.path.join(OUTPUT_DIR, 'vocab.pkl'), 'wb') as f:
        pickle.dump(vocab, f)
        
    train_df.to_pickle(os.path.join(OUTPUT_DIR, 'train.pkl'))
    test_df.to_pickle(os.path.join(OUTPUT_DIR, 'test.pkl'))
    
    print("Done!")

if __name__ == "__main__":
    main()
