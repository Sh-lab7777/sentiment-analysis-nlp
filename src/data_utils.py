"""
Dataset Utilities
- Generates a realistic synthetic IMDb/Amazon-style dataset
- Supports loading real IMDb data via NLTK or CSV
"""

import os
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ─── Synthetic Dataset ────────────────────────────────────────────────────────

POSITIVE_TEMPLATES = [
    "This {product} is absolutely {adj}! {reason}. Would definitely {action}.",
    "I {adv} loved this {product}. {reason}. {closing}",
    "Best {product} I've ever {action}. {reason}. {adj} quality!",
    "Highly recommend this {product}. {reason}. {closing}",
    "{adj} {product}! {reason}. {action} it without hesitation.",
    "Wow, this {product} exceeded my expectations. {reason}. {adj}!",
    "Five stars for this {product}. {reason}. Couldn't be happier.",
    "The {product} is {adj} — {reason}. Perfect {closing}.",
    "I was skeptical but this {product} is truly {adj}. {reason}.",
    "Great value for money. The {product} is {adj} and {reason}.",
]

NEGATIVE_TEMPLATES = [
    "This {product} is {adj}. {reason}. Would not {action}.",
    "Terrible {product}. {reason}. {closing}",
    "Waste of money. The {product} {reason}. {adj} experience.",
    "Do not buy this {product}. {reason}. Very disappointed.",
    "I regret purchasing this {product}. {reason}. {adj}.",
    "The {product} broke after {time}. {reason}. {closing}",
    "Poor quality {product}. {reason}. Expected much better.",
    "One star. This {product} {reason}. {closing}",
    "Not worth it. The {product} is {adj}. {reason}.",
    "Horrible experience with this {product}. {reason}. {adj}.",
]

POS_FILLERS = {
    'product': ['movie', 'film', 'book', 'product', 'item', 'purchase', 'series'],
    'adj': ['amazing', 'fantastic', 'outstanding', 'brilliant', 'excellent', 'superb'],
    'reason': [
        'The plot was gripping and the acting was superb',
        'Quality exceeded my expectations',
        'Arrived quickly and works perfectly',
        'Characters were well developed and believable',
        'Every detail was thoughtfully crafted',
        'The story kept me hooked from start to finish',
    ],
    'action': ['recommend', 'buy again', 'watch', 'purchase'],
    'closing': ['A must-have!', 'Absolutely love it!', '10/10!', 'Perfect in every way!'],
    'adv': ['absolutely', 'genuinely', 'truly', 'completely'],
}

NEG_FILLERS = {
    'product': ['movie', 'film', 'book', 'product', 'item', 'purchase'],
    'adj': ['awful', 'terrible', 'disappointing', 'cheap', 'horrible', 'dreadful'],
    'reason': [
        'The plot had too many holes and made no sense',
        'Stopped working after a few days',
        'Packaging was damaged and product was broken',
        'Characters were flat and unconvincing',
        'Poor quality materials were used',
        'The story was boring and predictable',
    ],
    'action': ['recommend', 'buy this', 'watch this'],
    'closing': ['Save your money!', 'Total waste!', 'Very disappointed.', 'Return immediately!'],
    'time': ['two days', 'a week', 'one month', 'first use'],
}


def _fill_template(template: str, fillers: dict) -> str:
    result = template
    for key, options in fillers.items():
        placeholder = f'{{{key}}}'
        if placeholder in result:
            result = result.replace(placeholder, random.choice(options), 1)
    return result


def generate_synthetic_dataset(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic IMDb/Amazon-style sentiment dataset.
    
    Returns a DataFrame with columns: ['review', 'sentiment']
    sentiment: 1 = positive, 0 = negative
    """
    random.seed(seed)
    np.random.seed(seed)

    reviews, labels = [], []
    half = n_samples // 2

    for _ in range(half):
        tmpl = random.choice(POSITIVE_TEMPLATES)
        reviews.append(_fill_template(tmpl, POS_FILLERS))
        labels.append(1)

    for _ in range(n_samples - half):
        tmpl = random.choice(NEGATIVE_TEMPLATES)
        reviews.append(_fill_template(tmpl, NEG_FILLERS))
        labels.append(0)

    df = pd.DataFrame({'review': reviews, 'sentiment': labels})
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


# ─── Real Dataset Loaders ─────────────────────────────────────────────────────

def load_imdb_nltk():
    """Load IMDb dataset via NLTK (if available)."""
    try:
        from nltk.corpus import movie_reviews
        import nltk
        nltk.download('movie_reviews', quiet=True)

        reviews, labels = [], []
        for fileid in movie_reviews.fileids('pos'):
            reviews.append(movie_reviews.raw(fileid))
            labels.append(1)
        for fileid in movie_reviews.fileids('neg'):
            reviews.append(movie_reviews.raw(fileid))
            labels.append(0)

        df = pd.DataFrame({'review': reviews, 'sentiment': labels})
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        print(f"✅ Loaded NLTK IMDb dataset: {len(df)} reviews")
        return df
    except Exception as e:
        print(f"⚠️  Could not load NLTK IMDb: {e}")
        return None


def load_from_csv(path: str, text_col: str = 'review', label_col: str = 'sentiment'):
    """Load a CSV dataset with text and label columns."""
    df = pd.read_csv(path)
    df = df[[text_col, label_col]].dropna()
    df.columns = ['review', 'sentiment']
    # Binarize if needed
    if df['sentiment'].dtype == object:
        df['sentiment'] = df['sentiment'].map(
            {'positive': 1, 'negative': 0, 'pos': 1, 'neg': 0}
        )
    df = df.dropna(subset=['sentiment'])
    df['sentiment'] = df['sentiment'].astype(int)
    print(f"✅ Loaded CSV dataset: {len(df)} reviews from {path}")
    return df


def get_dataset(source: str = 'synthetic', n_samples: int = 5000, csv_path: str = None):
    """
    Unified dataset loader.
    
    Args:
        source: 'synthetic' | 'imdb_nltk' | 'csv'
        n_samples: Number of samples (synthetic only)
        csv_path: Path to CSV file (csv only)
    """
    if source == 'imdb_nltk':
        df = load_imdb_nltk()
        if df is None:
            print("📦 Falling back to synthetic dataset...")
            df = generate_synthetic_dataset(n_samples)
    elif source == 'csv' and csv_path:
        df = load_from_csv(csv_path)
    else:
        df = generate_synthetic_dataset(n_samples)

    print(f"\n📊 Dataset Distribution:")
    print(f"   Positive: {(df['sentiment'] == 1).sum()} ({(df['sentiment'] == 1).mean()*100:.1f}%)")
    print(f"   Negative: {(df['sentiment'] == 0).sum()} ({(df['sentiment'] == 0).mean()*100:.1f}%)")
    print(f"   Total   : {len(df)}")
    return df


def split_dataset(df, test_size=0.2, val_size=0.1, random_state=42):
    """Split dataset into train, validation, and test sets."""
    X = df['review']
    y = df['sentiment']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=val_size / (1 - test_size),
        random_state=random_state, stratify=y_train
    )

    print(f"\n✂️  Dataset Split:")
    print(f"   Train : {len(X_train)} samples")
    print(f"   Val   : {len(X_val)} samples")
    print(f"   Test  : {len(X_test)} samples")

    return X_train, X_val, X_test, y_train, y_val, y_test
