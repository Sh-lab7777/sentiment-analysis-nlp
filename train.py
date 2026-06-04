"""
Main Training Script for Sentiment Analysis
==========================================

Run:
    python train.py
    python train.py --source imdb_nltk
    python train.py --source csv --csv_path data/reviews.csv
    python train.py --n_samples 10000 --method tfidf
"""

import os
import sys
import argparse
import joblib
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_utils import get_dataset, split_dataset
from src.preprocessing import TextPreprocessor
from src.features import FeatureExtractor
from src.models import ModelTrainer
from src.inference import SentimentPredictor


def parse_args():
    parser = argparse.ArgumentParser(description='Train Sentiment Analysis Models')
    parser.add_argument('--source', default='synthetic',
                        choices=['synthetic', 'imdb_nltk', 'csv'],
                        help='Data source')
    parser.add_argument('--csv_path', default=None, help='Path to CSV file')
    parser.add_argument('--n_samples', type=int, default=5000,
                        help='Number of synthetic samples')
    parser.add_argument('--method', default='tfidf',
                        choices=['tfidf', 'bow', 'lsa'],
                        help='Feature extraction method')
    parser.add_argument('--max_features', type=int, default=50000,
                        help='Max TF-IDF features')
    parser.add_argument('--ngram_max', type=int, default=2,
                        help='Max n-gram size (1=unigrams, 2=bigrams)')
    parser.add_argument('--output_dir', default='models',
                        help='Directory to save models')
    parser.add_argument('--results_dir', default='results',
                        help='Directory to save results and plots')
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "="*60)
    print("   SENTIMENT ANALYSIS — TRAINING PIPELINE")
    print("="*60)

    # ── 1. Load Dataset ──────────────────────────────────────────
    print("\n[1/5] Loading dataset...")
    df = get_dataset(
        source=args.source,
        n_samples=args.n_samples,
        csv_path=args.csv_path
    )

    # ── 2. Split ─────────────────────────────────────────────────
    print("\n[2/5] Splitting dataset...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(df)

    # ── 3. Preprocess ────────────────────────────────────────────
    print("\n[3/5] Preprocessing text...")
    preprocessor = TextPreprocessor(use_lemmatizer=True)
    X_train_clean = preprocessor.preprocess_series(X_train)
    X_val_clean   = preprocessor.preprocess_series(X_val)
    X_test_clean  = preprocessor.preprocess_series(X_test)
    print(f"  Sample (raw)  : {X_train.iloc[0][:80]}...")
    print(f"  Sample (clean): {X_train_clean.iloc[0][:80]}...")

    # ── 4. Feature Extraction ────────────────────────────────────
    print(f"\n[4/5] Extracting features ({args.method.upper()})...")
    extractor = FeatureExtractor(
        method=args.method,
        max_features=args.max_features,
        ngram_range=(1, args.ngram_max)
    )
    X_train_feat = extractor.fit_transform(X_train_clean)
    X_test_feat  = extractor.transform(X_test_clean)
    print(f"  Feature matrix shape: {X_train_feat.shape}")

    if args.method == 'tfidf':
        top = extractor.get_top_features(10)
        print(f"  Top 10 features by IDF: {[f[0] for f in top]}")

    # ── 5. Train & Evaluate ──────────────────────────────────────
    print("\n[5/5] Training models...")
    trainer = ModelTrainer(results_dir=args.results_dir)
    leaderboard = trainer.train_all(X_train_feat, y_train, X_test_feat, y_test)

    print("\n" + "="*60)
    print("   LEADERBOARD")
    print("="*60)
    print(leaderboard.to_string(index=False))

    # ── Save Best Model ──────────────────────────────────────────
    best_name, best_model = trainer.get_best_model()
    print(f"\n🏆 Best model: {best_name} (F1={trainer.results[best_name]['metrics']['f1']:.4f})")

    os.makedirs(args.output_dir, exist_ok=True)
    predictor = SentimentPredictor(preprocessor, extractor, best_model)
    predictor.save(args.output_dir)

    # ── Plots ────────────────────────────────────────────────────
    print("\n📊 Generating plots...")
    try:
        trainer.plot_comparison(save=True)
        trainer.plot_confusion_matrix(best_name, y_test, save=True)
        trainer.plot_roc_curves(y_test, save=True)
        trainer.print_classification_report(best_name, y_test)
    except Exception as e:
        print(f"  (Plot skipped in non-GUI environment: {e})")

    # ── Quick Demo ───────────────────────────────────────────────
    print("\n" + "="*60)
    print("   DEMO — Live Predictions")
    print("="*60)
    demo_texts = [
        "This movie was absolutely fantastic! The acting was superb and the story was gripping.",
        "Terrible film. Boring plot, awful acting. Complete waste of time.",
        "Not bad, but not great either. Some parts were interesting.",
        "One of the best films I have ever seen. A true masterpiece!",
        "The product broke after two days. Very disappointed with the quality.",
    ]
    for text in demo_texts:
        result = predictor.predict(text)
        conf = f"  (confidence: {result.get('confidence', 'N/A')})" if 'confidence' in result else ""
        print(f"\n  Text: {text[:60]}...")
        print(f"  → {result['label'].upper()}{conf}")

    print("\n✅ Training complete!")
    print(f"   Models saved to: {args.output_dir}/")
    print(f"   Results saved to: {args.results_dir}/")


if __name__ == '__main__':
    main()
