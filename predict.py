"""
Predict sentiment on new text using trained model
Run: python predict.py "Your review text here"
     python predict.py --file data/my_reviews.csv
"""

import sys
import os
import argparse
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.inference import SentimentPredictor


def parse_args():
    parser = argparse.ArgumentParser(description='Predict Sentiment')
    parser.add_argument('text', nargs='?', help='Text to classify')
    parser.add_argument('--file', default=None, help='CSV file with reviews')
    parser.add_argument('--col', default='review', help='Column name in CSV')
    parser.add_argument('--model_dir', default='models', help='Model directory')
    parser.add_argument('--explain', action='store_true', help='Show top features')
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(os.path.join(args.model_dir, 'classifier.pkl')):
        print("❌ No trained model found. Run: python train.py")
        sys.exit(1)

    predictor = SentimentPredictor.load(args.model_dir)

    if args.file:
        df = pd.read_csv(args.file)
        results = predictor.predict_batch(df[args.col].tolist())
        df['predicted_label'] = [r['label'] for r in results]
        df['sentiment_score'] = [r.get('confidence', r.get('decision_score', '')) for r in results]
        out = args.file.replace('.csv', '_predictions.csv')
        df.to_csv(out, index=False)
        print(f"✅ Predictions saved to {out}")
    elif args.text:
        if args.explain:
            result = predictor.predict_with_explanation(args.text)
            print(f"\n📝 Text     : {result['text']}")
            print(f"🏷️  Label    : {result['label'].upper()}")
            if 'confidence' in result:
                print(f"📊 Confidence: {result['confidence']}")
            if 'top_features' in result:
                print(f"\n🔍 Top influential words:")
                for f in result['top_features'][:10]:
                    sign = '✅' if f['direction'] == 'positive' else '❌'
                    print(f"   {sign} {f['word']:<20} score={f['score']:.4f}")
        else:
            result = predictor.predict(args.text)
            print(f"\n📝 Text  : {result['text']}")
            print(f"🏷️  Label : {result['label'].upper()}")
            if 'confidence' in result:
                print(f"📊 Confidence : {result['confidence']}")
    else:
        # Interactive mode
        print("\n🎯 Sentiment Analyzer (type 'quit' to exit)\n")
        while True:
            text = input("Enter review: ").strip()
            if text.lower() in ('quit', 'exit', 'q'):
                break
            if not text:
                continue
            result = predictor.predict(text)
            emoji = "😊" if result['label'] == 'positive' else "😞"
            conf = f" ({result['confidence']*100:.1f}%)" if 'confidence' in result else ""
            print(f"→ {emoji} {result['label'].upper()}{conf}\n")


if __name__ == '__main__':
    main()
