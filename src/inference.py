"""
Inference Module — Load trained pipeline and predict on new text
"""

import os
import joblib
import numpy as np
from src.preprocessing import TextPreprocessor
from src.features import FeatureExtractor


class SentimentPredictor:
    """
    End-to-end predictor for sentiment analysis.

    Loads:
        - TextPreprocessor
        - FeatureExtractor (TF-IDF / vectorizer)
        - Trained classifier

    Usage:
        predictor = SentimentPredictor.load('models')
        result = predictor.predict("This movie was absolutely amazing!")
        results = predictor.predict_batch(["Great!", "Terrible."])
    """

    def __init__(self, preprocessor, feature_extractor, model):
        self.preprocessor = preprocessor
        self.feature_extractor = feature_extractor
        self.model = model

    def predict(self, text: str) -> dict:
        """
        Predict sentiment for a single text.

        Returns:
            {
                'text'      : original text,
                'clean_text': preprocessed text,
                'label'     : 'positive' | 'negative',
                'sentiment' : 1 | 0,
                'confidence': float (if probabilities available)
            }
        """
        clean = self.preprocessor.preprocess(text)
        X = self.feature_extractor.transform([clean])
        pred = self.model.predict(X)[0]

        result = {
            'text': text,
            'clean_text': clean,
            'sentiment': int(pred),
            'label': 'positive' if pred == 1 else 'negative',
        }

        # Get confidence
        if hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(X)[0]
            result['confidence'] = round(float(max(proba)), 4)
            result['positive_prob'] = round(float(proba[1]), 4)
            result['negative_prob'] = round(float(proba[0]), 4)
        elif hasattr(self.model, 'decision_function'):
            score = self.model.decision_function(X)[0]
            result['decision_score'] = round(float(score), 4)

        return result

    def predict_batch(self, texts: list) -> list:
        """Predict sentiment for a list of texts."""
        return [self.predict(t) for t in texts]

    def predict_with_explanation(self, text: str, top_n: int = 10) -> dict:
        """
        Predict and return top influential words (TF-IDF only).
        """
        result = self.predict(text)

        try:
            clean = result['clean_text']
            X = self.feature_extractor.transform([clean])
            feature_names = self.feature_extractor.get_feature_names()

            if hasattr(self.model, 'coef_'):
                coef = self.model.coef_[0] if self.model.coef_.ndim > 1 else self.model.coef_
                scores = X.toarray()[0] * coef
                top_idx = np.argsort(np.abs(scores))[-top_n:][::-1]
                result['top_features'] = [
                    {
                        'word': feature_names[i],
                        'score': round(float(scores[i]), 4),
                        'direction': 'positive' if scores[i] > 0 else 'negative'
                    }
                    for i in top_idx if scores[i] != 0
                ]
        except Exception:
            pass

        return result

    def save(self, path: str = 'models'):
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.preprocessor, os.path.join(path, 'preprocessor.pkl'))
        self.feature_extractor.save(path)
        joblib.dump(self.model, os.path.join(path, 'classifier.pkl'))
        print(f"💾 Predictor saved to '{path}'")

    @classmethod
    def load(cls, path: str = 'models'):
        preprocessor = joblib.load(os.path.join(path, 'preprocessor.pkl'))
        feature_extractor = FeatureExtractor.load(path)
        model = joblib.load(os.path.join(path, 'classifier.pkl'))
        print(f"✅ Predictor loaded from '{path}'")
        return cls(preprocessor, feature_extractor, model)
