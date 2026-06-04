"""
Model Training & Evaluation Module
Supports: Logistic Regression, Naive Bayes, SVM, Random Forest, Gradient Boosting
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve
)
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')


# ─── Model Registry ──────────────────────────────────────────────────────────

def get_models():
    return {
        'logistic_regression': LogisticRegression(
            C=1.0, max_iter=1000, solver='lbfgs', random_state=42
        ),
        'naive_bayes': ComplementNB(alpha=0.1),
        'linear_svm': LinearSVC(C=1.0, max_iter=2000, random_state=42),
        'random_forest': RandomForestClassifier(
            n_estimators=100, max_depth=20, random_state=42, n_jobs=-1
        ),
        'gradient_boosting': GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42
        )
    }


# ─── Trainer ─────────────────────────────────────────────────────────────────

class ModelTrainer:
    """
    Train, evaluate, and compare multiple classifiers.

    Usage:
        trainer = ModelTrainer(results_dir='results')
        trainer.train_all(X_train, y_train, X_test, y_test)
        trainer.plot_comparison()
    """

    def __init__(self, results_dir: str = 'results'):
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        self.models = get_models()
        self.results = {}
        self.trained_models = {}

    def train_single(self, name: str, model, X_train, y_train, X_test, y_test):
        """Train and evaluate a single model."""
        print(f"\n{'='*50}")
        print(f"  Training: {name.upper()}")
        print(f"{'='*50}")

        # Cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv,
                                    scoring='f1', n_jobs=-1)
        print(f"  CV F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        # Train on full training set
        model.fit(X_train, y_train)
        self.trained_models[name] = model

        # Predictions
        y_pred = model.predict(X_test)

        # Probabilities (for ROC-AUC)
        y_prob = None
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, 'decision_function'):
            y_prob = model.decision_function(X_test)

        # Metrics
        metrics = {
            'accuracy':  round(accuracy_score(y_test, y_pred), 4),
            'precision': round(precision_score(y_test, y_pred, average='binary'), 4),
            'recall':    round(recall_score(y_test, y_pred, average='binary'), 4),
            'f1':        round(f1_score(y_test, y_pred, average='binary'), 4),
            'cv_f1_mean': round(cv_scores.mean(), 4),
            'cv_f1_std':  round(cv_scores.std(), 4),
        }
        if y_prob is not None:
            metrics['roc_auc'] = round(roc_auc_score(y_test, y_prob), 4)

        self.results[name] = {
            'metrics': metrics,
            'y_pred': y_pred,
            'y_prob': y_prob
        }

        print(f"  Accuracy : {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall   : {metrics['recall']:.4f}")
        print(f"  F1-Score : {metrics['f1']:.4f}")
        if 'roc_auc' in metrics:
            print(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")

        return metrics

    def train_all(self, X_train, y_train, X_test, y_test):
        """Train all registered models and collect results."""
        for name, model in self.models.items():
            self.train_single(name, model, X_train, y_train, X_test, y_test)

        self._save_results()
        print("\n✅ All models trained successfully!")
        return self.get_leaderboard()

    def get_leaderboard(self):
        """Return a sorted DataFrame of model metrics."""
        rows = []
        for name, r in self.results.items():
            row = {'model': name}
            row.update(r['metrics'])
            rows.append(row)
        df = pd.DataFrame(rows).sort_values('f1', ascending=False)
        return df

    def get_best_model(self):
        """Return (name, model) of the best model by F1."""
        best = max(self.results, key=lambda k: self.results[k]['metrics']['f1'])
        return best, self.trained_models[best]

    def _save_results(self):
        path = os.path.join(self.results_dir, 'metrics.json')
        save_data = {k: v['metrics'] for k, v in self.results.items()}
        with open(path, 'w') as f:
            json.dump(save_data, f, indent=2)
        print(f"\n📊 Metrics saved to {path}")

    # ─── Plots ─────────────────────────────────────────────────────────────

    def plot_confusion_matrix(self, name: str, y_test, save: bool = True):
        y_pred = self.results[name]['y_pred']
        cm = confusion_matrix(y_test, y_pred)

        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Negative', 'Positive'],
                    yticklabels=['Negative', 'Positive'], ax=ax)
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('Actual', fontsize=12)
        ax.set_title(f'Confusion Matrix — {name.replace("_", " ").title()}', fontsize=13)
        plt.tight_layout()

        if save:
            path = os.path.join(self.results_dir, f'confusion_matrix_{name}.png')
            plt.savefig(path, dpi=150)
            print(f"Saved: {path}")
        plt.show()

    def plot_roc_curves(self, y_test, save: bool = True):
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = plt.cm.tab10.colors

        for i, (name, r) in enumerate(self.results.items()):
            if r['y_prob'] is not None:
                fpr, tpr, _ = roc_curve(y_test, r['y_prob'])
                auc = r['metrics'].get('roc_auc', 0)
                ax.plot(fpr, tpr, color=colors[i % 10],
                        label=f"{name.replace('_', ' ').title()} (AUC={auc:.3f})", lw=2)

        ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random Classifier')
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curves — All Models', fontsize=14)
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(alpha=0.3)
        plt.tight_layout()

        if save:
            path = os.path.join(self.results_dir, 'roc_curves.png')
            plt.savefig(path, dpi=150)
            print(f"Saved: {path}")
        plt.show()

    def plot_comparison(self, save: bool = True):
        df = self.get_leaderboard()
        metrics = ['accuracy', 'precision', 'recall', 'f1']
        available = [m for m in metrics if m in df.columns]

        x = np.arange(len(df))
        width = 0.2
        fig, ax = plt.subplots(figsize=(12, 6))
        colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']

        for i, metric in enumerate(available):
            ax.bar(x + i * width, df[metric], width,
                   label=metric.capitalize(), color=colors[i], alpha=0.85)

        ax.set_xticks(x + width * (len(available) - 1) / 2)
        ax.set_xticklabels([m.replace('_', '\n') for m in df['model']], fontsize=9)
        ax.set_ylim(0.5, 1.05)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Model Performance Comparison', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()

        if save:
            path = os.path.join(self.results_dir, 'model_comparison.png')
            plt.savefig(path, dpi=150)
            print(f"Saved: {path}")
        plt.show()

    def print_classification_report(self, name: str, y_test):
        y_pred = self.results[name]['y_pred']
        print(f"\n{'='*50}")
        print(f"Classification Report — {name.upper()}")
        print('='*50)
        print(classification_report(y_test, y_pred,
                                     target_names=['Negative', 'Positive']))

    def save_best_model(self, path: str = 'models'):
        os.makedirs(path, exist_ok=True)
        name, model = self.get_best_model()
        model_path = os.path.join(path, f'best_model_{name}.pkl')
        joblib.dump(model, model_path)
        print(f"\n💾 Best model ({name}) saved to {model_path}")
        return model_path
