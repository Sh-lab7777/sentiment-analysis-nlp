# 🎬 Sentiment Analysis — NLP ML Project

Classify movie/product reviews as **Positive** or **Negative** using TF-IDF + multiple ML classifiers.

---

## 📁 Project Structure

```
sentiment_analysis/
├── src/
│   ├── preprocessing.py   # Text cleaning, tokenization, lemmatization
│   ├── features.py        # TF-IDF / BoW / LSA feature extraction
│   ├── models.py          # Train & evaluate 5 classifiers
│   ├── data_utils.py      # Dataset loading & splitting
│   └── inference.py       # Load model & predict on new text
├── data/                  # Place your CSV datasets here
├── models/                # Saved models (auto-created after training)
├── results/               # Plots & metrics (auto-created after training)
├── train.py               # 🚀 Main training script
├── predict.py             # 🔮 Prediction script
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/sentiment-analysis-nlp.git
cd sentiment-analysis-nlp
```

### 2. Create virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run

### Train with synthetic data (quick start)
```bash
python train.py
```

### Train with IMDb dataset (via NLTK)
```bash
python train.py --source imdb_nltk
```

### Train with your own CSV file
```bash
# CSV must have columns: 'review' and 'sentiment' (1=positive, 0=negative)
python train.py --source csv --csv_path data/your_reviews.csv
```

### Advanced options
```bash
python train.py --n_samples 10000 --method tfidf --max_features 80000 --ngram_max 2
```

---

## 🔮 Predict on New Text

### Single review
```bash
python predict.py "This movie was absolutely fantastic!"
```

### With explanation (top influential words)
```bash
python predict.py "Terrible film, waste of time." --explain
```

### Predict on a CSV file
```bash
python predict.py --file data/new_reviews.csv --col review
```

CSV prediction also detects common review and social export fields such as
`review_text`, `tweet_text`, `full_text`, `text`, `content`, `comment`, and
`message`. Blank rows are skipped before prediction.

```csv
tweet_text,rating
"The product worked perfectly",5
"The delivery was delayed",2
```

### Interactive mode
```bash
python predict.py
```

---

## 📊 Models Trained

| Model | Description |
|-------|-------------|
| Logistic Regression | Fast, interpretable baseline |
| Complement Naive Bayes | Great for text classification |
| Linear SVM | Strong performer on high-dim data |
| Random Forest | Ensemble tree-based model |
| Gradient Boosting | Boosted ensemble model |

---

## 📈 Output

After training, check the `results/` folder:
- `metrics.json` — all model scores
- `model_comparison.png` — bar chart comparison
- `roc_curves.png` — ROC curves for all models
- `confusion_matrix_<best_model>.png` — confusion matrix

---

## 🛠️ Tech Stack

- **Python 3.8+**
- **scikit-learn** — ML models, TF-IDF
- **NLTK** — tokenization, lemmatization, stopwords
- **pandas / numpy** — data handling
- **matplotlib / seaborn** — visualizations

---

## 📄 License

MIT License
