"""
Text Preprocessing Module for Sentiment Analysis
"""

import re
import string
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.tokenize import word_tokenize

# Download required NLTK data
def download_nltk_data():
    resources = ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger', 'punkt_tab']
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except Exception:
            pass

download_nltk_data()


class TextPreprocessor:
    """
    Comprehensive text preprocessing pipeline for sentiment analysis.
    
    Steps:
        1. Lowercase conversion
        2. HTML tag removal
        3. URL removal
        4. Punctuation removal
        5. Number removal (optional)
        6. Tokenization
        7. Stopword removal
        8. Lemmatization / Stemming
    """

    def __init__(self, remove_numbers=True, use_lemmatizer=True, custom_stopwords=None):
        self.remove_numbers = remove_numbers
        self.use_lemmatizer = use_lemmatizer
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        
        # Keep negation words — important for sentiment
        negation_words = {'not', 'no', 'never', 'neither', 'nobody', 'nothing',
                          'nowhere', 'nor', "don't", "didn't", "doesn't", "isn't",
                          "wasn't", "weren't", "hasn't", "haven't", "hadn't",
                          "won't", "wouldn't", "can't", "couldn't", "shouldn't"}
        self.stop_words -= negation_words

        if custom_stopwords:
            self.stop_words.update(custom_stopwords)

    def clean_text(self, text: str) -> str:
        """Apply full cleaning pipeline to raw text."""
        if not isinstance(text, str):
            return ""

        # Lowercase
        text = text.lower()

        # Remove HTML tags
        text = re.sub(r'<[^>]+>', ' ', text)

        # Remove URLs
        text = re.sub(r'http\S+|www\S+', ' ', text)

        # Expand contractions (basic)
        contractions = {
            "won't": "will not", "can't": "cannot", "n't": " not",
            "'re": " are", "'s": " is", "'d": " would",
            "'ll": " will", "'ve": " have", "'m": " am"
        }
        for pattern, replacement in contractions.items():
            text = text.replace(pattern, replacement)

        # Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))

        # Remove numbers
        if self.remove_numbers:
            text = re.sub(r'\d+', ' ', text)

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def tokenize(self, text: str) -> list:
        """Tokenize cleaned text."""
        return word_tokenize(text)

    def remove_stopwords(self, tokens: list) -> list:
        """Remove stopwords from token list."""
        return [t for t in tokens if t not in self.stop_words and len(t) > 1]

    def normalize(self, tokens: list) -> list:
        """Lemmatize or stem tokens."""
        if self.use_lemmatizer:
            return [self.lemmatizer.lemmatize(t) for t in tokens]
        return [self.stemmer.stem(t) for t in tokens]

    def preprocess(self, text: str) -> str:
        """Full preprocessing pipeline — returns cleaned string."""
        text = self.clean_text(text)
        tokens = self.tokenize(text)
        tokens = self.remove_stopwords(tokens)
        tokens = self.normalize(tokens)
        return ' '.join(tokens)

    def preprocess_series(self, series: pd.Series) -> pd.Series:
        """Apply preprocessing to a pandas Series."""
        return series.apply(self.preprocess)
