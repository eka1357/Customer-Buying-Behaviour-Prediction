"""
src/nlp_preprocessing.py
-------------------------
Full NLP pipeline for unstructured customer review text.

Pipeline stages
---------------
1.  Normalisation       — lowercase, unicode normalisation, punctuation removal
2.  Tokenisation        — word-level tokenisation via NLTK
3.  Stop-word removal   — English stopwords + custom airline domain stops
4.  Lemmatisation       — WordNetLemmatizer
5.  Vectorisation       — TF-IDF (with optional bigrams) → sparse matrix
6.  Sentiment scoring   — VADER compound score + TextBlob polarity/subjectivity
7.  Readability         — word count, avg word length, exclamation count
8.  Aspect extraction   — keyword-based tagging of mentioned service dimensions

All steps are implemented as standalone functions so notebooks can call them
individually, and as a single `run_nlp_pipeline()` convenience wrapper.
"""

import re
import string
import unicodedata
import logging
from typing import Optional

import pandas as pd
import numpy as np

# NLTK — download required corpora on first run
import nltk
for resource in ["punkt", "stopwords", "wordnet", "averaged_perceptron_tagger"]:
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

STOPWORDS_EN = set(stopwords.words("english"))
AIRLINE_STOPS = {
    "flight", "airline", "airways", "british", "plane", "airport",
    "travel", "trip", "journey", "flew", "fly", "flying",
}
ALL_STOPS = STOPWORDS_EN | AIRLINE_STOPS

LEMMATIZER = WordNetLemmatizer()
VADER      = SentimentIntensityAnalyzer()

# Service dimension keywords for aspect extraction
ASPECT_KEYWORDS = {
    "seat_comfort":   ["seat", "legroom", "comfortable", "cramped", "space", "recline"],
    "cabin_crew":     ["crew", "staff", "service", "attendant", "friendly", "rude", "helpful"],
    "food_quality":   ["food", "meal", "drink", "beverage", "snack", "catering", "dinner"],
    "entertainment":  ["entertainment", "screen", "movie", "wifi", "headphones", "music"],
    "punctuality":    ["delay", "late", "time", "punctual", "departure", "arrival", "schedule"],
    "value":          ["price", "value", "expensive", "cheap", "cost", "worth", "money"],
    "boarding":       ["boarding", "gate", "queue", "checkin", "check-in", "lounge"],
}


# ── Stage 1: Text Normalisation ───────────────────────────────────────────────

def normalise_text(text: str) -> str:
    """
    Clean raw review text.

    - Strip HTML entities and tags
    - Normalise unicode (NFKD)
    - Lowercase
    - Remove URLs and email addresses
    - Remove punctuation except apostrophes (for contractions)
    - Collapse multiple whitespace
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # Normalise unicode
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")

    # Remove HTML
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs and emails
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)

    # Lowercase
    text = text.lower()

    # Remove punctuation (keep apostrophes for contractions)
    text = re.sub(r"[^\w\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ── Stage 2 & 3: Tokenisation + Stop-word Removal ────────────────────────────

def tokenise(text: str, remove_stops: bool = True,
             min_token_len: int = 2) -> list[str]:
    """
    Tokenise normalised text and optionally remove stop words.

    Returns
    -------
    list[str]  of tokens.
    """
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha() and len(t) >= min_token_len]
    if remove_stops:
        tokens = [t for t in tokens if t not in ALL_STOPS]
    return tokens


# ── Stage 4: Lemmatisation ────────────────────────────────────────────────────

def lemmatise(tokens: list[str]) -> list[str]:
    """Apply WordNet lemmatisation to a list of tokens."""
    return [LEMMATIZER.lemmatize(t) for t in tokens]


def preprocess_text(text: str) -> str:
    """
    Full text preprocessing: normalise → tokenise → lemmatise.
    Returns a single cleaned string ready for vectorisation.
    """
    norm   = normalise_text(text)
    tokens = tokenise(norm, remove_stops=True)
    lemmas = lemmatise(tokens)
    return " ".join(lemmas)


# ── Stage 5: TF-IDF Vectorisation ────────────────────────────────────────────

def build_tfidf_vectoriser(
    texts: pd.Series,
    max_features: int = 1000,
    ngram_range: tuple = (1, 2),
    min_df: int = 2,
    max_df: float = 0.90,
) -> tuple[TfidfVectorizer, np.ndarray]:
    """
    Fit a TF-IDF vectoriser and return the fitted vectoriser + feature matrix.

    Parameters
    ----------
    texts       : Series of preprocessed review strings
    max_features: vocabulary size cap
    ngram_range : (1,1) unigrams only; (1,2) unigrams + bigrams
    min_df      : ignore terms in fewer than min_df documents
    max_df      : ignore terms in more than max_df fraction of documents

    Returns
    -------
    (TfidfVectorizer, sparse matrix of shape [n_docs, max_features])
    """
    vectoriser = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=True,          # log(1+tf) dampens frequency
        strip_accents="unicode",
    )
    matrix = vectoriser.fit_transform(texts.fillna(""))
    logger.info(
        "TF-IDF matrix: %d docs × %d features (ngrams=%s)",
        matrix.shape[0], matrix.shape[1], ngram_range,
    )
    return vectoriser, matrix


def get_top_tfidf_terms(vectoriser: TfidfVectorizer,
                        matrix, n: int = 20) -> pd.Series:
    """Return the n terms with highest mean TF-IDF score across all documents."""
    mean_scores = np.asarray(matrix.mean(axis=0)).flatten()
    vocab_inv   = {v: k for k, v in vectoriser.vocabulary_.items()}
    return (
        pd.Series(mean_scores, index=[vocab_inv[i] for i in range(len(mean_scores))])
        .sort_values(ascending=False)
        .head(n)
    )


# ── Stage 6: Sentiment Scoring ────────────────────────────────────────────────

def score_vader(text: str) -> dict:
    """
    Run VADER sentiment analysis.

    Returns
    -------
    dict with keys: vader_neg, vader_neu, vader_pos, vader_compound
    """
    if not isinstance(text, str) or not text.strip():
        return {"vader_neg": 0.0, "vader_neu": 0.0, "vader_pos": 0.0, "vader_compound": 0.0}
    scores = VADER.polarity_scores(text)
    return {
        "vader_neg":      round(scores["neg"],  4),
        "vader_neu":      round(scores["neu"],  4),
        "vader_pos":      round(scores["pos"],  4),
        "vader_compound": round(scores["compound"], 4),
    }


def score_textblob(text: str) -> dict:
    """
    Run TextBlob sentiment analysis.

    Returns
    -------
    dict with keys: tb_polarity (−1 to +1), tb_subjectivity (0 to 1)
    """
    if not isinstance(text, str) or not text.strip():
        return {"tb_polarity": 0.0, "tb_subjectivity": 0.0}
    blob = TextBlob(text)
    return {
        "tb_polarity":     round(blob.sentiment.polarity,     4),
        "tb_subjectivity": round(blob.sentiment.subjectivity, 4),
    }


def classify_sentiment(compound: float) -> str:
    """Map VADER compound score to Positive / Neutral / Negative label."""
    if compound >= 0.05:
        return "Positive"
    elif compound <= -0.05:
        return "Negative"
    return "Neutral"


# ── Stage 7: Readability / Surface Features ──────────────────────────────────

def extract_surface_features(text: str) -> dict:
    """
    Compute lightweight text surface statistics.

    Features
    --------
    word_count, avg_word_len, exclamation_count,
    question_count, uppercase_ratio, unique_word_ratio
    """
    if not isinstance(text, str) or not text.strip():
        return {k: 0 for k in [
            "word_count", "avg_word_len", "exclamation_count",
            "question_count", "uppercase_ratio", "unique_word_ratio",
        ]}

    words = text.split()
    chars = [c for w in words for c in w]
    return {
        "word_count":        len(words),
        "avg_word_len":      round(sum(len(w) for w in words) / max(len(words), 1), 2),
        "exclamation_count": text.count("!"),
        "question_count":    text.count("?"),
        "uppercase_ratio":   round(sum(1 for c in chars if c.isupper()) / max(len(chars), 1), 4),
        "unique_word_ratio": round(len(set(w.lower() for w in words)) / max(len(words), 1), 4),
    }


# ── Stage 8: Aspect Extraction ───────────────────────────────────────────────

def extract_aspects(text: str) -> dict:
    """
    Binary flag for each service dimension mentioned in the review.

    Dimensions: seat_comfort, cabin_crew, food_quality, entertainment,
                punctuality, value, boarding
    """
    if not isinstance(text, str):
        return {f"mentions_{k}": 0 for k in ASPECT_KEYWORDS}

    text_lower = text.lower()
    return {
        f"mentions_{aspect}": int(any(kw in text_lower for kw in keywords))
        for aspect, keywords in ASPECT_KEYWORDS.items()
    }


# ── Pipeline Wrapper ──────────────────────────────────────────────────────────

def run_nlp_pipeline(df: pd.DataFrame,
                     text_col: str = "review_text") -> pd.DataFrame:
    """
    Apply the full NLP pipeline to a dataframe, adding all derived columns.

    New columns added
    -----------------
    clean_text, preprocessed_text,
    vader_neg, vader_neu, vader_pos, vader_compound,
    tb_polarity, tb_subjectivity, sentiment_label,
    word_count, avg_word_len, exclamation_count, question_count,
    uppercase_ratio, unique_word_ratio,
    mentions_seat_comfort, mentions_cabin_crew, mentions_food_quality,
    mentions_entertainment, mentions_punctuality, mentions_value, mentions_boarding

    Returns
    -------
    pd.DataFrame  with original columns + all NLP-derived columns.
    """
    df = df.copy()
    logger.info("Running NLP pipeline on %d rows...", len(df))

    df["clean_text"]        = df[text_col].apply(normalise_text)
    df["preprocessed_text"] = df["clean_text"].apply(preprocess_text)

    # VADER
    vader_df = df["clean_text"].apply(score_vader).apply(pd.Series)
    df       = pd.concat([df, vader_df], axis=1)

    # TextBlob
    tb_df = df["clean_text"].apply(score_textblob).apply(pd.Series)
    df    = pd.concat([df, tb_df], axis=1)

    # Sentiment label
    df["sentiment_label"] = df["vader_compound"].apply(classify_sentiment)

    # Surface features
    surf_df = df["clean_text"].apply(extract_surface_features).apply(pd.Series)
    df      = pd.concat([df, surf_df], axis=1)

    # Aspect extraction
    aspect_df = df["clean_text"].apply(extract_aspects).apply(pd.Series)
    df        = pd.concat([df, aspect_df], axis=1)

    logger.info("NLP pipeline complete. %d new columns added.", len(df.columns))
    return df
