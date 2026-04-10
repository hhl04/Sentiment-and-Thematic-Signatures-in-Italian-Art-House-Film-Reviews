"""
preprocessing.py
-----------------
Text cleaning and feature extraction pipeline.
- clean_text(): lowercases, strips HTML, removes punctuation/numbers.
- build_tfidf_features(): fits TF-IDF vectorizer and transforms text to feature matrices.
- prepare_data(): random stratified train/test split (e.g. synthetic sentiment).
- prepare_data_presplit(): use an existing split column (e.g. official IMDb train/test).
"""

import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


def clean_text(text: str) -> str:
    """
    Basic text preprocessing:
      1. Lowercase
      2. Strip HTML tags
      3. Remove non-alphabetic characters
      4. Collapse whitespace
    """
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)       # HTML tags
    text = re.sub(r"[^a-z\s]", " ", text)       # non-alpha
    text = re.sub(r"\s+", " ", text).strip()     # collapse whitespace
    return text


def build_tfidf_features(
    train_texts: pd.Series,
    test_texts: pd.Series,
    max_features: int = 10000,
    ngram_range: tuple = (1, 2),
    max_df: float = 0.95,
    min_df: int = 2,
) -> tuple:
    """
    Fit a TF-IDF vectorizer on training text and transform both splits.

    Parameters
    ----------
    train_texts : pd.Series   — raw training review strings
    test_texts  : pd.Series   — raw testing review strings
    max_features : int         — vocabulary cap
    ngram_range : tuple        — (min_n, max_n) for n-grams
    max_df : float             — ignore terms with document frequency above this
    min_df : int               — ignore terms with document frequency below this

    Returns
    -------
    X_train : sparse matrix
    X_test  : sparse matrix
    vectorizer : fitted TfidfVectorizer
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        max_df=max_df,
        min_df=min_df,
        stop_words="english",
        sublinear_tf=True,
    )

    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    print(f"TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}")
    print(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")

    return X_train, X_test, vectorizer


def prepare_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
    max_features: int = 10000,
    ngram_range: tuple = (1, 2),
) -> dict:
    """
    End-to-end data preparation: clean → split → vectorize.

    Parameters
    ----------
    df : pd.DataFrame with columns ['text', 'label']
    test_size : float
    seed : int
    max_features : int
    ngram_range : tuple

    Returns
    -------
    dict with keys: X_train, X_test, y_train, y_test, vectorizer,
                    train_texts_clean, test_texts_clean
    """
    # Clean
    df = df.copy()
    df["text_clean"] = df["text"].apply(clean_text)

    # Split
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["label"]
    )

    # Vectorize
    X_train, X_test, vectorizer = build_tfidf_features(
        train_df["text_clean"],
        test_df["text_clean"],
        max_features=max_features,
        ngram_range=ngram_range,
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": train_df["label"].values,
        "y_test": test_df["label"].values,
        "vectorizer": vectorizer,
        "train_texts_clean": train_df["text_clean"].values,
        "test_texts_clean": test_df["text_clean"].values,
    }


def prepare_data_presplit(
    df: pd.DataFrame,
    split_col: str = "split",
    train_value: str = "train",
    test_value: str = "test",
    label_col: str = "label",
    max_features: int = 10000,
    ngram_range: tuple = (1, 2),
) -> dict:
    """
    Clean text, then use an existing train/test column (e.g. official IMDb split).

    Expects ``split_col`` with values ``train_value`` / ``test_value``.
    """
    if split_col not in df.columns:
        raise ValueError(f"DataFrame must contain column '{split_col}' for presplit preparation.")

    df = df.copy()
    df["text_clean"] = df["text"].apply(clean_text)

    train_df = df[df[split_col] == train_value]
    test_df = df[df[split_col] == test_value]
    if len(train_df) == 0 or len(test_df) == 0:
        raise ValueError(
            f"No rows for train ('{train_value}') or test ('{test_value}') in column '{split_col}'."
        )

    X_train, X_test, vectorizer = build_tfidf_features(
        train_df["text_clean"],
        test_df["text_clean"],
        max_features=max_features,
        ngram_range=ngram_range,
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": train_df[label_col].values,
        "y_test": test_df[label_col].values,
        "vectorizer": vectorizer,
        "train_texts_clean": train_df["text_clean"].values,
        "test_texts_clean": test_df["text_clean"].values,
    }


if __name__ == "__main__":
    from data_loader import generate_synthetic_reviews

    df = generate_synthetic_reviews(2000)
    data = prepare_data(df)
    print(f"\nTrain size: {data['X_train'].shape[0]}")
    print(f"Test size:  {data['X_test'].shape[0]}")
