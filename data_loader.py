"""
data_loader.py
--------------
Handles loading and splitting the movie review dataset.
- load_imdb_dataset(): loads the real IMDb Large Movie Review Dataset from disk.
- generate_synthetic_reviews(): creates synthetic review text for preliminary testing.
"""

import os
import re
import random
import numpy as np
import pandas as pd
from pathlib import Path


# ── Vocabulary pools for synthetic generation ────────────────────────────
_POS_WORDS = [
    "masterpiece", "brilliant", "stunning", "captivating", "beautiful",
    "moving", "powerful", "excellent", "superb", "remarkable", "wonderful",
    "fantastic", "engaging", "compelling", "elegant", "poetic", "profound",
    "touching", "mesmerizing", "riveting", "flawless", "genius", "inspired",
    "unforgettable", "heartfelt", "delightful", "impressive", "extraordinary",
    "magnificent", "spectacular", "absorbing", "authentic", "gripping",
]

_NEG_WORDS = [
    "terrible", "boring", "awful", "disappointing", "dull", "weak",
    "mediocre", "pretentious", "confusing", "slow", "tedious", "lifeless",
    "unoriginal", "forgettable", "bland", "shallow", "flat", "pointless",
    "overrated", "incoherent", "clumsy", "irritating", "uninspired",
    "predictable", "tiresome", "hollow", "dreadful", "laughable", "painful",
]

_NEUTRAL_PHRASES = [
    "the film", "this movie", "the director", "the cinematography",
    "the story", "the plot", "the acting", "the characters",
    "the screenplay", "the narrative", "the pacing", "the score",
    "the visuals", "the dialogue", "the ending", "the performance",
    "the audience", "the scene", "the atmosphere", "the tone",
]

_CONNECTORS = [
    "is", "was", "felt", "seemed", "appeared", "remains",
    "proves to be", "turns out to be", "can only be described as",
]

_FILLERS = [
    "I think", "In my opinion", "Overall", "Honestly",
    "Without a doubt", "To be fair", "Admittedly", "Clearly",
    "Unfortunately", "Fortunately", "Surprisingly", "Notably",
]


def _make_sentence(sentiment: str, rng: random.Random) -> str:
    """Generate one synthetic review sentence with a given sentiment."""
    subject = rng.choice(_NEUTRAL_PHRASES)
    connector = rng.choice(_CONNECTORS)
    pool = _POS_WORDS if sentiment == "positive" else _NEG_WORDS

    # Occasionally add a filler at the start
    prefix = f"{rng.choice(_FILLERS)}, " if rng.random() < 0.3 else ""
    # Occasionally inject a second adjective
    if rng.random() < 0.4:
        adj = f"{rng.choice(pool)} and {rng.choice(pool)}"
    else:
        adj = rng.choice(pool)

    return f"{prefix}{subject} {connector} {adj}."


def generate_synthetic_reviews(
    n_samples: int = 2000,
    sentences_range: tuple = (3, 8),
    noise_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic movie reviews for preliminary model testing.

    Parameters
    ----------
    n_samples : int
        Total number of reviews (split evenly between pos/neg).
    sentences_range : tuple
        (min, max) sentences per review.
    noise_ratio : float
        Fraction of sentences from the opposite sentiment (adds difficulty).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame with columns ['text', 'sentiment', 'label']
    """
    rng = random.Random(seed)
    reviews, sentiments, labels = [], [], []

    for i in range(n_samples):
        sent = "positive" if i < n_samples // 2 else "negative"
        n_sents = rng.randint(*sentences_range)
        sents = []
        for _ in range(n_sents):
            # Inject noise: some sentences from opposite class
            if rng.random() < noise_ratio:
                opp = "negative" if sent == "positive" else "positive"
                sents.append(_make_sentence(opp, rng))
            else:
                sents.append(_make_sentence(sent, rng))
        reviews.append(" ".join(sents))
        sentiments.append(sent)
        labels.append(1 if sent == "positive" else 0)

    df = pd.DataFrame({"text": reviews, "sentiment": sentiments, "label": labels})
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def load_imdb_dataset(data_dir: str) -> pd.DataFrame:
    """
    Load the real IMDb Large Movie Review Dataset from disk.

    Expected directory structure (after extraction):
        data_dir/
            train/
                pos/  (*.txt)
                neg/  (*.txt)
            test/
                pos/  (*.txt)
                neg/  (*.txt)

    Returns
    -------
    pd.DataFrame with columns ['text', 'sentiment', 'label', 'split']
    """
    records = []
    data_path = Path(data_dir)

    for split in ["train", "test"]:
        for sentiment in ["pos", "neg"]:
            folder = data_path / split / sentiment
            if not folder.exists():
                raise FileNotFoundError(f"Expected folder not found: {folder}")
            label = 1 if sentiment == "pos" else 0
            for fpath in sorted(folder.glob("*.txt")):
                text = fpath.read_text(encoding="utf-8", errors="replace")
                records.append({
                    "text": text,
                    "sentiment": "positive" if label == 1 else "negative",
                    "label": label,
                    "split": split,
                })

    df = pd.DataFrame(records)
    print(f"Loaded {len(df)} reviews from {data_dir}")
    print(f"  Train: {(df['split']=='train').sum()}, Test: {(df['split']=='test').sum()}")
    print(f"  Positive: {(df['label']==1).sum()}, Negative: {(df['label']==0).sum()}")
    return df


if __name__ == "__main__":
    df = generate_synthetic_reviews(n_samples=2000)
    print(f"Generated {len(df)} synthetic reviews")
    print(df.head())
    print(f"\nLabel distribution:\n{df['label'].value_counts()}")
