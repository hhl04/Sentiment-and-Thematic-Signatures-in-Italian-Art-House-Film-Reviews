"""
film_data.py
------------
Film-tagged reviews for multiclass film identification.

The standard aclImdb layout has no per-review film title. For real experiments,
curate a CSV (see ``load_film_reviews_csv``). For development and smoke tests,
``generate_film_review_dataset`` builds a synthetic corpus with distinctive
per-film tokens and an official-style train/test column.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Final film lists for the project (edit as your curated set stabilizes).
FILMS_SORRENTINO = [
    "La grande bellezza (The Great Beauty)",
    "Il divo",
    "This Must Be the Place",
    "Youth",
    "Loro",
    "The Hand of God",
    "The Young Pope (series)",
]

FILMS_COMPARISON = [
    "Call Me by Your Name",
    "Cinema Paradiso",
    "The Conformist",
    "La dolce vita",
    "Il Postino",
]

# Distinctive tokens mixed into synthetic reviews (expand when curating real data).
_FILM_MARKERS = {
    "La grande bellezza (The Great Beauty)": [
        "jep", "rome", "villa", "decadence", "aesthetic", "terrace", "party",
        "swimming", "beauty", "gambardella",
    ],
    "Il divo": ["andreotti", "power", "rome", "political", "chronic", "giulio"],
    "This Must Be the Place": ["cheyenne", "david", "byrne", "america", "search", "father"],
    "Youth": ["spa", "alps", "composer", "fred", "mick", "hotel", "retreat"],
    "Loro": ["silvio", "berlusconi", "parties", "estate", "power", "excess"],
    "The Hand of God": ["naples", "maradona", "family", "loss", "memory", "sorrentino"],
    "The Young Pope (series)": ["vatican", "lenny", "pope", "faith", "church", "series"],
    "Call Me by Your Name": ["crema", "elio", "oliver", "summer", "italy", "peach"],
    "Cinema Paradiso": ["projectionist", "theater", "toto", "nostalgia", "sicily", "film"],
    "The Conformist": ["fascism", "marcello", "paris", "bertolucci", "political"],
    "La dolce vita": ["marcello", "fellini", "paparazzi", "rome", "nightlife", "anita"],
    "Il Postino": ["neruda", "island", "poetry", "postman", "letters", "chile"],
}

_GENERIC = [
    "the film", "the movie", "the director", "the story", "the scene",
    "the acting", "the cinematography", "the ending", "the audience",
    "felt", "seemed", "remarkable", "moving", "powerful", "beautiful",
]


def _sentence_for_film(film: str, rng: random.Random) -> str:
    markers = _FILM_MARKERS.get(film, ["film", "story", "director"])
    m = rng.choice(markers)
    g1, g2 = rng.choice(_GENERIC), rng.choice(_GENERIC)
    templates = [
        f"{g1.capitalize()} connects to {m} in ways that stayed with me.",
        f"The use of {m} here defines the tone throughout.",
        f"Compared with other work, {m} stands out as the emotional core.",
        f"Audiences who appreciate {m} will find a lot to discuss.",
    ]
    return rng.choice(templates)


def generate_film_review_dataset(
    n_per_film: int = 350,
    sentences_range: tuple[int, int] = (4, 10),
    seed: int = 42,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Synthetic multiclass reviews: one row per review with ``film_title``, ``label``, ``split``.

    Class sizes are balanced by construction. Replace with CSV curation for real results.
    """
    rng = random.Random(seed)
    films = [f for f in FILMS_SORRENTINO + FILMS_COMPARISON if f in _FILM_MARKERS]
    if not films:
        raise RuntimeError("No films with marker vocabulary; check _FILM_MARKERS keys.")

    rows = []
    for film in films:
        for _ in range(n_per_film):
            n_s = rng.randint(*sentences_range)
            parts = [_sentence_for_film(film, rng) for _ in range(n_s)]
            # Cross-film noise: mention another film's marker occasionally
            if rng.random() < 0.12:
                other = rng.choice([f for f in films if f != film])
                parts.append(_sentence_for_film(other, rng))
            text = " ".join(parts)
            rows.append({"text": text, "film_title": film})

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    le = LabelEncoder()
    df["label"] = le.fit_transform(df["film_title"])
    class_names = list(le.classes_)

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df["label"],
    )
    train_df = train_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    test_df["split"] = "test"
    out = pd.concat([train_df, test_df], axis=0).reset_index(drop=True)
    return out, class_names


def load_film_reviews_csv(
    path: str | Path,
    text_col: str = "text",
    film_col: str = "film_title",
    split_col: str = "split",
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Load curated film-tagged reviews from CSV.

    Required columns: ``text_col``, ``film_col``.
    Optional: ``split_col`` with values ``train`` / ``test``. If missing, a stratified
    random split is added (does not write back to disk).
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Film CSV not found: {p}")

    df = pd.read_csv(p)
    for col in (text_col, film_col):
        if col not in df.columns:
            raise ValueError(f"CSV must contain column '{col}'. Found: {list(df.columns)}")

    df = df.dropna(subset=[text_col, film_col]).copy()
    le = LabelEncoder()
    df["label"] = le.fit_transform(df[film_col].astype(str))
    class_names = list(le.classes_)

    if split_col in df.columns:
        # Normalize common variants
        s = df[split_col].astype(str).str.lower().str.strip()
        df["split"] = s.replace({"val": "train", "dev": "train"})
        invalid = ~df["split"].isin(["train", "test"])
        if invalid.any():
            bad = df.loc[invalid, split_col].unique().tolist()
            raise ValueError(
                f"split column must be 'train' or 'test' (after normalization). Unknown: {bad[:10]}"
            )
    else:
        train_df, test_df = train_test_split(
            df,
            test_size=test_size,
            random_state=seed,
            stratify=df["label"],
        )
        train_df = train_df.copy()
        test_df = test_df.copy()
        train_df["split"] = "train"
        test_df["split"] = "test"
        df = pd.concat([train_df, test_df], axis=0).reset_index(drop=True)

    counts = df.groupby(film_col).size()
    small = counts[counts < 5]
    if len(small):
        print("Warning: some films have very few reviews (<5):", small.to_dict())

    return df, class_names
