"""
neural_net.py
-------------
Feedforward classifier on TF-IDF via dimensionality reduction + MLPClassifier.

``MLPClassifier`` expects dense input; we chain ``TruncatedSVD`` on the sparse
TF-IDF matrix so full IMDb-scale bags-of-words fit in memory.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline


def _mlp_cv_scoring(y) -> str:
    return "f1_macro" if len(np.unique(y)) > 2 else "f1"


def _default_n_components(X_train) -> int:
    n_features = X_train.shape[1]
    n_samples = X_train.shape[0]
    return int(max(2, min(500, n_features - 1, max(n_samples - 1, 2))))


def train_mlp_tfidf(
    X_train,
    y_train,
    tune: bool = True,
    cv: int = 3,
    seed: int = 42,
    n_components: int | None = None,
):
    """
    Fit ``TruncatedSVD`` + ``MLPClassifier`` pipeline on sparse TF-IDF features.

    Returns
    -------
    model : fitted Pipeline
    best_params : dict or None
    """
    n_comp = n_components if n_components is not None else _default_n_components(X_train)

    pipeline = Pipeline(
        [
            ("svd", TruncatedSVD(n_components=n_comp, random_state=seed)),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(256, 128),
                    activation="relu",
                    max_iter=120,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=12,
                    random_state=seed,
                ),
            ),
        ]
    )

    if tune:
        scoring = _mlp_cv_scoring(y_train)
        param_grid = {
            "mlp__hidden_layer_sizes": [(128, 64), (256, 128)],
            "mlp__alpha": [1e-4, 1e-3],
        }
        grid = GridSearchCV(
            pipeline,
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )
        grid.fit(X_train, y_train)
        print(f"[MLP+SVD] Best params={grid.best_params_}, CV {scoring}={grid.best_score_:.4f}")
        return grid.best_estimator_, grid.best_params_

    pipeline.fit(X_train, y_train)
    return pipeline, None
