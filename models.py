"""
models.py
---------
Model definitions, training, and hyperparameter tuning.
Implements: Logistic Regression, Multinomial Naive Bayes, Linear SVM.
Each function returns a fitted model.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV


def _cv_f1_scoring(y) -> str:
    """Use macro-F1 for multiclass; binary F1 for two-class problems."""
    n_classes = len(np.unique(y))
    return "f1_macro" if n_classes > 2 else "f1"


def train_logistic_regression(
    X_train, y_train, tune: bool = True, cv: int = 5, seed: int = 42
):
    """
    Train Logistic Regression with optional hyperparameter tuning.

    Parameters
    ----------
    X_train : sparse matrix
    y_train : array-like
    tune : bool — whether to run GridSearchCV over regularization strength
    cv : int — number of CV folds
    seed : int

    Returns
    -------
    model : fitted LogisticRegression (or best estimator from GridSearch)
    best_params : dict or None
    """
    n_classes = len(np.unique(y_train))
    solver = "liblinear" if n_classes == 2 else "lbfgs"
    max_iter = 1000 if n_classes == 2 else 2000

    if tune:
        scoring = _cv_f1_scoring(y_train)
        param_grid = {"C": [0.01, 0.1, 1.0, 10.0]}
        grid = GridSearchCV(
            LogisticRegression(max_iter=max_iter, random_state=seed, solver=solver),
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )
        grid.fit(X_train, y_train)
        print(f"[LogReg] Best C={grid.best_params_['C']}, CV {scoring}={grid.best_score_:.4f}")
        return grid.best_estimator_, grid.best_params_
    else:
        model = LogisticRegression(max_iter=max_iter, random_state=seed, solver=solver)
        model.fit(X_train, y_train)
        return model, None


def train_naive_bayes(X_train, y_train, tune: bool = True, cv: int = 5):
    """
    Train Multinomial Naive Bayes with optional alpha tuning.

    Returns
    -------
    model : fitted MultinomialNB
    best_params : dict or None
    """
    if tune:
        scoring = _cv_f1_scoring(y_train)
        param_grid = {"alpha": [0.01, 0.1, 0.5, 1.0, 2.0]}
        grid = GridSearchCV(
            MultinomialNB(),
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )
        grid.fit(X_train, y_train)
        print(f"[NB]     Best alpha={grid.best_params_['alpha']}, CV {scoring}={grid.best_score_:.4f}")
        return grid.best_estimator_, grid.best_params_
    else:
        model = MultinomialNB()
        model.fit(X_train, y_train)
        return model, None


def train_linear_svm(X_train, y_train, tune: bool = True, cv: int = 5, seed: int = 42):
    """
    Train Linear SVM with optional C tuning.

    Returns
    -------
    model : fitted LinearSVC
    best_params : dict or None
    """
    if tune:
        scoring = _cv_f1_scoring(y_train)
        param_grid = {"C": [0.01, 0.1, 1.0, 10.0]}
        grid = GridSearchCV(
            LinearSVC(max_iter=2000, random_state=seed),
            param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )
        grid.fit(X_train, y_train)
        print(f"[SVM]    Best C={grid.best_params_['C']}, CV {scoring}={grid.best_score_:.4f}")
        return grid.best_estimator_, grid.best_params_
    else:
        model = LinearSVC(max_iter=2000, random_state=seed)
        model.fit(X_train, y_train)
        return model, None


def get_top_features(model, vectorizer, n: int = 15) -> dict:
    """
    Extract top-n most predictive features for each class.

    Parameters
    ----------
    model : fitted model with `coef_` attribute
    vectorizer : fitted TfidfVectorizer
    n : int — number of top features per class

    Returns
    -------
    dict with keys 'positive' and 'negative', each a list of (word, weight) tuples
    """
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_.flatten()

    top_pos_idx = np.argsort(coefs)[-n:][::-1]
    top_neg_idx = np.argsort(coefs)[:n]

    return {
        "positive": list(zip(feature_names[top_pos_idx], coefs[top_pos_idx])),
        "negative": list(zip(feature_names[top_neg_idx], coefs[top_neg_idx])),
    }


def get_top_features_multiclass(model, vectorizer, class_names: list, n: int = 15) -> dict:
    """
    Top TF-IDF features per class for linear models with ``coef_`` of shape (n_classes, n_features).
    """
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = np.atleast_2d(np.asarray(model.coef_))
    if coefs.shape[0] != len(class_names):
        raise ValueError(
            f"coef_ has {coefs.shape[0]} rows but {len(class_names)} class names were given."
        )
    out = {}
    for i, name in enumerate(class_names):
        c = coefs[i]
        top_idx = np.argsort(np.abs(c))[-n:][::-1]
        out[str(name)] = list(zip(feature_names[top_idx], c[top_idx]))
    return out


if __name__ == "__main__":
    from data_loader import generate_synthetic_reviews
    from preprocessing import prepare_data

    df = generate_synthetic_reviews(2000)
    data = prepare_data(df)

    lr, lr_params = train_logistic_regression(data["X_train"], data["y_train"])
    nb, nb_params = train_naive_bayes(data["X_train"], data["y_train"])

    print(f"\nLogReg params: {lr_params}")
    print(f"NB params:     {nb_params}")
