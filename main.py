"""
main.py
-------
Orchestrates sentiment (binary) and film (multiclass) pipelines.

Sentiment + IMDb: uses the official train/test split from the loader (``split`` column).
Sentiment + synthetic: random stratified split.

Models: Logistic Regression, Multinomial Naive Bayes, Linear SVM, MLP (TruncatedSVD + MLPClassifier).

Usage
-----
    python main.py                                    # synthetic sentiment, random split
    python main.py --data_dir ./aclImdb               # full IMDb, official split
    python main.py --task film                        # synthetic film multiclass
    python main.py --task film --film_csv path.csv    # curated film CSV
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from data_loader import generate_synthetic_reviews, load_imdb_dataset
from evaluate import (
    compute_metrics,
    plot_coefficient_heatmap,
    plot_confusion_matrices,
    plot_metrics_comparison,
    plot_top_features,
    plot_top_features_multiclass,
    print_report,
)
from film_data import generate_film_review_dataset, load_film_reviews_csv
from models import (
    get_top_features,
    get_top_features_multiclass,
    train_linear_svm,
    train_logistic_regression,
    train_naive_bayes,
)
from neural_net import train_mlp_tfidf
from preprocessing import prepare_data, prepare_data_presplit


def _metrics_json_ready(metrics_dict: dict) -> dict:
    out = {}
    for model_name, m in metrics_dict.items():
        out[model_name] = {k: (float(v) if isinstance(v, (np.floating, float, np.integer, int)) else v) for k, v in m.items()}
    return out


def run_sentiment_pipeline(data_dir: str | None, output_dir: str, max_features: int = 10000):
    os.makedirs(output_dir, exist_ok=True)

    use_official_split = False
    if data_dir and os.path.isdir(data_dir):
        print("Loading IMDb dataset from disk (official train/test split)...")
        df = load_imdb_dataset(data_dir)
        use_official_split = True
    else:
        print("Generating synthetic review data (random stratified train/test split)...")
        df = generate_synthetic_reviews(n_samples=2000, seed=42)

    print(f"\nDataset shape: {df.shape}")
    print(f"Label distribution:\n{df['label'].value_counts().to_string()}")

    print("\n--- Preprocessing & Feature Extraction ---")
    if use_official_split:
        data = prepare_data_presplit(
            df,
            split_col="split",
            train_value="train",
            test_value="test",
            label_col="label",
            max_features=max_features,
            ngram_range=(1, 2),
        )
    else:
        data = prepare_data(
            df,
            test_size=0.2,
            seed=42,
            max_features=max_features,
            ngram_range=(1, 2),
        )

    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    vectorizer = data["vectorizer"]

    print(f"Training samples: {X_train.shape[0]}")
    print(f"Test samples:     {X_test.shape[0]}")
    print(f"Feature dim:      {X_train.shape[1]}")

    cv = 3 if X_train.shape[0] > 15000 else 5

    print("\n--- Training Models ---")
    lr_model, _ = train_logistic_regression(X_train, y_train, tune=True, cv=cv)
    nb_model, _ = train_naive_bayes(X_train, y_train, tune=True, cv=cv)
    svm_model, _ = train_linear_svm(X_train, y_train, tune=True, cv=cv)
    mlp_model, _ = train_mlp_tfidf(X_train, y_train, tune=True, cv=min(cv, 3))

    lr_preds = lr_model.predict(X_test)
    nb_preds = nb_model.predict(X_test)
    svm_preds = svm_model.predict(X_test)
    mlp_preds = mlp_model.predict(X_test)

    print("\n--- Evaluation (held-out test set) ---")
    metrics_dict = {
        "Logistic Regression": compute_metrics(y_test, lr_preds),
        "Multinomial Naive Bayes": compute_metrics(y_test, nb_preds),
        "Linear SVM": compute_metrics(y_test, svm_preds),
        "MLP (SVD features)": compute_metrics(y_test, mlp_preds),
    }

    print_report(y_test, lr_preds, "Logistic Regression")
    print_report(y_test, nb_preds, "Multinomial Naive Bayes")
    print_report(y_test, svm_preds, "Linear SVM")
    print_report(y_test, mlp_preds, "MLP (SVD + MLP)")

    print(f"\n{'Model':<28} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}  (avg={metrics_dict['Logistic Regression']['average']})")
    print("-" * 78)
    for name, m in metrics_dict.items():
        print(f"{name:<28} {m['accuracy']:>10.4f} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1']:>10.4f}")

    print("\n--- Visualizations ---")
    plot_confusion_matrices(
        {
            "Logistic Regression": (y_test, lr_preds),
            "Naive Bayes": (y_test, nb_preds),
            "Linear SVM": (y_test, svm_preds),
            "MLP": (y_test, mlp_preds),
        },
        save_path=os.path.join(output_dir, "confusion_matrices.png"),
        class_names=["Negative", "Positive"],
        title="Sentiment — Confusion Matrices (test set)",
    )

    plot_metrics_comparison(
        metrics_dict,
        save_path=os.path.join(output_dir, "metrics_comparison.png"),
        chart_title="Sentiment — Model comparison (test set)",
    )

    lr_features = get_top_features(lr_model, vectorizer, n=15)
    plot_top_features(
        lr_features,
        "Logistic Regression",
        save_path=os.path.join(output_dir, "feature_importance_lr.png"),
    )

    json_path = os.path.join(output_dir, "metrics.json")
    with open(json_path, "w") as f:
        json.dump(_metrics_json_ready(metrics_dict), f, indent=2)
    print(f"Saved metrics to {json_path}")

    print("\n✓ Sentiment pipeline complete. Outputs:", output_dir)
    return metrics_dict


def run_film_pipeline(
    output_dir: str,
    film_csv: str | None,
    max_features: int = 8000,
    n_per_film: int = 350,
):
    os.makedirs(output_dir, exist_ok=True)

    if film_csv:
        print(f"Loading curated film reviews from {film_csv}...")
        df, class_names = load_film_reviews_csv(film_csv)
    else:
        print("Using synthetic film-tagged reviews (replace with --film_csv for real data)...")
        df, class_names = generate_film_review_dataset(n_per_film=n_per_film, seed=42)

    print(f"\nDataset shape: {df.shape}")
    print(f"Number of films (classes): {len(class_names)}")
    print(df["film_title"].value_counts().head(20).to_string())

    print("\n--- Preprocessing (train/test from ``split`` column) ---")
    data = prepare_data_presplit(
        df,
        split_col="split",
        label_col="label",
        max_features=max_features,
        ngram_range=(1, 2),
    )
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    vectorizer = data["vectorizer"]

    cv = 3 if X_train.shape[0] > 8000 else 5

    print("\n--- Training (multiclass) ---")
    lr_model, _ = train_logistic_regression(X_train, y_train, tune=True, cv=cv)
    nb_model, _ = train_naive_bayes(X_train, y_train, tune=True, cv=cv)
    svm_model, _ = train_linear_svm(X_train, y_train, tune=True, cv=cv)
    mlp_model, _ = train_mlp_tfidf(X_train, y_train, tune=True, cv=min(cv, 3))

    lr_preds = lr_model.predict(X_test)
    nb_preds = nb_model.predict(X_test)
    svm_preds = svm_model.predict(X_test)
    mlp_preds = mlp_model.predict(X_test)

    target_names = [class_names[int(i)] for i in lr_model.classes_]

    print("\n--- Evaluation (macro-averaged scores on test set) ---")
    metrics_dict = {
        "Logistic Regression": compute_metrics(y_test, lr_preds),
        "Multinomial Naive Bayes": compute_metrics(y_test, nb_preds),
        "Linear SVM": compute_metrics(y_test, svm_preds),
        "MLP (SVD features)": compute_metrics(y_test, mlp_preds),
    }

    print_report(y_test, lr_preds, "Logistic Regression", target_names=target_names, labels=list(lr_model.classes_))
    print_report(y_test, svm_preds, "Linear SVM", target_names=target_names, labels=list(svm_model.classes_))

    print(f"\n{'Model':<28} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}  (avg={metrics_dict['Logistic Regression']['average']})")
    print("-" * 78)
    for name, m in metrics_dict.items():
        print(f"{name:<28} {m['accuracy']:>10.4f} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1']:>10.4f}")

    short_labels = [str(t)[:22] + "…" if len(str(t)) > 23 else str(t) for t in target_names]

    plot_confusion_matrices(
        {
            "Logistic Regression": (y_test, lr_preds),
            "Naive Bayes": (y_test, nb_preds),
            "Linear SVM": (y_test, svm_preds),
            "MLP": (y_test, mlp_preds),
        },
        save_path=os.path.join(output_dir, "confusion_matrices_film.png"),
        class_names=short_labels,
        title="Film classification — Confusion matrices (test)",
    )

    plot_metrics_comparison(
        metrics_dict,
        save_path=os.path.join(output_dir, "metrics_comparison_film.png"),
        chart_title="Film classification — Model comparison (test, macro F1)",
    )

    feat_lr = get_top_features_multiclass(lr_model, vectorizer, class_names=target_names, n=12)
    plot_top_features_multiclass(
        feat_lr,
        "Logistic Regression",
        save_path=os.path.join(output_dir, "feature_importance_film_lr.png"),
        max_classes_per_figure=4,
        top_k=10,
    )

    plot_coefficient_heatmap(
        svm_model,
        vectorizer,
        class_names=short_labels,
        save_path=os.path.join(output_dir, "coefficient_heatmap_film_svm.png"),
        top_k=15,
    )

    json_path = os.path.join(output_dir, "metrics_film.json")
    with open(json_path, "w") as f:
        json.dump(_metrics_json_ready(metrics_dict), f, indent=2)
    print(f"Saved metrics to {json_path}")

    print("\n✓ Film pipeline complete. Outputs:", output_dir)
    return metrics_dict


def main():
    parser = argparse.ArgumentParser(description="Sentiment and film classification pipelines")
    parser.add_argument("--task", choices=["sentiment", "film"], default="sentiment")
    parser.add_argument("--data_dir", type=str, default=None, help="Path to aclImdb (sentiment task)")
    parser.add_argument("--film_csv", type=str, default=None, help="Curated CSV with text + film_title (+ optional split)")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--max_features", type=int, default=10000, help="TF-IDF vocabulary cap (sentiment default)")
    args = parser.parse_args()

    if args.task == "sentiment":
        run_sentiment_pipeline(args.data_dir, args.output_dir, max_features=args.max_features)
    else:
        run_film_pipeline(args.output_dir, args.film_csv, max_features=args.max_features)


if __name__ == "__main__":
    main()
