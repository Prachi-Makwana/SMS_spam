from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


RANDOM_STATE = 42


def load_and_profile(dataset_path: Path) -> tuple[pd.DataFrame, dict]:
    data = pd.read_csv(
        dataset_path,
        sep="\t",
        header=None,
        names=["label", "text"],
        encoding="utf-8",
    )
    data["text"] = data["text"].fillna("")
    if set(data["label"].unique()) != {"ham", "spam"}:
        raise ValueError(f"Unexpected labels: {sorted(data['label'].unique())}")

    empty_count = int((data["text"].str.strip() == "").sum())
    exact_duplicate_rows = int(data["text"].duplicated(keep=False).sum())
    duplicate_extra_rows = int(data["text"].duplicated(keep="first").sum())

    conflicting_labels = (
        data.groupby("text", dropna=False)["label"].nunique().gt(1).sum()
    )
    if conflicting_labels:
        raise ValueError(
            f"Duplicate texts have conflicting labels: {int(conflicting_labels)}"
        )

    profile = {
        "source_rows": int(len(data)),
        "empty_messages": empty_count,
        "rows_in_exact_duplicate_groups": exact_duplicate_rows,
        "extra_duplicate_rows_removed": duplicate_extra_rows,
        "class_counts_original": data["label"].value_counts().to_dict(),
        "duplicate_text_conflicting_label_groups": int(conflicting_labels),
    }

    # Remove each exact duplicate before splitting, keeping the first occurrence.
    data = data.drop_duplicates(subset="text", keep="first").copy()
    data["length"] = data["text"].str.len()
    profile["rows_after_deduplication"] = int(len(data))
    profile["class_counts_after_deduplication"] = data["label"].value_counts().to_dict()
    return data, profile


def mask_sensitive_text(text: str) -> str:
    text = re.sub(r"https?://\S+", "[URL]", text)
    text = re.sub(r"\b[\w.-]+@[\w.-]+\.\w+\b", "[EMAIL]", text)
    text = re.sub(r"(?:\+?\d[\d\s().-]{7,}\d)", "[PHONE]", text)
    text = re.sub(r"\b\d{10,}\b", "[NUMBER]", text)
    text = re.sub(
    r"\bPO\s*BOX\s*\d+\b",
    "[ADDRESS]",
    text,
    flags=re.IGNORECASE
)

    text = re.sub(
        r"\b[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}\b",
        "[POSTCODE]",
        text
    )
    return text


def make_eda_figures(data: pd.DataFrame, figures_dir: Path) -> dict:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    sns.countplot(data=data, x="label", hue="label", ax=axes[0], palette={"ham": "#4C78A8", "spam": "#F58518"}, legend=False)
    axes[0].set_title("Message Class Balance")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Count")

    sns.histplot(data=data, x="length", hue="label", bins=40, kde=False, ax=axes[1], palette={"ham": "#4C78A8", "spam": "#F58518"})
    axes[1].set_title("Message Length Distribution")
    axes[1].set_xlabel("Character count")
    axes[1].set_ylabel("Count")
    fig.tight_layout()
    balance_path = figures_dir / "eda_class_and_length.png"
    fig.savefig(balance_path, dpi=160)
    plt.close(fig)

    length_summary = (
        data.groupby("label")["length"]
        .agg(["mean", "median", "count"])
        .round(2)
        .to_dict(orient="index")
    )
    return length_summary


def build_models() -> dict[str, Pipeline]:
    vectorizer = lambda: TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    return {
        "dummy_most_frequent": Pipeline([
            ("tfidf", vectorizer()),
            ("classifier", DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)),
        ]),
        "multinomial_nb": Pipeline([
            ("tfidf", vectorizer()),
            ("classifier", MultinomialNB(alpha=0.5)),
        ]),
        "logistic_regression": Pipeline([
            ("tfidf", vectorizer()),
            ("classifier", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )),
        ]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate SMS spam classifiers.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parent / "SMSSpamCollection",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    args = parser.parse_args()

    if not args.dataset.exists():
        raise FileNotFoundError(
            f"Dataset not found: {args.dataset}. Download SMSSpamCollection or pass --dataset."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = args.output_dir / "figures"
    artifacts_dir = args.output_dir / "artifacts"
    figures_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    data, profile = load_and_profile(args.dataset)
    length_summary = make_eda_figures(data, figures_dir)

    X = data["text"]
    y = data["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    overlap = set(X_train) & set(X_test)
    if overlap:
        raise RuntimeError(f"Exact duplicate leakage detected: {len(overlap)} duplicate texts")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "spam_precision": make_scorer(
            precision_score, pos_label="spam", zero_division=0
        ),
        "spam_recall": make_scorer(
            recall_score, pos_label="spam", zero_division=0
        ),
        "spam_f1": make_scorer(f1_score, pos_label="spam", zero_division=0),
    }
    models = build_models()
    cv_results = {}

    for name, pipeline in models.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
        )
        cv_results[name] = {
            metric: {
                "mean": round(float(values.mean()), 6),
                "std": round(float(values.std()), 6),
            }
            for metric, values in (
                ("accuracy", scores["test_accuracy"]),
                ("spam_precision", scores["test_spam_precision"]),
                ("spam_recall", scores["test_spam_recall"]),
                ("spam_f1", scores["test_spam_f1"]),
            )
        }

    selected_name = "logistic_regression"
    selected = models[selected_name]
    selected.fit(X_train, y_train)
    y_pred = selected.predict(X_test)

    binary_true = (y_test == "spam").astype(int)
    binary_pred = (y_pred == "spam").astype(int)
    matrix = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])
    final_metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 6),
        "spam_precision": round(float(precision_score(binary_true, binary_pred, zero_division=0)), 6),
        "spam_recall": round(float(recall_score(binary_true, binary_pred, zero_division=0)), 6),
        "spam_f1": round(float(f1_score(binary_true, binary_pred, zero_division=0)), 6),
        "confusion_matrix_labels": ["ham", "spam"],
        "confusion_matrix": matrix.tolist(),
    }

    misclassified = pd.DataFrame({
        "text": X_test,
        "actual": y_test,
        "predicted": y_pred,
    })
    misclassified = misclassified[misclassified["actual"] != misclassified["predicted"]].copy()
    misclassified["masked_text"] = misclassified["text"].map(mask_sensitive_text)
    misclassified_examples = misclassified.head(3)[
        ["masked_text", "actual", "predicted"]
    ].to_dict(orient="records")

    report = classification_report(
        y_test,
        y_pred,
        labels=["ham", "spam"],
        target_names=["ham", "spam"],
        digits=4,
        zero_division=0,
    )

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["ham", "spam"],
        yticklabels=["ham", "spam"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Held-out Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    joblib.dump(selected, artifacts_dir / "sms_spam_pipeline.joblib")
    joblib.dump({
        "selected_model": selected_name,
        "random_state": RANDOM_STATE,
        "deduplicated_rows": profile["rows_after_deduplication"],
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }, artifacts_dir / "training_metadata.joblib")

    metrics = {
        "dataset_profile": profile,
        "message_length_summary": length_summary,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "cross_validation": cv_results,
        "selected_model": selected_name,
        "held_out_test": final_metrics,
        "classification_report": report,
        "misclassified_example_count": int(len(misclassified)),
        "misclassified_examples": misclassified_examples,
    }
    with (args.output_dir / "artifacts" / "model_comparison.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(metrics, handle, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
