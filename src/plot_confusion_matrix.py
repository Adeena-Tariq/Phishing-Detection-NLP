from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import torch

from train_models import SEED, load_combined_data, set_seed, train_textcnn

RESULTS = Path("results")
RESULTS.mkdir(parents=True, exist_ok=True)


def generate_three_model_visuals():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = load_combined_data()
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=SEED, stratify=df["label"]
    )

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_test_tfidf = vectorizer.transform(X_test_text)

    # Naive Bayes
    nb = MultinomialNB()
    nb.fit(X_train_tfidf, y_train)
    nb_preds = nb.predict(X_test_tfidf)

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=SEED)
    lr.fit(X_train_tfidf, y_train)
    lr_preds = lr.predict(X_test_tfidf)

    # TextCNN
    cnn_preds, _, _ = train_textcnn(X_train_text, y_train, X_test_text, y_test, device)

    models_preds = [
        ("Naive Bayes", nb_preds, "Blues"),
        ("Logistic Regression", lr_preds, "Greens"),
        ("TextCNN", cnn_preds, "Oranges"),
    ]

    # 1. Side-by-Side Confusion Matrices for All 3 Models
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (name, preds, cmap) in zip(axes, models_preds):
        cm = confusion_matrix(y_test, preds, labels=["legitimate", "suspicious"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmap,
            ax=ax,
            xticklabels=["Legitimate", "Suspicious"],
            yticklabels=["Legitimate", "Suspicious"],
        )
        ax.set_title(f"{name} - Confusion Matrix")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    plt.tight_layout()
    cm_path = RESULTS / "three_model_confusion_matrices.png"
    plt.savefig(cm_path, dpi=200)
    plt.close()

    # 2. Bar Chart Comparing All 3 Models Across Metrics
    metrics_rows = []
    for name, preds, _ in models_preds:
        metrics_rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, preds),
            "Precision": precision_score(y_test, preds, pos_label="suspicious", zero_division=0),
            "Recall": recall_score(y_test, preds, pos_label="suspicious", zero_division=0),
            "F1-Score": f1_score(y_test, preds, pos_label="suspicious", zero_division=0),
        })

    metrics_df = pd.DataFrame(metrics_rows)
    metric_cols = ["Accuracy", "Precision", "Recall", "F1-Score"]

    x = np.arange(len(metric_cols))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, row in metrics_df.iterrows():
        vals = [row[m] for m in metric_cols]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=row["Model"])
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_cols)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison: Naive Bayes vs. Logistic Regression vs. TextCNN")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    bar_path = RESULTS / "three_model_comparison_barchart.png"
    plt.savefig(bar_path, dpi=200)
    plt.close()

    print(f"Saved confusion matrices to {cm_path}")
    print(f"Saved bar chart to {bar_path}")


if __name__ == "__main__":
    generate_three_model_visuals()
