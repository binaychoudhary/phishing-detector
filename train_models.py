import os
import json
import pickle

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

from utils.preprocessing import clean_text
import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "phishing_email_dataset.csv")
CLEANED_DATASET_PATH = os.path.join(BASE_DIR, "dataset", "cleaned_dataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
STATIC_IMAGES_DIR = os.path.join(BASE_DIR, "static", "images")


os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(STATIC_IMAGES_DIR, exist_ok=True)


def load_and_clean_data():
    print("Loading dataset...")
    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=["body", "label"]).reset_index(drop=True)

    print("Cleaning text (removing HTML, punctuation, stopwords, tokenizing)...")
    df["cleaned_text"] = df["body"].apply(clean_text)

    df.to_csv(CLEANED_DATASET_PATH, index=False)
    print(f"Cleaned dataset saved to: {CLEANED_DATASET_PATH}")
    return df


def extract_features(df):
    print("Extracting TF-IDF features...")
    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(df["cleaned_text"])
    y = df["label"].values
    return X, y, vectorizer


def train_and_evaluate(X_train, X_test, y_train, y_test):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    results = {}
    trained_models = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        results[name] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "confusion_matrix": cm.tolist(),
        }
        trained_models[name] = model

        print(f"  Accuracy: {acc:.4f} | Precision: {prec:.4f} | "
              f"Recall: {rec:.4f} | F1: {f1:.4f}")

    return results, trained_models


def plot_confusion_matrices(results):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, metrics) in zip(axes, results.items()):
        cm = np.array(metrics["confusion_matrix"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Legitimate", "Phishing"],
                    yticklabels=["Legitimate", "Phishing"])
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    path = os.path.join(STATIC_IMAGES_DIR, "confusion_matrices.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Confusion matrices saved to: {path}")


def plot_comparison_chart(results):
    metrics_names = ["accuracy", "precision", "recall", "f1_score"]
    model_names = list(results.keys())

    x = np.arange(len(metrics_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    colors_list = ["#4361ee", "#3a0ca3", "#f72585"]

    for i, model_name in enumerate(model_names):
        values = [results[model_name][m] for m in metrics_names]
        ax.bar(x + i * width, values, width, label=model_name, color=colors_list[i])

    ax.set_xticks(x + width)
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1 Score"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(STATIC_IMAGES_DIR, "model_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Comparison chart saved to: {path}")


def main():
    df = load_and_clean_data()
    X, y, vectorizer = extract_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    results, trained_models = train_and_evaluate(X_train, X_test, y_train, y_test)

    plot_confusion_matrices(results)
    plot_comparison_chart(results)

    # Pick best model based on F1 score
    best_model_name = max(results, key=lambda name: results[name]["f1_score"])
    best_model = trained_models[best_model_name]
    print(f"\nBest model: {best_model_name} "
          f"(F1 Score: {results[best_model_name]['f1_score']:.4f})")

    # Save best model + vectorizer to project root (as required by spec)
    root_model_path = os.path.join(BASE_DIR, "model.pkl")
    root_vectorizer_path = os.path.join(BASE_DIR, "vectorizer.pkl")
    with open(root_model_path, "wb") as f:
        pickle.dump(best_model, f)
    with open(root_vectorizer_path, "wb") as f:
        pickle.dump(vectorizer, f)

    # Also save a copy inside models/ for organization
    with open(os.path.join(MODELS_DIR, "model.pkl"), "wb") as f:
        pickle.dump(best_model, f)
    with open(os.path.join(MODELS_DIR, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)

    # Save metrics + which model was chosen
    metrics_output = {
        "best_model": best_model_name,
        "results": results,
    }
    metrics_path = os.path.join(MODELS_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics_output, f, indent=4)

    print(f"\nModel saved to: {root_model_path}")
    print(f"Vectorizer saved to: {root_vectorizer_path}")
    print(f"Metrics saved to: {metrics_path}")
    print("\nTraining complete!")


if __name__ == "__main__":
    main()
