"""Compare intent classifiers on the banking dataset and write a short report.

Run:  python evaluate.py
Writes reports/results.md and three figures in reports/.
"""
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

SEED = 42
DATA = Path("data")
OUT = Path("reports")
OUT.mkdir(exist_ok=True)

BLUE, BLUE_LIGHT = "#257de0", "#b6d5f8"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def clean_text(text: str) -> str:
    text = text.lower()
    return re.sub(r"[^a-z0-9\s]", " ", text)


def make_models():
    word = lambda: TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    char = lambda: TfidfVectorizer(preprocessor=clean_text, analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
    return {
        "Baseline: TF-IDF words + LogReg (main.py)": Pipeline([
            ("tfidf", TfidfVectorizer(preprocessor=clean_text, max_features=5000)),
            ("clf", LogisticRegression(max_iter=2000)),
        ]),
        "TF-IDF words 1-2 grams + LogReg": Pipeline([
            ("tfidf", word()),
            ("clf", LogisticRegression(max_iter=2000, C=10)),
        ]),
        "TF-IDF words + characters + LinearSVC": Pipeline([
            ("tfidf", FeatureUnion([("w", word()), ("c", char())])),
            ("clf", LinearSVC(C=0.5)),
        ]),
    }


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    df = pd.read_csv(DATA / "train.csv")
    X, y = df["text"], df["label"]
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

    rows = []
    preds = {}
    for name, model in make_models().items():
        model.fit(X_tr, y_tr)
        p = model.predict(X_val)
        preds[name] = p
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_val, p),
            "macro_f1": f1_score(y_val, p, average="macro"),
        })
    res = pd.DataFrame(rows).sort_values("macro_f1")
    best_name = res.iloc[-1]["model"]

    # 5-fold cross-validation for the best model, to check the hold-out number is stable
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_pred = cross_val_predict(make_models()[best_name], X, y, cv=cv)
    fold_acc = [accuracy_score(y.iloc[te], cv_pred[te]) for _, te in cv.split(X, y)]

    # Figure 1: model comparison (one measure, one hue, best model emphasised)
    fig, ax = plt.subplots(figsize=(8, 3))
    # dots, not bars: the axis does not start at zero
    colors = [BLUE_LIGHT] * (len(res) - 1) + [BLUE]
    ax.scatter(res["accuracy"] * 100, res["model"], color=colors, s=110, zorder=3, edgecolor="white", linewidth=2)
    for i, v in enumerate(res["accuracy"] * 100):
        ax.text(v + 0.6, i, f"{v:.1f}%", va="center", color=TEXT, fontsize=10)
    ax.set_ylim(-0.6, len(res) - 0.4)
    ax.set_xlim(80, 100)
    ax.set_xlabel("Accuracy on held-out 20% (%)", color=TEXT_2)
    ax.set_title("Model comparison on 77 banking intents", loc="left", color=TEXT, fontsize=12)
    ax.tick_params(axis="y", labelcolor=TEXT)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", dpi=160)
    plt.close(fig)

    # Figure 2: per-intent F1 for the best model, hardest intents
    p = preds[best_name]
    labels = np.sort(y.unique())
    f1s = pd.Series(f1_score(y_val, p, average=None, labels=labels), index=labels)
    worst = f1s.sort_values().head(10)[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh([f"intent {i}" for i in worst.index], worst.values * 100, color=BLUE, height=0.55)
    for i, v in enumerate(worst.values * 100):
        ax.text(v + 0.8, i, f"{v:.0f}", va="center", color=TEXT, fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("F1 score (%)", color=TEXT_2)
    ax.set_title("The 10 hardest intents for the best model", loc="left", color=TEXT, fontsize=12)
    ax.tick_params(axis="y", labelcolor=TEXT)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "hardest_intents.png", dpi=160)
    plt.close(fig)

    # Most confused pairs
    cm = confusion_matrix(y_val, p, labels=labels)
    np.fill_diagonal(cm, 0)
    pairs = sorted(((cm[i, j], labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels)) if cm[i, j]), reverse=True)[:5]
    examples = []
    val = pd.DataFrame({"text": X_val.values, "true": y_val.values, "pred": p})
    for n, a, b in pairs:
        ex = val[(val.true == a) & (val.pred == b)].text.iloc[0]
        examples.append((n, a, b, ex))

    # Kaggle-style submission from the best model trained on all data
    test = pd.read_csv(DATA / "test.csv")
    final = make_models()[best_name].fit(X, y)
    pd.DataFrame({"id": test["id"], "label": final.predict(test["text"])}).to_csv("submission.csv", index=False)

    lines = ["# Results", "", f"Data: {len(df):,} labelled customer messages, {y.nunique()} intents. Hold-out: stratified 20% ({len(y_val):,} messages), seed {SEED}.", "",
             "| Model | Accuracy | Macro F1 |", "| --- | --- | --- |"]
    for _, r in res.iloc[::-1].iterrows():
        lines.append(f"| {r.model} | {r.accuracy:.1%} | {r.macro_f1:.1%} |")
    lines += ["", f"5-fold cross-validation of the best model: {np.mean(fold_acc):.1%} accuracy (folds from {min(fold_acc):.1%} to {max(fold_acc):.1%}).", "",
              "Most confused pairs (true -> predicted, count, example):", ""]
    for n, a, b, ex in examples:
        lines.append(f"- intent {a} -> intent {b} ({n}x): \"{ex}\"")
    (OUT / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
