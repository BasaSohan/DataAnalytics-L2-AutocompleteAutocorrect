"""Evaluation protocols: autocomplete precision/recall@k, autocorrect metrics, confusion matrices."""
from __future__ import annotations

from typing import List, Tuple, Dict, Set
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from ngram_model import NGramLanguageModel
from autocomplete import AutocompleteEngine
from autocorrect import CustomLevenshteinAutocorrect, PyspellcheckerAutocorrect, evaluate_autocorrect_suite


def evaluate_autocomplete_topk(
    engine: AutocompleteEngine,
    test_sentences: List[List[str]],
    top_k: int = 3,
    method: str = "context_aware"
) -> Dict:
    """
    Evaluate next-word prediction on held-out sentences.

    For each sentence position i with context s[0:i], predict word s[i].
    True positive if the target word appears in top-k suggestions.
    """
    if not test_sentences:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "total_predictions": 0}

    total_predictions = 0
    hits = 0

    for s in test_sentences:
        if len(s) < 2:
            continue
        for i in range(1, len(s)):
            context = s[:i]
            target = s[i].lower()
            total_predictions += 1

            if method == "context_aware":
                suggestions = engine.suggest_context_aware(context, "", top_k)
            elif method == "bigram":
                suggestions = engine.suggest_bigram(context[-1], "", top_k)
            elif method == "trigram":
                suggestions = engine.suggest_trigram(context[-2], context[-1], "", top_k) if len(context) >= 2 else []
            else:
                suggestions = engine.suggest_unigram_frequency("", top_k)

            if target in [w for w, _ in suggestions]:
                hits += 1

    precision_at_k = hits / total_predictions if total_predictions > 0 else 0.0
    # Recall is same as precision here since there's exactly one target per prediction
    return {
        "method": method,
        "top_k": top_k,
        "precision_at_k": round(precision_at_k, 4),
        "recall_at_k": round(precision_at_k, 4),
        "hits": hits,
        "total_predictions": total_predictions,
    }


def evaluate_autocomplete_all_methods(
    engine: AutocompleteEngine,
    test_sentences: List[List[str]],
    top_k: int = 3
) -> List[Dict]:
    """Run evaluation across all four prediction methods."""
    methods = ["unigram_frequency", "bigram", "trigram", "context_aware"]
    results = []
    for m in methods:
        r = evaluate_autocomplete_topk(engine, test_sentences, top_k, m)
        results.append(r)
    return results


def confusion_matrix_binary(
    y_true: List[str], y_pred: List[str], labels: List[str]
) -> np.ndarray:
    """Binary confusion matrix for two-class problems."""
    cm = np.zeros((2, 2), dtype=int)
    label_to_idx = {l: i for i, l in enumerate(labels)}
    for t, p in zip(y_true, y_pred):
        if t in label_to_idx and p in label_to_idx:
            cm[label_to_idx[t], label_to_idx[p]] += 1
    return cm


def autocorrect_confusion_matrix(
    results: List[Dict],
    system: str = "custom"  # or "lib"
) -> Tuple[np.ndarray, List[str]]:
    """Build confusion matrix for autocorrect: (correct / incorrect) predicted vs actual."""
    # Classes: [expected_word_corrected, expected_word_not_corrected]
    y_true = []
    y_pred = []

    for r in results:
        expected = r["expected"].lower()
        pred = r[f"{system}_pred"].lower()
        hit = r[f"{system}_hit"]

        # True class: the word IS misspelled (expected != misspelled)
        # For our test set, all words are misspelled, so true = "corrected"
        y_true.append("corrected")
        y_pred.append("corrected" if hit else "incorrect")

    labels = ["corrected", "incorrect"]
    cm = confusion_matrix_binary(y_true, y_pred, labels)
    return cm, labels


def plot_top_words(freq_dict: Dict[str, int], top_n: int = 20, save_path: str = None):
    """Bar chart of top N most frequent words."""
    sorted_words = sorted(freq_dict.items(), key=lambda x: x[1], reverse=True)[:top_n]
    words, counts = zip(*sorted_words)

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(words[::-1], counts[::-1], color="#1e88e5")
    ax.set_xlabel("Frequency")
    ax.set_title(f"Top {top_n} Most Frequent Words")
    for i, (w, c) in enumerate(zip(words[::-1], counts[::-1])):
        ax.text(c + max(counts) * 0.01, i, f"{c:,}", va="center", fontsize=9)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_autocomplete_comparison(results: List[Dict], save_path: str = None):
    """Bar chart comparing autocomplete precision@k across methods."""
    methods = [r["method"] for r in results]
    precisions = [r["precision_at_k"] for r in results]

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#1e88e5", "#43a047", "#fb8c00", "#8e24aa"]
    bars = ax.bar(methods, precisions, color=colors)
    ax.set_ylabel(f"Precision @ {results[0].get('top_k', 'k')}")
    ax.set_title("Autocomplete Prediction Comparison")
    ax.set_ylim(0, max(precisions) * 1.3 if max(precisions) > 0 else 1.0)
    for bar, p in zip(bars, precisions):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f"{p:.3f}", ha="center", fontsize=11)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_autocorrect_comparison(results: Dict, save_path: str = None):
    """Grouped bar chart: custom vs library accuracy."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = ["Custom Levenshtein", "Library (pyspellchecker)"]
    y = [results["custom_accuracy"], results["lib_accuracy"]]
    colors = ["#1e88e5", "#fb8c00"]

    bars = ax.bar(x, y, color=colors, width=0.5)
    ax.set_ylabel("Accuracy")
    ax.set_title("Autocorrect Accuracy Comparison (20+ test cases)")
    ax.set_ylim(0, 1.1)
    for bar, val in zip(bars, y):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                f"{val:.1%}", ha="center", fontsize=12, fontweight="bold")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_confusion_matrix(cm: np.ndarray, labels: List[str], title: str, save_path: str = None):
    """Heatmap confusion matrix."""
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
    return fig


def benchmark_speed_and_memory(
    custom_corrector: CustomLevenshteinAutocorrect,
    lib_corrector: PyspellcheckerAutocorrect,
    test_words: List[str],
    iterations: int = 10
) -> Dict:
    """Time correction over multiple iterations."""
    import time

    # Custom
    start = time.perf_counter()
    for _ in range(iterations):
        for w in test_words:
            custom_corrector.correct(w)
    custom_time = time.perf_counter() - start

    # Library
    start = time.perf_counter()
    for _ in range(iterations):
        for w in test_words:
            lib_corrector.correct(w)
    lib_time = time.perf_counter() - start

    return {
        "iterations": iterations,
        "test_words": len(test_words),
        "custom_total_sec": round(custom_time, 4),
        "lib_total_sec": round(lib_time, 4),
        "custom_per_word_us": round(custom_time * 1e6 / (len(test_words) * iterations), 2),
        "lib_per_word_us": round(lib_time * 1e6 / (len(test_words) * iterations), 2),
        "speedup_factor": round(lib_time / custom_time, 2) if custom_time > 0 else float("inf"),
    }
