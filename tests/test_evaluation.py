"""Tests for evaluation protocols."""
import numpy as np
from evaluation import (
    evaluate_autocomplete_topk, evaluate_autocomplete_all_methods,
    confusion_matrix_binary, autocorrect_confusion_matrix,
    plot_top_words, plot_autocomplete_comparison, plot_autocorrect_comparison,
    plot_confusion_matrix, benchmark_speed_and_memory
)
from ngram_model import NGramLanguageModel
from autocomplete import AutocompleteEngine
from autocorrect import CustomLevenshteinAutocorrect, PyspellcheckerAutocorrect


def test_evaluate_autocomplete_topk():
    # Build small test model
    sentences = [["the", "cat", "sat"], ["the", "dog", "ran"], ["a", "bird", "flew"]]
    model = NGramLanguageModel(alpha=0.01)
    model.fit(sentences)
    engine = AutocompleteEngine(model)

    test_sentences = [["the", "cat", "sat"], ["a", "bird", "flew"]]
    result = evaluate_autocomplete_topk(engine, test_sentences, top_k=3, method="context_aware")
    assert "precision_at_k" in result
    assert "recall_at_k" in result
    assert 0 <= result["precision_at_k"] <= 1
    assert result["hits"] <= result["total_predictions"]


def test_evaluate_autocomplete_all_methods():
    sentences = [["the", "cat", "sat"], ["the", "dog", "ran"]]
    model = NGramLanguageModel(alpha=0.01)
    model.fit(sentences)
    engine = AutocompleteEngine(model)

    test_sentences = [["the", "cat", "sat"]]
    results = evaluate_autocomplete_all_methods(engine, test_sentences, top_k=3)
    assert len(results) == 4  # 4 methods
    for r in results:
        assert r["method"] in ["unigram_frequency", "bigram", "trigram", "context_aware"]


def test_confusion_matrix_binary():
    y_true = ["A", "A", "B", "B"]
    y_pred = ["A", "B", "B", "B"]
    cm = confusion_matrix_binary(y_true, y_pred, ["A", "B"])
    assert cm.shape == (2, 2)
    assert cm[0, 0] == 1  # A->A
    assert cm[0, 1] == 1  # A->B
    assert cm[1, 1] == 2  # B->B


def test_autocorrect_confusion_matrix():
    results = [
        {"expected": "the", "custom_pred": "the", "custom_hit": True, "lib_pred": "the", "lib_hit": True},
        {"expected": "the", "custom_pred": "there", "custom_hit": False, "lib_pred": "the", "lib_hit": True},
        {"expected": "and", "custom_pred": "and", "custom_hit": True, "lib_pred": "an", "lib_hit": False},
    ]
    cm, labels = autocorrect_confusion_matrix(results, "custom")
    assert cm.shape == (2, 2)
    assert labels == ["corrected", "incorrect"]
    # All expected are "corrected" (since test cases are all misspelled)
    # Hits: 2 correct, 1 incorrect
    assert cm[0, 0] == 2
    assert cm[0, 1] == 1


def test_plot_top_words(cleaned_sentences):
    from corpus_processing import build_vocabulary
    freq, _ = build_vocabulary(cleaned_sentences)
    fig = plot_top_words(freq, top_n=5, save_path="/tmp/test_top.png")
    assert fig is not None


def test_benchmark_speed(custom_corrector, lib_corrector):
    test_words = ["hte", "teh", "thier", "recieve"] * 50
    bench = benchmark_speed_and_memory(custom_corrector, lib_corrector, test_words, iterations=2)
    assert "custom_total_sec" in bench
    assert "lib_total_sec" in bench
    assert bench["custom_per_word_us"] > 0
    assert bench["lib_per_word_us"] > 0
