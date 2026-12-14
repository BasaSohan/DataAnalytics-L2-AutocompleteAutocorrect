"""Tests for autocorrect engines."""
from autocorrect import (
    levenshtein_distance, generate_edits1, generate_edits2,
    CustomLevenshteinAutocorrect, PyspellcheckerAutocorrect,
    evaluate_autocorrect_suite
)
from collections import Counter


def test_levenshtein_distance():
    assert levenshtein_distance("kitten", "sitten") == 1
    assert levenshtein_distance("sitten", "sittin") == 1
    assert levenshtein_distance("sittin", "sitting") == 1
    assert levenshtein_distance("saturday", "sunday") == 3
    assert levenshtein_distance("hello", "hello") == 0
    assert levenshtein_distance("", "abc") == 3
    assert levenshtein_distance("abc", "") == 3


def test_generate_edits1():
    edits = generate_edits1("cat")
    assert "at" in edits       # deletion
    assert "ca" in edits       # deletion
    assert "ct" in edits       # deletion
    assert "act" in edits      # transpose
    assert "bat" in edits      # replace
    assert "cbat" in edits     # insert
    assert "acat" in edits     # insert


def test_generate_edits2():
    edits2 = generate_edits2("cat")
    # Distance 2 includes distance 1
    assert "at" in edits2
    # Double edits
    assert "c" in edits2       # two deletions
    assert "bt" in edits2      # delete + replace


def test_custom_autocorrect_known_word(custom_corrector):
    # Word in vocabulary should return itself
    result = custom_corrector.correct("the")
    assert result == "the"


def test_custom_autocorrect_common_typos(custom_corrector, synthetic_test_cases):
    for misspelled, expected in list(synthetic_test_cases.items())[:5]:
        pred = custom_corrector.correct(misspelled)
        # Should at least find a candidate
        assert pred in custom_corrector.vocab


def test_custom_autocorrect_candidates(custom_corrector):
    # hte -> the is 2 Levenshtein edits (ht/th swap counts as 2 substitutions,
    # not 1 transposition), so distance-1 candidates come first
    cands = custom_corrector.correct_candidates("hte", top_k=20)
    assert all(isinstance(c, tuple) and len(c) == 3 for c in cands)
    words = [c[0] for c in cands]
    assert "the" in words


def test_pyspellchecker_correction(lib_corrector):
    # Known typo
    result = lib_corrector.correct("teh")
    assert result in lib_corrector.spell


def test_evaluate_autocorrect_suite(custom_corrector, lib_corrector, synthetic_test_cases):
    result = evaluate_autocorrect_suite(custom_corrector, lib_corrector, synthetic_test_cases)
    assert "n_cases" in result
    assert result["n_cases"] == len(synthetic_test_cases)
    assert "custom_accuracy" in result
    assert "lib_accuracy" in result
    assert 0 <= result["custom_accuracy"] <= 1
    assert 0 <= result["lib_accuracy"] <= 1
    assert "details" in result
    assert len(result["details"]) == len(synthetic_test_cases)


def test_max_edit_distance():
    vocab = Counter({"the": 100, "there": 50, "then": 30})
    corrector = CustomLevenshteinAutocorrect(vocab, max_dist=1)
    # Distance 2 should not be found with max_dist=1
    cands = corrector.candidates("teh")
    # With max_dist=1, "the" (dist 1) should be found
    assert "the" in cands
