"""Tests for autocomplete suggestion engines."""
from autocomplete import AutocompleteEngine
from ngram_model import NGramLanguageModel


def test_suggest_unigram_frequency(autocomplete_engine):
    sugg = autocomplete_engine.suggest_unigram_frequency("th", top_k=3)
    assert len(sugg) <= 3
    assert all(w.startswith("th") for w, _ in sugg)
    assert sugg[0][0] in {"the", "this", "that", "there"}  # Most common "th*" words


def test_suggest_bigram(autocomplete_engine):
    sugg = autocomplete_engine.suggest_bigram("the", "q", top_k=3)
    assert len(sugg) <= 3
    assert all(w.startswith("q") for w, _ in sugg)


def test_suggest_trigram(autocomplete_engine):
    sugg = autocomplete_engine.suggest_trigram("dr", "watson", "s", top_k=3)
    assert len(sugg) <= 3
    assert all(w.startswith("s") for w, _ in sugg)


def test_suggest_context_aware(autocomplete_engine):
    sugg = autocomplete_engine.suggest_context_aware(["sherlock", "holmes"], "c", top_k=3)
    assert len(sugg) <= 3
    assert all(w.startswith("c") for w, _ in sugg)


def test_prefix_test_suite_returns_10(autocomplete_engine):
    results = autocomplete_engine.test_prefixes_suite()
    assert len(results) == 10
    for r in results:
        assert "description" in r
        assert "context" in r
        assert "prefix" in r
        assert "unigram_top3" in r
        assert "context_aware_top3" in r


def test_suggest_handles_unknown_prefix(autocomplete_engine):
    sugg = autocomplete_engine.suggest_unigram_frequency("xyzq", top_k=3)
    assert sugg == []


def test_suggest_bigram_unknown_context(autocomplete_engine):
    sugg = autocomplete_engine.suggest_bigram("xyzunknown", "t", top_k=3)
    assert sugg == [] or len(sugg) <= 3
