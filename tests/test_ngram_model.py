"""Tests for N-gram language models."""
from collections import Counter
from ngram_model import (
    get_unigrams, get_bigrams, get_trigrams, NGramLanguageModel
)


def test_get_unigrams():
    sentences = [["hello", "world"], ["hello", "sherlock"]]
    unigrams = get_unigrams(sentences)
    assert unigrams["hello"] == 2
    assert unigrams["world"] == 1
    assert unigrams["sherlock"] == 1


def test_get_bigrams():
    sentences = [["i", "am", "happy"], ["you", "are", "sad"]]
    bigrams, context_map = get_bigrams(sentences)
    # Start symbol <s> included
    assert bigrams[("<s>", "i")] == 1
    assert bigrams[("i", "am")] == 1
    assert bigrams[("am", "happy")] == 1
    assert bigrams[("(", "you")] == 0  # Not in corpus
    # Context map
    assert context_map["am"]["happy"] == 1


def test_get_trigrams():
    sentences = [["i", "am", "happy"], ["you", "are", "sad"]]
    trigrams, context_map = get_trigrams(sentences)
    # Start symbols
    assert trigrams[("<s>", "<s>", "i")] == 1
    assert trigrams[("i", "am", "happy")] == 1
    assert context_map[("i", "am")]["happy"] == 1


def test_model_fit():
    sentences = [["the", "cat", "sat"], ["the", "dog", "ran"]]
    model = NGramLanguageModel(alpha=0.01)
    model.fit(sentences)
    assert "the" in model.vocab
    assert model.total_words == 6
    assert model.vocab_size == 5


def test_unigram_probability():
    sentences = [["the", "cat"], ["the", "dog"]]
    model = NGramLanguageModel(alpha=0.01)
    model.fit(sentences)
    # "the" appears 2/4 times
    p_the = model.unigram_probability("the")
    assert 0 < p_the < 1
    # Unknown word gets smoothing
    p_unk = model.unigram_probability("unknown")
    assert p_unk > 0


def test_bigram_probability():
    sentences = [["the", "cat", "sat"], ["the", "dog", "ran"]]
    model = NGramLanguageModel(alpha=0.01)
    model.fit(sentences)
    # P(cat | the) = count(the,cat) / count(the) with smoothing
    p_cat = model.bigram_probability("cat", "the")
    assert p_cat > 0
    # Unseen context falls back to unigram
    p_fallback = model.bigram_probability("cat", "unknown")
    assert p_fallback == model.unigram_probability("cat")


def test_trigram_probability():
    sentences = [["the", "cat", "sat"], ["the", "dog", "ran"]]
    model = NGramLanguageModel(alpha=0.01)
    model.fit(sentences)
    p_sat = model.trigram_probability("sat", "the", "cat")
    assert p_sat > 0
    # Falls back to bigram when trigram context unseen
    p_fallback = model.trigram_probability("sat", "unknown", "unknown")
    assert p_fallback == model.bigram_probability("sat", "unknown")


def test_interpolated_probability():
    sentences = [["the", "cat", "sat"], ["the", "dog", "ran"]]
    model = NGramLanguageModel(alpha=0.01)
    model.fit(sentences)
    p = model.interpolated_probability("sat", ["the", "cat"])
    assert 0 < p <= 1


def test_perplexity():
    sentences = [["the", "cat", "sat"], ["the", "dog", "ran"]]
    model = NGramLanguageModel(alpha=0.01)
    model.fit(sentences)
    test_sents = [["the", "cat", "sat"]]
    perp = model.calculate_corpus_perplexity(test_sents)
    assert perp > 1


def test_smoothing_alpha():
    sentences = [["a", "b"], ["c", "d"]]
    m1 = NGramLanguageModel(alpha=0.01)
    m1.fit(sentences)
    m2 = NGramLanguageModel(alpha=1.0)
    m2.fit(sentences)
    # Higher alpha gives more probability mass to unseen
    assert m1.unigram_probability("z") < m2.unigram_probability("z")
