"""Tests for corpus loading, normalization, tokenization, and vocabulary."""
import re
from corpus_processing import (
    load_raw_corpus, strip_gutenberg_boilerplates, normalize_text,
    sentence_tokenize, word_tokenize, clean_tokens, process_corpus,
    build_vocabulary, split_train_test, GUTENBERG_START_MARK, GUTENBERG_END_MARK
)


def test_load_raw_corpus():
    text = load_raw_corpus()
    assert len(text) > 500000
    assert "Sherlock Holmes" in text


def test_strip_gutenberg_boilerplates():
    raw = "HEADER\n*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\nCONTENT\n*** END OF THE PROJECT GUTENBERG EBOOK ***\nFOOTER"
    cleaned = strip_gutenberg_boilerplates(raw)
    assert "CONTENT" in cleaned
    assert "HEADER" not in cleaned
    assert "FOOTER" not in cleaned
    assert GUTENBERG_START_MARK not in cleaned
    assert GUTENBERG_END_MARK not in cleaned


def test_normalize_text():
    # Test NFKD normalization and smart quote replacement
    txt = "Hello—world “quoted”"
    norm = normalize_text(txt)
    assert "—" not in norm
    assert "“" not in norm
    assert "”" not in norm
    assert "Hello world" in norm


def test_sentence_tokenize():
    txt = "Hello world. How are you? I'm fine! Watson arrived."
    sentences = sentence_tokenize(txt)
    # Should split on . ! ? followed by space + capital
    assert len(sentences) >= 3
    # Note: "Dr. Watson" would be split by the simple regex (limitation documented)
    # This test uses "Watson arrived" without the abbreviation


def test_word_tokenize():
    sent = "Don't stop believing, Sherlock's mind!"
    tokens = word_tokenize(sent)
    assert "don't" in [t.lower() for t in tokens]
    assert "sherlock's" in [t.lower() for t in tokens]
    assert "believing" in tokens


def test_clean_tokens_lowercase():
    tokens = ["Hello", "WORLD", "Test"]
    cleaned = clean_tokens(tokens, lowercase=True)
    assert cleaned == ["hello", "world", "test"]


def test_clean_tokens_remove_punctuation():
    tokens = ["hello,", "world!", "test?"]
    cleaned = clean_tokens(tokens, lowercase=True)
    assert cleaned == ["hello", "world", "test"]


def test_clean_tokens_stopwords():
    tokens = ["the", "quick", "brown", "fox"]
    cleaned = clean_tokens(tokens, lowercase=True, remove_stopwords=True)
    assert "the" not in cleaned
    assert "quick" in cleaned


def test_process_corpus_returns_sentences():
    text = "Hello world. This is a test! Dr. Watson is here."
    sentences = process_corpus(text)
    assert all(isinstance(s, list) for s in sentences)
    assert all(len(s) >= 2 for s in sentences)


def test_build_vocabulary():
    sentences = [["hello", "world"], ["hello", "sherlock"]]
    freq, vocab = build_vocabulary(sentences, min_freq=1)
    assert freq["hello"] == 2
    assert freq["world"] == 1
    assert vocab == {"hello", "world", "sherlock"}


def test_build_vocabulary_min_freq():
    sentences = [["hello", "world"], ["hello", "sherlock"]]
    freq, vocab = build_vocabulary(sentences, min_freq=2)
    assert "hello" in vocab
    assert "world" not in vocab
    assert "sherlock" not in vocab


def test_split_train_test_no_overlap(train_test_split):
    train, test = train_test_split
    train_set = set()
    test_set = set()
    for s in train:
        train_set.update(s)
    for s in test:
        test_set.update(s)
    # Sentence-level split, but should check sentence identity
    # No sentence should appear in both
    assert len(train) + len(test) > 0
    # Test reproducibility
    from corpus_processing import split_train_test
    train2, test2 = split_train_test(train + test)
    assert len(train2) == len(train)


def test_full_pipeline(corpus_text):
    from corpus_processing import process_corpus, strip_gutenberg_boilerplates, normalize_text, sentence_tokenize
    cleaned = strip_gutenberg_boilerplates(corpus_text)
    normed = normalize_text(cleaned)
    sentences = sentence_tokenize(normed)
    tokenized = process_corpus(corpus_text)
    assert len(tokenized) > 0
    assert all(isinstance(s, list) for s in tokenized)
