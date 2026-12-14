"""Shared test fixtures for the autocomplete/autocorrect project."""
import pytest
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


@pytest.fixture(scope="session")
def corpus_text():
    """Raw Gutenberg text (first 5000 chars for fast tests)."""
    from corpus_processing import load_raw_corpus, CORPUS_TXT
    return load_raw_corpus(CORPUS_TXT)[:5000]


@pytest.fixture(scope="session")
def cleaned_sentences():
    """Full cleaned sentence list (session-scoped, computed once)."""
    from corpus_processing import (
        load_raw_corpus, strip_gutenberg_boilerplates, normalize_text,
        sentence_tokenize, word_tokenize, clean_tokens, process_corpus, CORPUS_TXT
    )
    text = load_raw_corpus(CORPUS_TXT)
    sentences = process_corpus(text)
    return sentences


@pytest.fixture(scope="session")
def train_test_split(cleaned_sentences):
    """Train/test split from cleaned sentences."""
    from corpus_processing import split_train_test
    return split_train_test(cleaned_sentences)


@pytest.fixture(scope="session")
def trained_model(train_test_split):
    """Fitted N-gram model on training data."""
    from ngram_model import NGramLanguageModel
    train, _ = train_test_split
    model = NGramLanguageModel(alpha=0.01)
    model.fit(train)
    return model


@pytest.fixture(scope="session")
def autocomplete_engine(trained_model):
    """Autocomplete engine with trained model."""
    from autocomplete import AutocompleteEngine
    return AutocompleteEngine(trained_model)


@pytest.fixture(scope="session")
def custom_corrector(train_test_split):
    """Custom Levenshtein autocorrect with training vocabulary."""
    from autocorrect import CustomLevenshteinAutocorrect
    train, _ = train_test_split
    from ngram_model import get_unigrams
    unigrams = get_unigrams(train)
    return CustomLevenshteinAutocorrect(unigrams, max_dist=2)


@pytest.fixture(scope="session")
def lib_corrector(train_test_split):
    """Library pyspellchecker autocorrect with training vocabulary."""
    from autocorrect import PyspellcheckerAutocorrect
    train, _ = train_test_split
    from ngram_model import get_unigrams
    unigrams = get_unigrams(train)
    return PyspellcheckerAutocorrect(custom_words=list(unigrams.keys()))


@pytest.fixture
def synthetic_test_cases():
    """Small synthetic test set for unit tests."""
    return {
        "hte": "the",
        "teh": "the",
        "thier": "their",
        "recieve": "receive",
        "seperate": "separate",
        "occured": "occurred",
        "definately": "definitely",
        "accomodate": "accommodate",
        "beleive": "believe",
        "wierd": "weird",
        "grammer": "grammar",
        "tommorow": "tomorrow",
        "wich": "which",
        "adress": "address",
        "nessecary": "necessary",
        "publically": "publicly",
        "refrence": "reference",
        "calender": "calendar",
        "sucess": "success",
        "existance": "existence",
        "occurence": "occurrence",
        "harrass": "harass",
        "embarass": "embarrass",
        "maintenence": "maintenance",
    }
