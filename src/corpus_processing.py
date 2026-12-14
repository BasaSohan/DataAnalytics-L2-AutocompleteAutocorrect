"""Corpus loading, normalization, tokenization, stopword handling and vocabulary."""
from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter
from pathlib import Path
from typing import List, Tuple, Set, Dict

from config.settings import (
    CORPUS_TXT, GUTENBERG_START_MARK, GUTENBERG_END_MARK,
    TRAIN_FRACTION, RANDOM_SEED
)


def load_raw_corpus(path: Path = CORPUS_TXT) -> str:
    """Load text file from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Corpus not found at {path}")
    return path.read_text(encoding="utf-8", errors="replace")


def strip_gutenberg_boilerplates(text: str) -> str:
    """Remove Project Gutenberg header and footer legal text."""
    start_idx = text.find(GUTENBERG_START_MARK)
    if start_idx != -1:
        # Move past the marker line
        newline_pos = text.find("\n", start_idx)
        text = text[newline_pos + 1:] if newline_pos != -1 else text[start_idx:]

    end_idx = text.find(GUTENBERG_END_MARK)
    if end_idx != -1:
        text = text[:end_idx]

    return text.strip()


def normalize_text(text: str) -> str:
    """Unicode normalization (NFKD), carriage return cleanup, whitespace collapse."""
    text = unicodedata.normalize("NFKD", text)
    # Replace smart quotes and dashes with ASCII equivalents
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.replace("—", " ").replace("–", " ")
    # Replace multiple spaces/newlines with single space/newline
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\r\n|\r", "\n", text)
    return text


def sentence_tokenize(text: str) -> List[str]:
    """Split text into sentences using regex boundary matching."""
    # Split on period, exclamation, question mark followed by whitespace and capital letter
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z"\'\b])', text)
    cleaned = [s.strip() for s in sentences if s.strip()]
    return cleaned


def word_tokenize(sentence: str) -> List[str]:
    """Tokenize a sentence into words, keeping apostrophes for contractions."""
    # Find sequences of alphanumeric characters and optional internal apostrophes
    tokens = re.findall(r"\b[a-zA-Z]+(?:'[a-zA-Z]+)?\b", sentence)
    return tokens


def clean_tokens(
    tokens: List[str],
    lowercase: bool = True,
    remove_stopwords: bool = False,
    stopwords: Set[str] | None = None
) -> List[str]:
    """Process tokens: lowercase conversion, punctuation strip, optional stopword removal."""
    processed = []
    if remove_stopwords and stopwords is None:
        try:
            import nltk
            from nltk.corpus import stopwords as sw
            stopwords = set(sw.words("english"))
        except Exception:
            stopwords = set(["the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "is", "it"])

    for t in tokens:
        word = t.lower() if lowercase else t
        # Remove any lingering punctuation characters
        word = word.strip(string.punctuation)
        if not word:
            continue
        if remove_stopwords and word in stopwords:
            continue
        processed.append(word)
    return processed


def process_corpus(text: str) -> List[List[str]]:
    """End-to-end pipeline: raw text -> list of sentence token lists."""
    cleaned_text = strip_gutenberg_boilerplates(text)
    norm_text = normalize_text(cleaned_text)
    sentences = sentence_tokenize(norm_text)
    tokenized_sentences = []
    for s in sentences:
        tokens = clean_tokens(word_tokenize(s), lowercase=True, remove_stopwords=False)
        if len(tokens) >= 2:  # Keep sentences with at least 2 tokens
            tokenized_sentences.append(tokens)
    return tokenized_sentences


def build_vocabulary(sentences: List[List[str]], min_freq: int = 1) -> Tuple[Dict[str, int], Set[str]]:
    """Calculate word frequencies and return (freq_dict, vocab_set)."""
    counter = Counter()
    for s in sentences:
        counter.update(s)

    freq_dict = {w: c for w, c in counter.items() if c >= min_freq}
    vocab = set(freq_dict.keys())
    return freq_dict, vocab


def split_train_test(
    sentences: List[List[str]],
    train_fraction: float = TRAIN_FRACTION,
    seed: int = RANDOM_SEED
) -> Tuple[List[List[str]], List[List[str]]]:
    """Sentence-level stratified split to prevent train/test leakage."""
    import random
    rng = random.Random(seed)
    # Shuffle sentence indices deterministically
    indices = list(range(len(sentences)))
    rng.shuffle(indices)
    split_pt = int(len(sentences) * train_fraction)
    train_idx = indices[:split_pt]
    test_idx = indices[split_pt:]

    train_sentences = [sentences[i] for i in train_idx]
    test_sentences = [sentences[i] for i in test_idx]
    return train_sentences, test_sentences
