"""N-gram language models (unigram, bigram, trigram) with smoothing and backoff."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import List, Tuple, Dict, Set

# Linear-interpolation weights (trigram, bigram, unigram) shared by the model
# and the autocomplete engine so both rank candidates identically.
INTERP_WEIGHTS = (0.5, 0.35, 0.15)


def get_unigrams(sentences: List[List[str]]) -> Counter:
    """Extract unigram counts from tokenized sentences."""
    counts = Counter()
    for s in sentences:
        counts.update(s)
    return counts


def get_bigrams(sentences: List[List[str]]) -> Tuple[Counter, defaultdict]:
    """Extract bigram counts and context mapping: (w1, w2) -> count, w1 -> Counter(w2)."""
    bigram_counts = Counter()
    context_map = defaultdict(Counter)
    for s in sentences:
        # Prepend <s> start symbol
        padded = ["<s>"] + s
        for i in range(len(padded) - 1):
            bg = (padded[i], padded[i + 1])
            bigram_counts[bg] += 1
            context_map[padded[i]][padded[i + 1]] += 1
    return bigram_counts, context_map


def get_trigrams(sentences: List[List[str]]) -> Tuple[Counter, defaultdict]:
    """Extract trigram counts and context mapping: (w1, w2, w3) -> count, (w1, w2) -> Counter(w3)."""
    trigram_counts = Counter()
    context_map = defaultdict(Counter)
    for s in sentences:
        # Prepend <s> <s> start symbols
        padded = ["<s>", "<s>"] + s
        for i in range(len(padded) - 2):
            tg = (padded[i], padded[i + 1], padded[i + 2])
            trigram_counts[tg] += 1
            context_map[(padded[i], padded[i + 1])][padded[i + 2]] += 1
    return trigram_counts, context_map


class NGramLanguageModel:
    """Bigram + Trigram Language Model with Add-Alpha Smoothing and Interpolated Backoff."""

    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha
        self.unigrams = Counter()
        self.bigrams = Counter()
        self.trigrams = Counter()
        self.bigram_context = defaultdict(Counter)
        self.trigram_context = defaultdict(Counter)
        self.vocab = set()
        self.total_words = 0
        self.vocab_size = 0
        # Cached context totals (sum of continuation counts per context),
        # computed once at fit() so probability calls are O(1) lookups.
        self._bigram_ctx_totals: Dict[str, int] = {}
        self._trigram_ctx_totals: Dict[Tuple[str, str], int] = {}

    def fit(self, sentences: List[List[str]]):
        """Build counts from tokenized sentences."""
        self.unigrams = get_unigrams(sentences)
        self.bigrams, self.bigram_context = get_bigrams(sentences)
        self.trigrams, self.trigram_context = get_trigrams(sentences)
        self.vocab = set(self.unigrams.keys())
        self.total_words = sum(self.unigrams.values())
        self.vocab_size = len(self.vocab)
        self._bigram_ctx_totals = {c: sum(n.values()) for c, n in self.bigram_context.items()}
        self._trigram_ctx_totals = {c: sum(n.values()) for c, n in self.trigram_context.items()}

    def unigram_probability(self, word: str) -> float:
        """P(word) with Laplace smoothing."""
        count = self.unigrams.get(word, 0)
        return (count + self.alpha) / (self.total_words + self.alpha * (self.vocab_size + 1))

    def bigram_probability(self, word: str, prev_word: str) -> float:
        """P(word | prev_word) with Add-Alpha smoothing."""
        bg_count = self.bigrams.get((prev_word, word), 0)
        ctx_count = self._bigram_ctx_totals.get(prev_word, 0)
        if ctx_count == 0:
            return self.unigram_probability(word)
        return (bg_count + self.alpha) / (ctx_count + self.alpha * (self.vocab_size + 1))

    def trigram_probability(self, word: str, w1: str, w2: str) -> float:
        """P(word | w1, w2) with Add-Alpha smoothing."""
        tg_count = self.trigrams.get((w1, w2, word), 0)
        ctx_count = self._trigram_ctx_totals.get((w1, w2), 0)
        if ctx_count == 0:
            return self.bigram_probability(word, w2)
        return (tg_count + self.alpha) / (ctx_count + self.alpha * (self.vocab_size + 1))

    def interpolated_probability(
        self, word: str, context: List[str], weights: Tuple[float, float, float] = (0.5, 0.35, 0.15)
    ) -> float:
        """Linear interpolation: lambda1 * P3 + lambda2 * P2 + lambda3 * P1."""
        l1, l2, l3 = weights
        p1 = self.unigram_probability(word)

        if len(context) >= 1:
            p2 = self.bigram_probability(word, context[-1])
        else:
            p2 = p1

        if len(context) >= 2:
            p3 = self.trigram_probability(word, context[-2], context[-1])
        else:
            p3 = p2

        return l1 * p3 + l2 * p2 + l3 * p1

    def calculate_sentence_perplexity(self, sentence: List[str]) -> float:
        """Calculate perplexity of a test sentence."""
        if not sentence:
            return float("inf")
        log_prob_sum = 0.0
        n = len(sentence)
        for i in range(n):
            ctx = sentence[max(0, i - 2):i]
            word = sentence[i]
            prob = self.interpolated_probability(word, ctx)
            log_prob_sum += math.log2(prob)

        avg_log_prob = log_prob_sum / n
        return math.pow(2, -avg_log_prob)

    def calculate_corpus_perplexity(self, test_sentences: List[List[str]]) -> float:
        """Calculate overall corpus perplexity."""
        total_tokens = sum(len(s) for s in test_sentences if s)
        if total_tokens == 0:
            return float("inf")

        log_prob_sum = 0.0
        for s in test_sentences:
            for i in range(len(s)):
                ctx = s[max(0, i - 2):i]
                word = s[i]
                prob = self.interpolated_probability(word, ctx)
                log_prob_sum += math.log2(prob)

        avg_log_prob = log_prob_sum / total_tokens
        return math.pow(2, -avg_log_prob)
