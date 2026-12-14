"""Spelling correction engines: Levenshtein distance DP vs pyspellchecker library."""
from __future__ import annotations

from functools import lru_cache
from typing import List, Tuple, Dict, Set
from collections import Counter


def levenshtein_distance(s1: str, s2: str) -> int:
    """Dynamic programming implementation of Levenshtein Edit Distance."""
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],      # Deletion
                    dp[i][j - 1],      # Insertion
                    dp[i - 1][j - 1]   # Substitution
                )
    return dp[m][n]


@lru_cache(maxsize=4096)
def generate_edits1(word: str) -> Set[str]:
    """Generate all words that are 1 edit distance away from word (Norvig's approach)."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]

    deletes = [L + R[1:] for L, R in splits if R]
    transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
    replaces = [L + c + R[1:] for L, R in splits if R for c in letters]
    inserts = [L + c + R for L, R in splits for c in letters]

    return set(deletes + transposes + replaces + inserts)


@lru_cache(maxsize=1024)
def generate_edits2(word: str) -> Set[str]:
    """Generate all words that are 2 edit distances away from word."""
    return set(e2 for e1 in generate_edits1(word) for e2 in generate_edits1(e1))


class CustomLevenshteinAutocorrect:
    """Custom Levenshtein distance + unigram frequency-ranked autocorrect."""

    def __init__(self, vocab_counts: Counter, max_dist: int = 2):
        self.vocab_counts = vocab_counts
        self.vocab = set(vocab_counts.keys())
        self.max_dist = max_dist

    def candidates(self, word: str) -> Set[str]:
        """Generate known candidates within max_dist, prioritized by edit distance."""
        word_lower = word.lower()
        if word_lower in self.vocab:
            return {word_lower}

        all_known = set()

        # Try distance 1
        e1 = generate_edits1(word_lower)
        known_e1 = e1.intersection(self.vocab)
        all_known.update(known_e1)

        # Try distance 2
        if self.max_dist >= 2:
            e2 = generate_edits2(word_lower)
            known_e2 = e2.intersection(self.vocab)
            all_known.update(known_e2)

        if all_known:
            return all_known

        # If no candidates found at all, return the original word
        # But also include the most common words as fallback for unknown
        return {word_lower} | set(list(self.vocab)[:10])

    def correct(self, word: str) -> str:
        """Return highest-frequency candidate word."""
        cands = self.candidates(word)
        return max(cands, key=lambda w: self.vocab_counts.get(w, 0))

    def correct_candidates(self, word: str, top_k: int = 3) -> List[Tuple[str, int, int]]:
        """Return top-k candidate tuples: (candidate, unigram_count, edit_distance)."""
        cands = self.candidates(word)
        ranked = [
            (w, self.vocab_counts.get(w, 0), levenshtein_distance(word.lower(), w))
            for w in cands
        ]
        # Sort by distance ascending, then frequency descending
        ranked.sort(key=lambda x: (x[2], -x[1]))
        return ranked[:top_k]


class PyspellcheckerAutocorrect:
    """Wrapper around pyspellchecker library."""

    def __init__(self, custom_words: List[str] | None = None):
        from spellchecker import SpellChecker
        self.spell = SpellChecker()
        if custom_words:
            self.spell.word_frequency.load_words(custom_words)

    def correct(self, word: str) -> str:
        res = self.spell.correction(word.lower())
        return res if res else word.lower()

    def candidates(self, word: str) -> Set[str]:
        c = self.spell.candidates(word.lower())
        return c if c else {word.lower()}


def evaluate_autocorrect_suite(
    custom_corrector: CustomLevenshteinAutocorrect,
    lib_corrector: PyspellcheckerAutocorrect,
    test_dict: Dict[str, str]
) -> Dict:
    """Compare custom Levenshtein vs Library on 20+ test cases."""
    results = []
    custom_correct_count = 0
    lib_correct_count = 0

    for misspelled, expected in test_dict.items():
        custom_pred = custom_corrector.correct(misspelled)
        lib_pred = lib_corrector.correct(misspelled)

        custom_hit = (custom_pred.lower() == expected.lower())
        lib_hit = (lib_pred.lower() == expected.lower())

        if custom_hit:
            custom_correct_count += 1
        if lib_hit:
            lib_correct_count += 1

        dist = levenshtein_distance(misspelled, expected)
        results.append({
            "misspelled": misspelled,
            "expected": expected,
            "custom_pred": custom_pred,
            "custom_hit": custom_hit,
            "lib_pred": lib_pred,
            "lib_hit": lib_hit,
            "edit_distance": dist,
        })

    n = len(test_dict)
    return {
        "n_cases": n,
        "custom_accuracy": round(custom_correct_count / n, 4),
        "lib_accuracy": round(lib_correct_count / n, 4),
        "details": results,
    }
