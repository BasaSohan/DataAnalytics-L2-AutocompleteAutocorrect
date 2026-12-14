"""Autocomplete suggestion engines: unigram frequency, bigram, trigram, and context-aware.

With an empty prefix the candidate space is the whole vocabulary. Rather than
scoring all V words for every query, each method exploits the structure of the
smoothed probabilities: for a fixed context the denominators are constant, so
candidates split into a small "seen continuation" class (scored exactly) and an
"unseen" class whose scores are constant or vary only through the unigram
count. The returned top-k is provably identical to the exhaustive scan.
"""
from __future__ import annotations

from typing import List, Tuple
from ngram_model import NGramLanguageModel


class AutocompleteEngine:
    """Autocomplete engine providing candidate next-words or prefix completions."""

    def __init__(self, model: NGramLanguageModel):
        self.model = model
        self.vocab = sorted(list(model.vocab))
        # Global ranking used by the unigram method and as the fallback
        # candidate class: count descending, ties alphabetical — the same
        # order the brute-force stable sort over the alphabetical vocab
        # produces.
        self._unigram_ranked = sorted(
            self.vocab, key=lambda w: (-model.unigrams.get(w, 0), w)
        )

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------
    def _first_unseen(self, seen: set, top_k: int) -> List[str]:
        """First top_k vocabulary words (alphabetical) not in `seen`."""
        out = []
        for w in self.vocab:
            if w not in seen:
                out.append(w)
                if len(out) >= top_k:
                    break
        return out

    def _top_unseen_by_unigram(self, seen: set, top_k: int) -> List[str]:
        """Top unigram-ranked words not in `seen` (unseen class is monotone in count)."""
        out = []
        for w in self._unigram_ranked:
            if w not in seen:
                out.append(w)
                if len(out) >= top_k:
                    break
        return out

    def _rank(self, scored: List[Tuple[str, float]], top_k: int) -> List[Tuple[str, float]]:
        """Sort by score desc, ties alphabetical — matches brute-force stable sort."""
        scored.sort(key=lambda x: (-x[1], x[0]))
        return [(w, round(p, 4)) for w, p in scored[:top_k]]

    # ------------------------------------------------------------------
    def suggest_unigram_frequency(self, prefix: str = "", top_k: int = 3) -> List[Tuple[str, float]]:
        """Return top-k candidates matching prefix based purely on unigram frequency."""
        prefix_lower = prefix.lower()
        if not prefix_lower:
            total = self.model.total_words or 1
            return [
                (w, round(self.model.unigrams[w] / total, 4))
                for w in self._unigram_ranked[:top_k]
            ]
        candidates = [
            (w, self.model.unigrams[w])
            for w in self.vocab
            if w.startswith(prefix_lower)
        ]
        candidates.sort(key=lambda x: x[1], reverse=True)
        total = sum(c[1] for c in candidates) or 1
        return [(w, round(count / total, 4)) for w, count in candidates[:top_k]]

    def suggest_bigram(self, context_word: str, prefix: str = "", top_k: int = 3) -> List[Tuple[str, float]]:
        """Return top-k candidates given a previous word using bigram probabilities."""
        prefix_lower = prefix.lower()
        context_lower = context_word.lower()

        if not prefix_lower:
            ctx_total = self.model._bigram_ctx_totals.get(context_lower, 0)
            if ctx_total == 0:
                # P(w | ctx) falls back to the unigram model for every word.
                pool = self._unigram_ranked[:top_k]
                scored = [(w, self.model.bigram_probability(w, context_lower)) for w in pool]
                return [(w, round(p, 4)) for w, p in scored]
            seen = self.model.bigram_context.get(context_lower)
            pool = list(seen.keys()) + self._first_unseen(seen, top_k)
            scored = [(w, self.model.bigram_probability(w, context_lower)) for w in pool]
            return self._rank(scored, top_k)

        matching_words = [w for w in self.vocab if w.startswith(prefix_lower)]
        if not matching_words:
            return []

        scored = [
            (w, self.model.bigram_probability(w, context_lower))
            for w in matching_words
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [(w, round(p, 4)) for w, p in scored[:top_k]]

    def suggest_trigram(self, w1: str, w2: str, prefix: str = "", top_k: int = 3) -> List[Tuple[str, float]]:
        """Return top-k candidates given two previous words using trigram probabilities."""
        prefix_lower = prefix.lower()
        w1_l, w2_l = w1.lower(), w2.lower()

        if not prefix_lower:
            pair_total = self.model._trigram_ctx_totals.get((w1_l, w2_l), 0)
            if pair_total == 0:
                # P(w | w1, w2) falls back to P(w | w2) for every word.
                return self.suggest_bigram(w2_l, prefix, top_k)
            seen = self.model.trigram_context.get((w1_l, w2_l))
            pool = list(seen.keys()) + self._first_unseen(seen, top_k)
            scored = [(w, self.model.trigram_probability(w, w1_l, w2_l)) for w in pool]
            return self._rank(scored, top_k)

        matching_words = [w for w in self.vocab if w.startswith(prefix_lower)]
        if not matching_words:
            return []

        scored = [
            (w, self.model.trigram_probability(w, w1_l, w2_l))
            for w in matching_words
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [(w, round(p, 4)) for w, p in scored[:top_k]]

    def suggest_context_aware(
        self, context: List[str], prefix: str = "", top_k: int = 3
    ) -> List[Tuple[str, float]]:
        """Return top-k candidates using interpolated N-gram model."""
        prefix_lower = prefix.lower()
        ctx = [w.lower() for w in context]

        if not prefix_lower:
            model = self.model
            bigram_total = 0
            bigram_seen = None
            if ctx:
                bigram_total = model._bigram_ctx_totals.get(ctx[-1], 0)
                if bigram_total > 0:
                    bigram_seen = model.bigram_context.get(ctx[-1])

            if bigram_total == 0:
                # With no bigram context, p2 = p1 and p3 = p2 for every word,
                # so the interpolated score is strictly monotone in the
                # unigram count.
                pool = self._unigram_ranked[:top_k]
            else:
                pair_total = 0
                trigram_seen = None
                if len(ctx) >= 2:
                    pair_total = model._trigram_ctx_totals.get((ctx[-2], ctx[-1]), 0)
                    if pair_total > 0:
                        trigram_seen = model.trigram_context.get((ctx[-2], ctx[-1]))
                # Class S3: seen trigram continuations (implies seen bigrams).
                s3 = list(trigram_seen.keys()) if trigram_seen else []
                # Class S2: seen bigram continuations without a trigram.
                s2 = (
                    [w for w in bigram_seen.keys() if w not in trigram_seen]
                    if trigram_seen
                    else list(bigram_seen.keys())
                )
                # Class S0: unseen bigram candidates — score varies only via
                # the unigram count, so keep the top-k by unigram ranking.
                s0 = self._top_unseen_by_unigram(bigram_seen, top_k)
                pool = s3 + s2 + s0

            scored = [(w, model.interpolated_probability(w, ctx)) for w in pool]
            return self._rank(scored, top_k)

        matching_words = [w for w in self.vocab if w.startswith(prefix_lower)]
        if not matching_words:
            return []

        scored = [
            (w, self.model.interpolated_probability(w, ctx))
            for w in matching_words
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [(w, round(p, 4)) for w, p in scored[:top_k]]

    def test_prefixes_suite(self) -> List[dict]:
        """Test suite on 10 different input prefixes/contexts."""
        test_cases = [
            ({"context": ["sherlock"], "prefix": "h"}, "sherlock + h"),
            ({"context": ["the"], "prefix": "m"}, "the + m"),
            ({"context": ["upon"], "prefix": "t"}, "upon + t"),
            ({"context": ["in"], "prefix": "th"}, "in + th"),
            ({"context": ["my"], "prefix": "f"}, "my + f"),
            ({"context": ["it"], "prefix": "w"}, "it + w"),
            ({"context": ["dr", "watson"], "prefix": "s"}, "dr watson + s"),
            ({"context": ["lord"], "prefix": "s"}, "lord + s"),
            ({"context": ["case"], "prefix": "o"}, "case + o"),
            ({"context": ["good"], "prefix": "m"}, "good + m"),
        ]

        results = []
        for tc, desc in test_cases:
            ctx = tc["context"]
            px = tc["prefix"]
            unigram_sug = self.suggest_unigram_frequency(px, top_k=3)
            context_sug = self.suggest_context_aware(ctx, px, top_k=3)
            results.append({
                "description": desc,
                "context": " ".join(ctx),
                "prefix": px,
                "unigram_top3": [w for w, _ in unigram_sug],
                "context_aware_top3": [w for w, _ in context_sug],
            })
        return results
