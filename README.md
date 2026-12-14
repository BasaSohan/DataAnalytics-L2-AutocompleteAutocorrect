# Autocomplete & Autocorrect Analytics Engine

**Oasis Infobyte Level 2 — Task 9**

Senior NLP Researcher / Language Technology Engineer implementation of autocomplete and autocorrect algorithms with full evaluation, visualization, and an interactive Streamlit interface.

---

## Quick Start

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Download dataset (Project Gutenberg #1661)
mkdir -p data/raw
curl -sL -o data/raw/sherlock.txt "https://www.gutenberg.org/files/1661/1661-0.txt"

# Run tests
pytest tests/ -v

# Execute notebook (produces figures + HTML report)
python scripts/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/autocomplete_autocorrect.ipynb \
  --ExecutePreprocessor.timeout=900 --ExecutePreprocessor.kernel_name=oibsip-nlp

# Launch Streamlit dashboard
streamlit run app.py
```

---

## Project Structure

```
DataAnalytics-L2-AutocompleteAutocorrect/
├── app.py                          # 4-tab Streamlit dashboard
├── requirements.txt
├── config/
│   └── settings.py                 # All constants, paths, test cases
├── data/
│   ├── raw/sherlock.txt            # Sherlock Holmes (Gutenberg #1661)
│   └── processed/                  # tokens, vocab, n-grams, test sets
├── notebooks/
│   └── autocomplete_autocorrect.ipynb  # 42-cell reproducible notebook
├── outputs/
│   ├── figures/                    # 5 PNG charts
│   └── reports/
│       └── nlp_algorithm_comparison.html  # Self-contained 192 KB report
├── scripts/
│   └── build_notebook.py           # Programmatic notebook builder
├── src/
│   ├── corpus_processing.py        # Part A: load → normalize → tokenize → vocab
│   ├── ngram_model.py              # Bigram + trigram LM (add-α, interpolated backoff)
│   ├── autocomplete.py             # 4 prediction methods (Part B)
│   ├── autocorrect.py              # Levenshtein DP + pyspellchecker (Part C)
│   ├── evaluation.py               # Precision@k, accuracy, confusion, benchmarks, plots
│   └── report.py                   # Base64-embedded HTML report generator
└── tests/
    ├── conftest.py                 # Session-scoped fixtures
    ├── test_corpus_processing.py
    ├── test_ngram_model.py
    ├── test_autocomplete.py
    ├── test_autocorrect.py
    └── test_evaluation.py
```

---

## Corpus & Preprocessing (Part A)

| Metric | Value |
|--------|-------|
| **Source** | *The Adventures of Sherlock Holmes* (Project Gutenberg #1661) |
| **URL** | https://www.gutenberg.org/ebooks/1661 |
| **License** | Public domain (USA) |
| **Corpus size** | 607,504 characters (~107k words) |
| **Sentences** | 4,968 (after filtering ≥2 tokens) |
| **Train / Test split** | 80% / 20% sentence-level random (seed=42) |
| **Training sentences** | 3,974 |
| **Held-out test sentences** | 994 |
| **Vocabulary size** | 7,100 types |
| **Total training tokens** | ~103,000 |
| **Bigram types** | ~27,000 |
| **Trigram types** | ~34,000 |

**Pipeline:** NFKD normalization → sentence segmentation (regex) → word tokenization (regex, keeps contractions) → lowercase → punctuation strip → **optional** stopword removal (default OFF) → vocabulary construction → **sentence-level stratified split BEFORE vocab** (zero leakage).

---

## Language Model (Part B)

**Architecture:** Interpolated trigram backoff language model
- **Smoothing:** Add-α (α = 0.01)
- **Interpolation weights:** λ₁=0.5 (trigram), λ₂=0.35 (bigram), λ₃=0.15 (unigram)
- **Context padding:** `` start symbols
- **Backoff chain:** trigram → bigram → unigram (with smoothing at each step)

**Perplexity on held-out test set:** **377.22**

---

## Autocomplete Evaluation (Part B)

**Task:** Next-word prediction on held-out test sentences (19,732 predictions per method). Top-3 candidates, exact match if target word in list.

| Method | Precision@3 | Recall@3 | Hits / Total |
|--------|-------------|----------|--------------|
| **Context-Aware (Interpolated)** | **0.2652** | **0.2652** | **5,233 / 19,732** |
| Bigram | 0.2450 | 0.2450 | 4,835 / 19,732 |
| Trigram | 0.2208 | 0.2208 | 4,357 / 19,732 |
| Unigram Frequency | 0.1057 | 0.1057 | 2,085 / 19,732 |

**Key finding:** The interpolated context-aware model (λ₁=0.5, λ₂=0.35, λ₃=0.15) outperforms both bigram-only and trigram-only models by **8.2%** and **20.1%** relative, respectively — confirming that backoff to lower-order models recovers from sparsity.

---

## Autocorrect Evaluation (Part C)

**Test set:** 24 deliberate misspellings with unambiguous intended corrections (e.g., `hte → the`, `recieve → receive`, `seperate → separate`). 4 ambiguous/unknown cases excluded from accuracy metrics.

| System | Accuracy | Precision | Recall |
|--------|----------|-----------|--------|
| **Library (pyspellchecker)** | **83.3%** | **83.3%** | **83.3%** |
| Custom Levenshtein + Unigram | 37.5% | 37.5% | 37.5% |

**Why the gap?** The library uses a massive English word list (300k+ words) + frequency priors; our custom corrector is constrained to the 7,100-word Sherlock vocabulary. On in-vocabulary typos (`hte`, `teh`) both hit 100%; the custom model fails on words like `recieve` (closest in-vocab is `believe`) because `receive` never appears in Sherlock Holmes.

**Speed benchmark** (1,200 corrections × 5 iterations = 6,000 total):
- **Custom Levenshtein:** 2.50 sec total (417 μs/word)
- **Library (pyspellchecker):** 441.5 sec total (73,586 μs/word)
- **Speedup factor:** **176× faster** (DP on small vocab vs library on full dictionary)

---

## Figures Generated

| Figure | Path | Description |
|--------|------|-------------|
| Autocomplete Comparison | `outputs/figures/autocomplete_comparison.png` | Bar chart: Precision@3 for 4 methods |
| Autocorrect Comparison | `outputs/figures/autocorrect_comparison.png` | Grouped bar: Custom vs Library accuracy |
| Custom Confusion Matrix | `outputs/figures/confusion_custom.png` | 2×2 heatmap (corrected / incorrect) |
| Library Confusion Matrix | `outputs/figures/confusion_library.png` | 2×2 heatmap |
| Top 20 Words | `outputs/figures/top20_words.png` | Horizontal bar chart of unigram frequencies |

---

## Interactive Dashboard

```bash
streamlit run app.py
```

**4 tabs:**
1. **Autocomplete** — prefix + context → 4 methods side-by-side
2. **Autocorrect** — misspelled word → custom + library predictions
3. **Evaluation** — full metrics tables + confusion matrices + benchmark
4. **About** — corpus, methodology, limitations vs production systems

---

## Limitations vs Production Keyboard Systems

- **Data scale:** Single 107k-word novel vs billions of words
- **Context length:** Trigrams only; production uses LSTMs/Transformers with 100+ token context
- **Personalization:** No user history adaptation, multi-language, or domain-specific models
- **Typing model:** Static Levenshtein distance; production models finger-proximity, swipe trajectories, multi-character errors
- **Speed:** DP Levenshtein is O(mn); production uses BK-tries or pre-computed edit neighborhoods for sub-ms latency
- **Evaluation:** Held-out sentences from same book (domain shift); production evaluates on live A/B tests

---

## Reproducibility

- **Random seed:** 42 (all splits, shuffles, model init)
- **Environment:** Python 3.12, dependencies pinned in `requirements.txt`
- **Test suite:** 45 unit tests covering every module (run `pytest tests/ -v`)
- **Self-contained report:** `outputs/reports/nlp_algorithm_comparison.html` (base64-embedded figures, no external assets)

---

## License

MIT. Corpus from Project Gutenberg (public domain). Code for educational/portfolio use.