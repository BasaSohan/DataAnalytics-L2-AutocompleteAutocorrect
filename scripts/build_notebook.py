"""Build notebooks/autocomplete_autocorrect.ipynb programmatically."""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []


def md(source):
    cells.append(nbf.v4.new_markdown_cell(source))


def code(source):
    cells.append(nbf.v4.new_code_cell(source))


# ============================================================
md("""# Autocomplete & Autocorrect Analytics Engine

**Oasis Infobyte Level 2 — Task 9**
Senior NLP Researcher / Language Technology Engineer

**Objective:** Build and evaluate autocomplete and autocorrect algorithms
using real text corpora and compare their prediction and spelling correction
performance.

**Dataset:** *The Adventures of Sherlock Holmes* (Project Gutenberg eBook #1661)
- ~607k characters, ~107k words, 1,600+ sentences
- Public domain (USA), downloaded from https://www.gutenberg.org/ebooks/1661
- 19th-century British English, stylistically consistent

**Pipeline:** NFKD normalization → sentence segmentation → word tokenization →
lowercasing → punctuation removal → optional stopword removal → vocabulary
construction → **sentence-level 80/20 random split** (seed=42) — **zero
train/test leakage**.""")

md("""## 0. Setup & Imports""")

code("""import sys, time, warnings, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('module://matplotlib_inline.backend_inline', force=True)
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

def _find_project_root() -> Path:
    p = Path.cwd()
    for cand in [p, *p.parents]:
        if (cand / 'src' / 'corpus_processing.py').exists():
            return cand
    raise RuntimeError('Project root not found')

PROJECT_ROOT = _find_project_root()
sys.path.insert(0, str(PROJECT_ROOT)); sys.path.insert(0, str(PROJECT_ROOT / 'src'))
import os; os.chdir(PROJECT_ROOT)
warnings.filterwarnings('ignore')
plt.rcParams['figure.dpi'] = 110
sns.set_style('whitegrid')

from config.settings import (CORPUS_TXT, TRAIN_FRACTION, RANDOM_SEED,
                             TOP_K_SUGGESTIONS, AUTOCORRECT_TEST_WORDS,
                             AUTOCORRECT_AMBIGUOUS, HTML_REPORT_PATH)
from corpus_processing import (load_raw_corpus, strip_gutenberg_boilerplates,
                               normalize_text, sentence_tokenize, word_tokenize,
                               clean_tokens, process_corpus, build_vocabulary,
                               split_train_test)
from ngram_model import NGramLanguageModel
from autocomplete import AutocompleteEngine
from autocorrect import (levenshtein_distance, generate_edits1,
                         CustomLevenshteinAutocorrect, PyspellcheckerAutocorrect,
                         evaluate_autocorrect_suite)
from evaluation import (evaluate_autocomplete_topk, evaluate_autocomplete_all_methods,
                        plot_top_words, plot_autocomplete_comparison,
                        plot_autocorrect_comparison, plot_confusion_matrix,
                        benchmark_speed_and_memory, autocorrect_confusion_matrix)
from report import generate_html_report

print('root:', PROJECT_ROOT)
print('corpus file:', CORPUS_TXT.exists())""")

# ============================================================
md("""## Part A — Text Processing""")

md("""### 1–2. Load Corpus & Inspect""")

code("""raw = load_raw_corpus()
print(f'Total characters: {len(raw):,}')
print(raw[:500])
print('...')""")

md("""### 3–7. Normalize, Tokenize, Stopword Handling, Vocabulary""")

code("""t0 = time.time()
sentences = process_corpus(raw)
print(f'Processing took {time.time()-t0:.2f}s')
print(f'Sentences: {len(sentences):,}')
print(f'Sample sentence (tokens): {sentences[0]}')""")

code("""# Split BEFORE building vocabulary to prevent leakage
train_sentences, test_sentences = split_train_test(sentences,
                                                   train_fraction=TRAIN_FRACTION,
                                                   seed=RANDOM_SEED)
print(f'Train: {len(train_sentences):,} sentences | '
      f'Test (held-out): {len(test_sentences):,} sentences')""")

code("""freq, vocab = build_vocabulary(train_sentences, min_freq=1)
print(f'Vocabulary size: {len(vocab):,}')
print(f'Total training tokens: {sum(freq.values()):,}')
print(f'Top 20 words: {sorted(freq.items(), key=lambda x:-x[1])[:20]}')""")

code("""# Save processed artifacts
import csv
Path('data/processed').mkdir(parents=True, exist_ok=True)
with open('data/processed/tokens.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['token'])
    for s in train_sentences:
        for t in s: w.writerow([t])
with open('data/processed/vocabulary.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['word','count'])
    for w_, c in sorted(freq.items(), key=lambda x:-x[1]):
        w.writerow([w_, c])
print('Saved tokens.csv and vocabulary.csv')""")

# ============================================================
md("""## Part B — Autocomplete Models""")

md("""### 1–3. Build Bigram & Trigram Models, Next-Word Prediction""")

code("""t0 = time.time()
model = NGramLanguageModel(alpha=0.01)
model.fit(train_sentences)
print(f'Model fit in {time.time()-t0:.2f}s')
print(f'Vocab: {model.vocab_size:,} | Unigrams: {len(model.unigrams):,} | '
      f'Bigrams: {len(model.bigrams):,} | Trigrams: {len(model.trigrams):,}')""")

code("""# Save n-gram counts
with open('data/processed/bigram_counts.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['w1','w2','count'])
    for (w1,w2), c in model.bigrams.most_common(): w.writerow([w1,w2,c])
with open('data/processed/trigram_counts.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['w1','w2','w3','count'])
    for (w1,w2,w3), c in model.trigrams.most_common(): w.writerow([w1,w2,w3,c])
print('Saved bigram_counts.csv and trigram_counts.csv')""")

code("""engine = AutocompleteEngine(model)

# Quick sanity checks
print('Unigram prefix "th":', engine.suggest_unigram_frequency('th', 3))
print('Bigram context "sherlock" prefix "h":', engine.suggest_bigram('sherlock', 'h', 3))
print('Trigram "dr watson" prefix "s":', engine.suggest_trigram('dr', 'watson', 's', 3))
print('Context-aware ["it","is"] prefix "a":', engine.suggest_context_aware(['it','is'], 'a', 3))""")

md("""### 4–5. Prefix Matching & Top-3 Candidates""")

code("""# Test 10 different input prefixes (required)
prefix_results = engine.test_prefixes_suite()
for r in prefix_results:
    print(f"{r['description']:30s} | unigram: {r['unigram_top3']} | context: {r['context_aware_top3']}")""")

md("""### 6–8. Compare Prediction Methods on Held-Out Test Set""")

code("""autocomplete_results = evaluate_autocomplete_all_methods(engine, test_sentences, top_k=TOP_K_SUGGESTIONS)
for r in autocomplete_results:
    print(f"{r['method']:25s} Precision@{r['top_k']}={r['precision_at_k']:.4f} "
          f"Recall={r['recall_at_k']:.4f}  ({r['hits']}/{r['total_predictions']})")""")

code("""# Perplexity
perp = model.calculate_corpus_perplexity(test_sentences)
print(f'Interpolated trigram-backoff perplexity on held-out test: {perp:.2f}')""")

# ============================================================
md("""## Part C — Autocorrect""")

md("""### 1–2. Levenshtein Distance & Edit Distance Generation""")

code("""# Demo edit distance
print('kitten -> sitting:', levenshtein_distance('kitten', 'sitting'))
print('hte -> the:', levenshtein_distance('hte', 'the'))
print('edits1(hte):', sorted(list(generate_edits1('hte')))[:10], '...')""")

md("""### 3–7. Custom Levenshtein vs Library (pyspellchecker)""")

code("""# Build correctors
custom_corrector = CustomLevenshteinAutocorrect(model.unigrams, max_dist=2)
lib_corrector = PyspellcheckerAutocorrect(custom_words=list(model.unigrams.keys()))""")

code("""# 20+ deliberate misspellings with known intended corrections
test_dict = AUTOCORRECT_TEST_WORDS
print(f'Test cases: {len(test_dict)}')
for k, v in test_dict.items():
    print(f'  {k:15s} -> {v}')""")

code("""autocorrect_results = evaluate_autocorrect_suite(custom_corrector, lib_corrector, test_dict)
print(f"Custom Levenshtein Accuracy:  {autocorrect_results['custom_accuracy']:.1%}")
print(f"Library (pyspellchecker) Acc: {autocorrect_results['lib_accuracy']:.1%}")
print()
for d in autocorrect_results['details'][:5]:
    print(f"  {d['misspelled']:12s} | expected: {d['expected']:12s} | "
          f"custom: {d['custom_pred']:12s} ({'✓' if d['custom_hit'] else '✗'}) | "
          f"lib: {d['lib_pred']:12s} ({'✓' if d['lib_hit'] else '✗'})")""")

md("""### Ambiguous Corrections & Unknown Vocabulary""")

code("""print('Ambiguous cases (excluded from accuracy metrics):')
for word, alts in AUTOCORRECT_AMBIGUOUS.items():
    custom = custom_corrector.correct(word)
    lib = lib_corrector.correct(word)
    print(f'  {word:10s} -> custom: {custom:10s} | lib: {lib:10s} | alts: {alts}')""")

# ============================================================
md("""## Part D — Evaluation & Visualization""")

md("""### 1–4. Precision/Recall, Accuracy, Confusion Matrices, Algorithm Comparison""")

code("""# Autocomplete comparison chart
fig_ac = plot_autocomplete_comparison(autocomplete_results,
                                       save_path='outputs/figures/autocomplete_comparison.png')
plt.show()""")

code("""# Autocorrect comparison chart
fig_ac2 = plot_autocorrect_comparison(autocorrect_results,
                                       save_path='outputs/figures/autocorrect_comparison.png')
plt.show()""")

code("""# Confusion matrices for autocorrect
cm_custom, labels = autocorrect_confusion_matrix(autocorrect_results['details'], 'custom')
fig_cm1 = plot_confusion_matrix(cm_custom, labels,
                                 'Autocorrect: Custom Levenshtein',
                                 save_path='outputs/figures/confusion_custom.png')
plt.show()

cm_lib, _ = autocorrect_confusion_matrix(autocorrect_results['details'], 'lib')
fig_cm2 = plot_confusion_matrix(cm_lib, labels,
                                 'Autocorrect: Library (pyspellchecker)',
                                 save_path='outputs/figures/confusion_library.png')
plt.show()""")

md("""### 5. Top 20 Most Frequent Words Bar Chart""")

code("""fig_top = plot_top_words(model.unigrams, top_n=20,
                              save_path='outputs/figures/top20_words.png')
plt.show()""")

md("""### 6–7. Processing Speed & Memory Benchmarking""")

code("""# Sample words from test set for benchmarking
test_words = list(test_dict.keys()) * 5  # ~100 corrections
bench = benchmark_speed_and_memory(custom_corrector, lib_corrector, test_words, iterations=1)
print('=== Benchmark Results ===')
for k, v in bench.items():
    print(f'  {k}: {v}')""")

# ============================================================
md("""## Export Processed Data & Generate HTML Report""")

code("""# Save test set sentences
with open('data/processed/heldout_test_sentences.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['sentence'])
    for s in test_sentences:
        w.writerow([' '.join(s)])

# Save autocorrect test cases
with open('data/processed/autocorrect_test_cases.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['misspelled','expected'])
    for k, v in test_dict.items():
        w.writerow([k, v])

print('Exported processed data')""")

code("""# Prepare metadata for report
meta = {
    'dataset_name': 'The Adventures of Sherlock Holmes (Project Gutenberg #1661)',
    'dataset_source': 'https://www.gutenberg.org/ebooks/1661',
    'dataset_notes': 'Public domain, ~107k words, 19th-century British English',
    'corpus_chars': len(raw),
    'train_sentences': len(train_sentences),
    'test_sentences': len(test_sentences),
    'vocab_size': model.vocab_size,
    'total_tokens': sum(freq.values()),
    'bigram_types': len(model.bigrams),
    'trigram_types': len(model.trigrams),
    'train_fraction': TRAIN_FRACTION,
    'test_fraction': 1 - TRAIN_FRACTION,
    'seed': RANDOM_SEED,
    'top_k': TOP_K_SUGGESTIONS,
    'autocomplete_results': autocomplete_results,
    'autocorrect_results': autocorrect_results,
    'prefix_test_cases': prefix_results,
    'benchmark': bench,
    'kpis': {
        'Corpus Size': f'{len(raw):,} chars',
        'Vocabulary': f'{model.vocab_size:,}',
        'Train Sentences': f'{len(train_sentences):,}',
        'Test Sentences': f'{len(test_sentences):,}',
        'Best Autocomplete (Precision@3)': f"{max(r['precision_at_k'] for r in autocomplete_results):.1%}",
        'Custom Autocorrect Accuracy': f"{autocorrect_results['custom_accuracy']:.1%}",
        'Library Accuracy': f"{autocorrect_results['lib_accuracy']:.1%}",
    },
}

fig_map = {
    'autocomplete_comparison': Path('outputs/figures/autocomplete_comparison.png'),
    'autocorrect_comparison': Path('outputs/figures/autocorrect_comparison.png'),
    'confusion_custom': Path('outputs/figures/confusion_custom.png'),
    'confusion_library': Path('outputs/figures/confusion_library.png'),
    'top20_words': Path('outputs/figures/top20_words.png'),
}

report_path = generate_html_report(meta, fig_map, HTML_REPORT_PATH)
print(f'Report written: {report_path} ({report_path.stat().st_size/1024:,.0f} KB)')""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"display_name": "OIBSIP NLP",
                                "language": "python",
                                "name": "oibsip-nlp"}
out = ROOT / "notebooks" / "autocomplete_autocorrect.ipynb"
nbf.write(nb, out)
print(f'wrote {out} with {len(cells)} cells')
