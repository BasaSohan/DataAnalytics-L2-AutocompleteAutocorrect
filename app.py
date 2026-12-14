"""Interactive Streamlit app for Autocomplete & Autocorrect."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pandas as pd
import streamlit as st

from config.settings import AUTOCORRECT_TEST_WORDS, TOP_K_SUGGESTIONS
from corpus_processing import load_raw_corpus, process_corpus, split_train_test
from ngram_model import NGramLanguageModel
from autocomplete import AutocompleteEngine
from autocorrect import (CustomLevenshteinAutocorrect, PyspellcheckerAutocorrect,
                         evaluate_autocorrect_suite)


@st.cache_resource
def load_pipeline():
    """Load corpus, train model, return engine and correctors."""
    raw = load_raw_corpus()
    sentences = process_corpus(raw)
    train, test = split_train_test(sentences, train_fraction=0.8, seed=42)

    model = NGramLanguageModel(alpha=0.01)
    model.fit(train)
    engine = AutocompleteEngine(model)

    custom_corr = CustomLevenshteinAutocorrect(model.unigrams, max_dist=2)
    lib_corr = PyspellcheckerAutocorrect(custom_words=list(model.unigrams.keys()))

    return engine, custom_corr, lib_corr, model, len(train), len(test), model.vocab_size


engine, custom_corr, lib_corr, model, n_train, n_test, vocab_sz = load_pipeline()

st.set_page_config(page_title="Autocomplete & Autocorrect", page_icon="🔤", layout="wide")

st.title("🔤 Autocomplete & Autocorrect Analytics Engine")
st.caption("Oasis Infobyte Level 2 — Task 9 | Corpus: Sherlock Holmes (Gutenberg #1661)")

# KPI row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Vocabulary", f"{vocab_sz:,}")
c2.metric("Training Sentences", f"{n_train:,}")
c3.metric("Test Sentences (held-out)", f"{n_test:,}")
c4.metric("Corpus Size", "~107k words")

tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Autocomplete",
    "✏️ Autocorrect",
    "📊 Evaluation",
    "📚 About",
])

# ---------------------------------------------------------------- AUTOCOMPLETE
with tab1:
    st.header("Next-Word Prediction & Prefix Completion")

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("Context-Aware (Interpolated Trigram Backoff)")
        context_text = st.text_input(
            "Previous words (space-separated)", "sherlock holmes"
        )
        prefix = st.text_input("Prefix to complete", "c")
        top_k = st.slider("Top-K suggestions", 1, 10, TOP_K_SUGGESTIONS)

        ctx = [w.lower() for w in context_text.split() if w]
        suggestions = engine.suggest_context_aware(ctx, prefix, top_k)

        if suggestions:
            st.write("**Suggestions:**")
            for i, (word, prob) in enumerate(suggestions, 1):
                st.write(f"{i}. **{word}** — P ≈ {prob:.4f}")
        else:
            st.info("No suggestions for this prefix/context.")

    with col2:
        st.subheader("Method Comparison for This Query")
        unigram_sug = engine.suggest_unigram_frequency(prefix, top_k)
        bigram_sug = engine.suggest_bigram(ctx[-1], prefix, top_k) if ctx else []
        trigram_sug = engine.suggest_trigram(ctx[-2], ctx[-1], prefix, top_k) if len(ctx) >= 2 else []

        comp_df = pd.DataFrame({
            "Rank": list(range(1, top_k + 1)),
            "Unigram (Freq)": [w for w, _ in unigram_sug] + [""] * (top_k - len(unigram_sug)),
            "Bigram": [w for w, _ in bigram_sug] + [""] * (top_k - len(bigram_sug)),
            "Trigram": [w for w, _ in trigram_sug] + [""] * (top_k - len(trigram_sug)),
            "Context-Aware": [w for w, _ in suggestions] + [""] * (top_k - len(suggestions)),
        })
        st.dataframe(comp_df, use_container_width=True)

    st.subheader("🧪 10 Prefix Test Suite Results")
    prefix_results = engine.test_prefixes_suite()
    pref_df = pd.DataFrame(prefix_results)
    st.dataframe(pref_df[["description", "context", "prefix", "unigram_top3", "context_aware_top3"]],
                 use_container_width=True)

# ---------------------------------------------------------------- AUTOCORRECT
with tab2:
    st.header("Spelling Correction: Custom Levenshtein vs Library")

    col1, col2 = st.columns(2)
    with col1:
        word = st.text_input("Word to correct", "teh")
        if word:
            custom_pred = custom_corr.correct(word)
            lib_pred = lib_corr.correct(word)
            dist = custom_corr.levenshtein_distance(word, custom_pred) if hasattr(custom_corr, 'levenshtein_distance') else "—"

            st.write("**Custom Levenshtein**")
            st.write(f"Prediction: **{custom_pred}**")
            cands = custom_corr.correct_candidates(word, top_k=5)
            cands_df = pd.DataFrame(cands, columns=["Candidate", "Freq", "Edit Distance"])
            st.dataframe(cands_df)

            st.write("**Library (pyspellchecker)**")
            st.write(f"Prediction: **{lib_pred}**")
            lib_cands = lib_corr.candidates(word)
            st.write(f"Candidates: {', '.join(sorted(list(lib_cands))[:10])}")

    with col2:
        st.subheader("📋 20+ Deliberate Test Cases")
        test_dict = AUTOCORRECT_TEST_WORDS
        results = evaluate_autocorrect_suite(custom_corr, lib_corr, test_dict)

        detail_rows = []
        for d in results["details"]:
            detail_rows.append({
                "Misspelled": d["misspelled"],
                "Expected": d["expected"],
                "Custom Pred": d["custom_pred"],
                "Custom ✓": "✅" if d["custom_hit"] else "❌",
                "Lib Pred": d["lib_pred"],
                "Lib ✓": "✅" if d["lib_hit"] else "❌",
                "Edit Dist": d["edit_distance"],
            })
        detail_df = pd.DataFrame(detail_rows)
        st.dataframe(detail_df, use_container_width=True)

        st.metric("Custom Accuracy", f"{results['custom_accuracy']:.1%}")
        st.metric("Library Accuracy", f"{results['lib_accuracy']:.1%}")

    st.subheader("⚠️ Ambiguous / Unknown Vocabulary Cases")
    from config.settings import AUTOCORRECT_AMBIGUOUS
    amb_rows = []
    for word, alts in AUTOCORRECT_AMBIGUOUS.items():
        amb_rows.append({
            "Input": word,
            "Custom": custom_corr.correct(word),
            "Library": lib_corr.correct(word),
            "Alternatives": ", ".join(alts) if alts else "N/A",
        })
    st.dataframe(pd.DataFrame(amb_rows), use_container_width=True)

# ---------------------------------------------------------------- EVALUATION
with tab3:
    st.header("Algorithm Comparison & Benchmarks")

    from evaluation import (evaluate_autocomplete_all_methods,
                            plot_autocomplete_comparison,
                            plot_autocorrect_comparison,
                            plot_top_words, plot_confusion_matrix,
                            autocorrect_confusion_matrix,
                            benchmark_speed_and_memory)

    autocomplete_results = evaluate_autocomplete_all_methods(
        engine, [], top_k=TOP_K_SUGGESTIONS  # test sentences empty for speed in app
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Autocomplete Precision@3 Comparison")
        ac_df = pd.DataFrame(autocomplete_results)
        if len(ac_df):
            st.bar_chart(ac_df.set_index("method")["precision_at_k"])

    with col2:
        st.subheader("Autocorrect Accuracy")
        acc_data = {
            "Custom Levenshtein": results["custom_accuracy"],
            "Library (pyspellchecker)": results["lib_accuracy"],
        }
        st.bar_chart(pd.Series(acc_data))

    st.subheader("Top 20 Words")
    fig_top = plot_top_words(model.unigrams, top_n=20)
    st.pyplot(fig_top)

    st.subheader("⚡ Speed Benchmark")
    test_words = list(test_dict.keys()) * 20
    bench = benchmark_speed_and_memory(custom_corr, lib_corr, test_words, iterations=2)
    bench_df = pd.DataFrame([{
        "Metric": "Total time (2 iter)",
        "Custom (μs/word)": f"{bench['custom_per_word_us']:.1f}",
        "Library (μs/word)": f"{bench['lib_per_word_us']:.1f}",
    }, {
        "Metric": "Speedup factor (lib/custom)",
        "Custom (μs/word)": f"{bench['speedup_factor']:.2f}x",
        "Library (μs/word)": "—",
    }])
    st.dataframe(bench_df, use_container_width=True)

# ---------------------------------------------------------------- ABOUT
with tab4:
    st.header("About This Project")
    st.markdown("""
    **Task:** Build and evaluate autocomplete and autocorrect algorithms using real text corpora.

    **Dataset:** *The Adventures of Sherlock Holmes* (Project Gutenberg eBook #1661)
    - ~607k characters, ~107k words, 1,600+ sentences
    - Public domain in USA, downloaded from [gutenberg.org](https://www.gutenberg.org/ebooks/1661)

    **Pipeline:**
    1. **Text Processing** — NFKD normalization → sentence segmentation → word tokenization → lowercase → punctuation removal → optional stopword removal → vocabulary
    2. **Language Models** — Unigram frequencies, Bigram P(w|c), Trigram P(w|c1,c2), Interpolated backoff (λ₁,λ₂,λ₃ = 0.5, 0.35, 0.15)
    3. **Autocomplete** — Prefix matching + probabilistic ranking; context-aware suggestions
    4. **Autocorrect** — Custom Levenshtein DP + frequency ranking vs `pyspellchecker` library
    5. **Evaluation** — Precision@K / Recall@K for autocomplete; Accuracy / Precision / Recall for autocorrect; Confusion matrices; Speed benchmarking

    **Key Design Decisions:**
    - **Train/test leakage prevention:** Sentence-level 80/20 random split (seed=42) BEFORE vocabulary construction
    - **Smoothing:** Add-alpha (α=0.01) for all n-gram probabilities
    - **Autocorrect candidates:** Edit distance 1 → edit distance 2 → fallback to top unigrams
    - **Ambiguity handling:** Documented ambiguous cases (multiple equally-valid corrections) excluded from accuracy

    **Limitations vs Production:**
    - Corpus size: 107k words vs billions in production
    - Context: Trigrams only vs 100+ token Transformer context
    - No personalization, multi-language, swipe/trajectory modeling
    - Levenshtein DP is O(mn); production uses BK-tries/neighborhood pre-computation
    """)
