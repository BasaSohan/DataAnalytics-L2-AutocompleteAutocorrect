"""Self-contained HTML report generator for NLP algorithm comparison."""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Dict, List


def _fig_b64(path: Path) -> str:
    if path.exists():
        return base64.b64encode(path.read_bytes()).decode()
    return ""


def generate_html_report(
    meta: Dict,
    figure_paths: Dict[str, Path],
    save_path: Path
):
    """Write self-contained HTML report with embedded base64 figures."""
    kpis = meta.get("kpis", {})
    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-num">{v}</div><div class="kpi-label">{k}</div></div>'
        for k, v in kpis.items()
    )

    figs_html = ""
    for name, path in figure_paths.items():
        if path.exists():
            b64 = _fig_b64(path)
            figs_html += f"""
            <div class="fig-card">
              <h3>{name.replace('_', ' ').title()}</h3>
              <img src="data:image/png;base64,{b64}" alt="{name}">
            </div>"""

    ac_results = meta.get("autocomplete_results", [])
    ac_rows = ""
    for r in ac_results:
        ac_rows += f"""
        <tr>
            <td>{r.get('method','')}</td>
            <td>{r.get('top_k','')}</td>
            <td>{r.get('precision_at_k', 0):.4f}</td>
            <td>{r.get('recall_at_k', 0):.4f}</td>
            <td>{r.get('hits','')} / {r.get('total_predictions','')}</td>
        </tr>"""

    autocorrect_res = meta.get("autocorrect_results", {})
    ac_detail_rows = ""
    for d in autocorrect_res.get("details", []):
        ac_detail_rows += f"""
        <tr>
            <td>{d['misspelled']}</td>
            <td>{d['expected']}</td>
            <td>{d['custom_pred']}</td>
            <td>{'✓' if d['custom_hit'] else '✗'}</td>
            <td>{d['lib_pred']}</td>
            <td>{'✓' if d['lib_hit'] else '✗'}</td>
        </tr>"""

    prefix_rows = ""
    for tc in meta.get("prefix_test_cases", []):
        prefix_rows += f"""
        <tr>
            <td>{tc['description']}</td>
            <td>{tc['context']}</td>
            <td>{tc['prefix']}</td>
            <td>{', '.join(tc.get('unigram_top3', []))}</td>
            <td>{', '.join(tc.get('context_aware_top3', []))}</td>
        </tr>"""

    bench = meta.get("benchmark", {})
    bench_html = ""
    if bench:
        bench_html = f"""
        <div class="bench">
            <h3>Processing Speed & Memory Benchmark</h3>
            <table>
                <tr><th>Metric</th><th>Custom Levenshtein</th><th>Library (pyspellchecker)</th></tr>
                <tr><td>Total time ({bench.get('iterations',0)} iter × {bench.get('test_words',0)} words)</td>
                    <td>{bench.get('custom_total_sec',0):.3f} sec</td>
                    <td>{bench.get('lib_total_sec',0):.3f} sec</td></tr>
                <tr><td>Per-word latency</td>
                    <td>{bench.get('custom_per_word_us',0):.1f} μs</td>
                    <td>{bench.get('lib_per_word_us',0):.1f} μs</td></tr>
                <tr><td>Speedup factor (lib/custom)</td>
                    <td colspan="2">{bench.get('speedup_factor',0):.2f}x</td></tr>
            </table>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>NLP Algorithm Comparison: Autocomplete & Autocorrect</title>
<style>
  body {{ font-family: -apple-system, 'Segoe UI', Roboto, sans-serif;
         margin: 0; background: #f5f7fa; color: #1a2332; }}
  .wrap {{ max-width: 1100px; margin: 0 auto; padding: 32px 24px; }}
  header {{ background: linear-gradient(135deg, #0d47a1, #1976d2);
           color: #fff; padding: 40px 24px; text-align: center; }}
  header h1 {{ margin: 0 0 8px; font-size: 28px; }}
  header p {{ opacity: .85; margin: 0; }}
  .kpis {{ display: flex; gap: 16px; margin: 24px 0; flex-wrap: wrap; }}
  .kpi {{ flex: 1; min-width: 180px; background: #fff; border-radius: 12px;
         padding: 20px; box-shadow: 0 1px 4px rgba(0,0,0,.08); text-align: center; }}
  .kpi-num {{ font-size: 30px; font-weight: 700; color: #0d47a1; }}
  .kpi-label {{ font-size: 13px; color: #607080; margin-top: 4px; }}
  section {{ background: #fff; border-radius: 12px; padding: 24px 28px;
            margin: 20px 0; box-shadow: 0 1px 4px rgba(0,0,0,.06); }}
  h2 {{ color: #0d47a1; border-bottom: 2px solid #e3ecf7; padding-bottom: 8px; }}
  .fig-card {{ margin: 18px 0; }}
  .fig-card img {{ max-width: 100%; border: 1px solid #e3ecf7;
                  border-radius: 8px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 12px; border-bottom: 1px solid #eef2f7; }}
  th {{ background: #f0f5fb; color: #0d47a1; }}
  tr:hover td {{ background: #fafcff; }}
  .bench {{ margin-top: 20px; }}
  .note {{ background: #fff8e1; border-left: 4px solid #ffc107; padding: 12px 16px;
          border-radius: 4px; font-size: 14px; }}
  .tag {{ display: inline-block; background: #e3ecf7; color: #0d47a1;
         padding: 2px 8px; border-radius: 12px; font-size: 12px; margin-right: 4px; }}
  footer {{ text-align: center; color: #90a0b0; font-size: 12px; padding: 24px; }}
</style>
</head>
<body>
<header>
  <h1>NLP Algorithm Comparison: Autocomplete & Autocorrect</h1>
  <p>Oasis Infobyte Level 2 — Task 9 | Data: {meta.get('dataset_name','')}</p>
</header>
<div class="wrap">

  <div class="kpis">{kpi_html}</div>

  <section>
    <h2>Corpus & Preprocessing</h2>
    <p><b>{meta.get('dataset_name','')}</b> ({meta.get('dataset_source','')})</p>
    <div class="note">{meta.get('dataset_notes','')}</p>
    <p><b>Preprocessing:</b> NFKD normalization → sentence segmentation → word tokenization → lowercase → punctuation removal → stopword handling (configurable) → vocabulary construction</p>
    <p><b>Train/Test Split:</b> {meta.get('train_fraction',0)*100:.0f}% / {meta.get('test_fraction',0)*100:.0f}% sentence-level random split (seed={meta.get('seed',42)}) — zero leakage</p>
  </section>

  <section>
    <h2>Part A — Text Processing Summary</h2>
    <table>
        <tr><th>Metric</th><th>Value</th></tr>
        <tr><td>Corpus size (chars)</td><td>{meta.get('corpus_chars',0):,}</td></tr>
        <tr><td>Training sentences</td><td>{meta.get('train_sentences',0):,}</td></tr>
        <tr><td>Held-out test sentences</td><td>{meta.get('test_sentences',0):,}</td></tr>
        <tr><td>Vocabulary size</td><td>{meta.get('vocab_size',0):,}</td></tr>
        <tr><td>Total training tokens</td><td>{meta.get('total_tokens',0):,}</td></tr>
        <tr><td>Bigram types</td><td>{meta.get('bigram_types',0):,}</td></tr>
        <tr><td>Trigram types</td><td>{meta.get('trigram_types',0):,}</td></tr>
    </table>
  </section>

  <section>
    <h2>Part B — Autocomplete Evaluation (Top-{meta.get('top_k',3)})</h2>
    <table>
        <tr><th>Method</th><th>K</th><th>Precision@K</th><th>Recall@K</th><th>Hits / Total</th></tr>
        {ac_rows}
    </table>
    <p><b>Methods:</b>
       <span class="tag">Unigram Frequency</span>
       <span class="tag">Bigram (P(w|c))</span>
       <span class="tag">Trigram (P(w|c1,c2))</span>
       <span class="tag">Context-Aware (Interpolated)</span>
    </p>
  </section>

  <section>
    <h2>Part B — Prefix Test Cases (10 scenarios)</h2>
    <table>
        <tr><th>Description</th><th>Context</th><th>Prefix</th><th>Unigram Top-3</th><th>Context-Aware Top-3</th></tr>
        {prefix_rows}
    </table>
  </section>

  <section>
    <h2>Part C — Autocorrect Evaluation (20+ test cases)</h2>
    <table>
        <tr><th>Misspelled</th><th>Expected</th><th>Custom Levenshtein</th><th>Hit</th><th>Library (pyspellchecker)</th><th>Hit</th></tr>
        {ac_detail_rows}
    </table>
    <p><b>Custom Accuracy:</b> {autocorrect_res.get('custom_accuracy',0):.1%} | <b>Library Accuracy:</b> {autocorrect_res.get('lib_accuracy',0):.1%}</p>
    <div class="note">
        <b>Ambiguous cases</b> (excluded from accuracy): words with multiple equally-valid corrections
        or unknown vocabulary (e.g., "teh" → "the" vs "tech", "hllo" → "hello" vs "hallo", "qwertyz" → no close word).
        The library sometimes defaults to the first candidate alphabetically.
    </div>
  </section>

  <section>
    <h2>Part D — Algorithm Comparison Visualizations</h2>
    {figs_html}
    {bench_html}
  </section>

  <section>
    <h2>Limitations vs Production Keyboard Systems</h2>
    <ul>
        <li><b>Data scale:</b> Single 107k-word novel vs billions of words in production.</li>
        <li><b>Context length:</b> Trigrams only; production uses LSTMs/Transformers with 100+ token context.</li>
        <li><b>Personalization:</b> No user history adaptation, multi-language, or domain-specific models.</li>
        <li><b>Typing model:</b> Autocorrect uses static Levenshtein distance; production models finger-proximity, swipe trajectories, and multi-character errors.</li>
        <li><b>Speed:</b> DP Levenshtein is O(mn); production uses BK-tries or pre-computed edit neighborhoods for sub-millisecond latency.</li>
        <li><b>Evaluation:</b> Held-out sentences from same book (domain shift); production evaluates on live A/B tests.</li>
    </ul>
  </section>

</div>
<footer>Self-contained report — figures embedded as base64. Corpus: Project Gutenberg #1661 (public domain).</footer>
</body>
</html>"""
    save_path.write_text(html, encoding="utf-8")
    return save_path
