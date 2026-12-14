"""Central configuration for the autocomplete/autocorrect NLP project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- paths
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "outputs" / "figures"
REPORTS_DIR = ROOT / "outputs" / "reports"

CORPUS_TXT = DATA_RAW / "sherlock.txt"
TOKENS_CSV = DATA_PROCESSED / "tokens.csv"
VOCAB_CSV = DATA_PROCESSED / "vocabulary.csv"
BIGRAM_CSV = DATA_PROCESSED / "bigram_counts.csv"
TRIGRAM_CSV = DATA_PROCESSED / "trigram_counts.csv"
TEST_SET_CSV = DATA_PROCESSED / "heldout_test_sentences.csv"
AUTOCORRECT_CASES_CSV = DATA_PROCESSED / "autocorrect_test_cases.csv"
HTML_REPORT_PATH = REPORTS_DIR / "nlp_algorithm_comparison.html"

# ---------------------------------------------------------------- dataset
DATASET = {
    "name": "The Adventures of Sherlock Holmes (Project Gutenberg eBook #1661)",
    "author": "Arthur Conan Doyle",
    "source": "https://www.gutenberg.org/ebooks/1661",
    "license": "Project Gutenberg License (public domain in the USA)",
    "notes": (
        "Single 19th-century British English novel (~107k words). Chosen because "
        "it is public domain, mid-sized (fast to model), and stylistically "
        "consistent. Limitations: small vocabulary vs modern web text; no "
        "proper nouns beyond the cast; period spelling."
    ),
}

# ---------------------------------------------------------------- preprocessing
GUTENBERG_START_MARK = "*** START OF THE PROJECT GUTENBERG EBOOK"
GUTENBERG_END_MARK = "*** END OF THE PROJECT GUTENBERG EBOOK"

# ---------------------------------------------------------------- split
TRAIN_FRACTION = 0.8           # first 80% of sentences -> train, last 20% holdout
RANDOM_SEED = 42

# ---------------------------------------------------------------- n-gram models
NGRAM_SMOOTHING_ALPHA = 0.01   # add-alpha smoothing for unseen contexts
TOP_K_SUGGESTIONS = 3          # required top-3 candidates
TOP_K_EVAL = 3                 # evaluate top-k accuracy at k=3

# ---------------------------------------------------------------- autocorrect
MAX_EDIT_DISTANCE = 2          # production-typical bound
AUTOCORRECT_TEST_WORDS = {
    # misspelled -> intended (deliberate, unambiguous targets)
    "hte": "the", "teh": "the", "thier": "their", "recieve": "receive",
    "seperate": "separate", "occured": "occurred", "definately": "definitely",
    "accomodate": "accommodate", "beleive": "believe", "wierd": "weird",
    "grammer": "grammar", "tommorow": "tomorrow", "wich": "which",
    "adress": "address", "nessecary": "necessary", "publically": "publicly",
    "refrence": "reference", "calender": "calendar", "sucess": "success",
    "existance": "existence", "occurence": "occurrence", "harrass": "harass",
    "embarass": "embarrass", "maintenence": "maintenance",
}
AUTOCORRECT_AMBIGUOUS = {
    # deliberately ambiguous / unknown-vocabulary cases, kept OUT of accuracy
    "teh": ["the", "tech"],          # close to two real words
    "hllo": ["hello", "hallo"],      # two equally-distant candidates
    "qwertyz": None,                 # unknown vocabulary (no close word)
    "xqz": None,                     # unknown vocabulary
}

# ---------------------------------------------------------------- benchmarking
BENCH_WORDS_SAMPLE = 2000      # words sampled for speed benchmark
