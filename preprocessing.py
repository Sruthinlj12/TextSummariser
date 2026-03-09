"""
preprocessing.py
────────────────
Text preprocessing pipeline using NLTK and spaCy.

Steps performed:
  1. Sentence tokenization          (NLTK)
  2. Stopword removal               (NLTK stopwords corpus)
  3. Lemmatization                  (spaCy en_core_web_sm)
  4. Chunking into word-count slabs (custom logic, 200–300 words per chunk)

First-time setup (run once):
  python -m nltk.downloader punkt punkt_tab stopwords
  python -m spacy download en_core_web_sm
"""

import re
import nltk
import spacy

# ── Download required NLTK data if not already present ──────────────────────
nltk.download("punkt",     quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

from nltk.tokenize import sent_tokenize
from nltk.corpus   import stopwords

# ── Load spaCy English model ─────────────────────────────────────────────────
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    raise OSError(
        "[preprocessing] spaCy model 'en_core_web_sm' not found.\n"
        "Run:  python -m spacy download en_core_web_sm"
    )

# Cache English stopwords set for fast lookup
STOP_WORDS = set(stopwords.words("english"))


# ─────────────────────────────────────────────────────────────────────────────
# 1. Text Cleaning
# ─────────────────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Remove noise from raw extracted text:
      - Replace excessive whitespace / newlines with single spaces.
      - Strip leading / trailing whitespace.

    Args:
        text (str): Raw text string from the PDF extractor.

    Returns:
        str: Lightly cleaned text.
    """
    # Collapse multiple newlines and carriage returns into a space
    text = re.sub(r"[\r\n]+", " ", text)
    # Collapse multiple spaces into one
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Sentence Tokenization  (NLTK)
# ─────────────────────────────────────────────────────────────────────────────

def tokenize_sentences(text: str) -> list[str]:
    """
    Split the cleaned text into a list of sentences using NLTK's
    Punkt sentence tokenizer.

    Args:
        text (str): Cleaned text string.

    Returns:
        list[str]: List of individual sentences.
    """
    sentences = sent_tokenize(text)
    print(f"[preprocessing] Sentence tokenization → {len(sentences)} sentences.")
    return sentences


# ─────────────────────────────────────────────────────────────────────────────
# 3. Stopword Removal + Lemmatization  (NLTK stopwords + spaCy)
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_sentence(sentence: str) -> str:
    """
    For a single sentence:
      - Tokenize with spaCy.
      - Remove punctuation-only tokens and NLTK stopwords.
      - Lemmatize surviving tokens using spaCy.

    Args:
        sentence (str): A raw sentence string.

    Returns:
        str: Space-joined lemmatized, filtered tokens.
    """
    doc = nlp(sentence)
    tokens = [
        token.lemma_.lower()
        for token in doc
        if not token.is_punct                   # drop punctuation
        and not token.is_space                  # drop whitespace tokens
        and token.lower_ not in STOP_WORDS      # drop stopwords
        and len(token.lemma_.strip()) > 1       # drop single characters
    ]
    return " ".join(tokens)


def preprocess_sentences(sentences: list[str]) -> list[str]:
    """
    Apply `preprocess_sentence` to every sentence in the list.

    Args:
        sentences (list[str]): Raw sentences from the tokenizer.

    Returns:
        list[str]: Preprocessed (lemmatized, stopword-free) sentences.
    """
    preprocessed = [preprocess_sentence(s) for s in sentences]
    # Filter out sentences that became empty after preprocessing
    preprocessed = [s for s in preprocessed if s.strip()]
    print(f"[preprocessing] After filtering → {len(preprocessed)} non-empty sentences.")
    return preprocessed


# ─────────────────────────────────────────────────────────────────────────────
# 4. Chunking
# ─────────────────────────────────────────────────────────────────────────────

def chunk_sentences(sentences: list[str], chunk_size: int = 250) -> list[str]:
    """
    Group sentences into chunks so that each chunk contains approximately
    `chunk_size` words (200–300 words).  The chunking is word-count based,
    not character based, which gives more semantically coherent segments.

    Args:
        sentences  (list[str]): List of (optionally preprocessed) sentences.
        chunk_size (int):       Target number of words per chunk (default 250).

    Returns:
        list[str]: List of text chunks ready for TF-IDF indexing.
    """
    chunks    = []
    current   = []
    word_count = 0

    for sentence in sentences:
        words_in_sentence = len(sentence.split())
        current.append(sentence)
        word_count += words_in_sentence

        if word_count >= chunk_size:
            chunks.append(" ".join(current))
            current    = []
            word_count = 0

    # Append any remaining sentences as the final (possibly smaller) chunk
    if current:
        chunks.append(" ".join(current))

    print(f"[preprocessing] Chunking → {len(chunks)} chunk(s) "
          f"(target ≈ {chunk_size} words each).")
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# 5. Full Preprocessing Pipeline  (convenience wrapper)
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_text(
    raw_text:   str,
    chunk_size: int = 250
) -> tuple[list[str], list[str]]:
    """
    End-to-end preprocessing:
      raw_text  →  clean  →  sentence tokenize  →  preprocess  →  chunk

    Returns BOTH the preprocessed chunks (used for TF-IDF indexing) AND the
    original raw sentence chunks (used as human-readable context for ChatGPT).

    Args:
        raw_text   (str): Full text extracted from the PDF.
        chunk_size (int): Target words per chunk.

    Returns:
        tuple:
          - preprocessed_chunks (list[str]): Cleaned/lemmatized text chunks.
          - raw_chunks          (list[str]): Original text chunks (for prompting).
    """
    print("[preprocessing] Starting preprocessing pipeline...")

    # Step 1 – Clean
    cleaned = clean_text(raw_text)

    # Step 2 – Sentence tokenize (NLTK)
    sentences = tokenize_sentences(cleaned)

    # Step 3 – Preprocess each sentence (spaCy lemmatize + stopword removal)
    preprocessed_sentences = preprocess_sentences(sentences)

    # Step 4 – Chunk (preprocessed version — used for TF-IDF)
    preprocessed_chunks = chunk_sentences(preprocessed_sentences, chunk_size)

    # Also chunk the *original* sentences for human-readable context
    raw_chunks = chunk_sentences(sentences, chunk_size)

    print("[preprocessing] Preprocessing complete.\n")
    return preprocessed_chunks, raw_chunks
