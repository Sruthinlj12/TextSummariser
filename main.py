"""
main.py
───────
Entry point for the RAG PDF Text Summarizer pipeline.

Execution flow:
  1.  PDF Upload        — accept PDF path from CLI argument
  2.  Text Extraction   — extract raw text (pdfplumber)
  3.  Preprocessing     — clean, tokenize, lemmatize, chunk (NLTK + spaCy)
  4.  TF-IDF Indexing   — build vector index over chunks (scikit-learn)
  5.  Retrieval         — cosine similarity retrieval of top-k chunks
  6.  Context Building  — concatenate retrieved chunks
  7.  Summarization     — call OpenAI ChatGPT with context
  8.  Evaluation        — score with ROUGE metrics

Usage:
  python main.py <path_to_pdf>          (uses default query)
  python main.py <path_to_pdf> --query "Your custom query here"
  python main.py <path_to_pdf> --topk 7 --model gpt-4o

Example:
  python main.py sample.pdf
  python main.py report.pdf --topk 5 --model gpt-3.5-turbo
"""

import argparse
import sys
import textwrap

from pdf_loader    import extract_text_from_pdf
from preprocessing import preprocess_text
from rag_pipeline  import build_tfidf_index, retrieve_top_k, build_context
from summarizer    import generate_summary
from evaluation    import evaluate_summary, print_rouge_scores


# ─────────────────────────────────────────────────────────────────────────────
# Default retrieval query
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_QUERY = "Summarize the main ideas of this document."


# ─────────────────────────────────────────────────────────────────────────────
# Argument Parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RAG-based PDF Text Summarizer using TF-IDF + OpenAI ChatGPT",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              python main.py report.pdf
              python main.py report.pdf --topk 7 --model gpt-4o
              python main.py report.pdf --query "What are the key findings?"
        """),
    )
    parser.add_argument(
        "pdf_path",
        help="Path to the PDF file to summarize.",
    )
    parser.add_argument(
        "--query",
        default=DEFAULT_QUERY,
        help=f"Retrieval query (default: '{DEFAULT_QUERY}').",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=5,
        help="Number of top chunks to retrieve (default: 5).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=250,
        dest="chunk_size",
        help="Target word count per chunk (default: 250).",
    )
    parser.add_argument(
        "--model",
        default="gpt-3.5-turbo",
        help="OpenAI model to use for summarization (default: gpt-3.5-turbo).",
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Pretty Print Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _section(title: str) -> None:
    """Print a section header to the console."""
    print("\n" + "█" * 60)
    print(f"  {title}")
    print("█" * 60)


def _print_retrieved_chunks(
    retrieved: list[tuple[int, float, str]]
) -> None:
    """Display each retrieved chunk with its rank and similarity score."""
    _section("RETRIEVED DOCUMENT CHUNKS")
    for rank, (idx, score, text) in enumerate(retrieved, start=1):
        print(f"\n── Rank {rank}  |  Chunk #{idx}  |  Similarity: {score:.4f} ──")
        # Wrap long text for readability
        wrapped = textwrap.fill(text, width=80, initial_indent="  ",
                                subsequent_indent="  ")
        print(wrapped)


def _print_summary(summary: str) -> None:
    """Display the generated summary."""
    _section("GENERATED SUMMARY (OpenAI ChatGPT)")
    print()
    for paragraph in summary.split("\n"):
        if paragraph.strip():
            print(textwrap.fill(paragraph.strip(), width=80))
            print()


# ─────────────────────────────────────────────────────────────────────────────
# Main Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(
    pdf_path:   str,
    query:      str  = DEFAULT_QUERY,
    top_k:      int  = 5,
    chunk_size: int  = 250,
    model:      str  = "gpt-3.5-turbo",
) -> dict:
    """
    Orchestrate the full RAG pipeline from PDF to ROUGE scores.

    Args:
        pdf_path   (str): Path to the PDF file.
        query      (str): Retrieval query string.
        top_k      (int): Number of chunks to retrieve.
        chunk_size (int): Target words per chunk.
        model      (str): OpenAI model name.

    Returns:
        dict: {
            'summary':     str,
            'rouge_scores': dict,
            'retrieved':    list[tuple],
        }
    """
    # ── Step 1: Extract text from PDF ──────────────────────────────────────
    _section("STEP 1 — PDF TEXT EXTRACTION")
    raw_text = extract_text_from_pdf(pdf_path)

    # ── Step 2: Preprocess (NLTK + spaCy) + Chunking ───────────────────────
    _section("STEP 2 — PREPROCESSING (NLTK + spaCy) & CHUNKING")
    preprocessed_chunks, raw_chunks = preprocess_text(raw_text, chunk_size)

    if not preprocessed_chunks:
        print("[main] ERROR: No chunks produced. Check preprocessing output.")
        sys.exit(1)

    # ── Step 3: Build TF-IDF Index ─────────────────────────────────────────
    _section("STEP 3 — TF-IDF VECTORIZATION")
    vectorizer, doc_matrix = build_tfidf_index(preprocessed_chunks)

    # ── Step 4: Retrieve Top-K Chunks via Cosine Similarity ────────────────
    _section("STEP 4 — COSINE SIMILARITY RETRIEVAL")
    retrieved = retrieve_top_k(
        query, vectorizer, doc_matrix, raw_chunks, k=top_k
    )

    # ── Step 5: Build Context from Retrieved Chunks ────────────────────────
    _section("STEP 5 — CONTEXT BUILDING")
    context = build_context(retrieved)

    # Display retrieved chunks to the user
    _print_retrieved_chunks(retrieved)

    # ── Step 6: Generate Summary with ChatGPT ─────────────────────────────
    _section("STEP 6 — CHATGPT SUMMARIZATION")
    summary = generate_summary(context, model=model)
    _print_summary(summary)

    # ── Step 7: ROUGE Evaluation ──────────────────────────────────────────
    # Use the full raw document text as the reference for a comprehensive score
    _section("STEP 7 — ROUGE EVALUATION")
    rouge_scores = evaluate_summary(summary, raw_text)
    print_rouge_scores(rouge_scores)

    return {
        "summary":      summary,
        "rouge_scores": rouge_scores,
        "retrieved":    retrieved,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()

    print("\n" + "=" * 60)
    print("  RAG PDF TEXT SUMMARIZER")
    print("=" * 60)
    print(f"  PDF:        {args.pdf_path}")
    print(f"  Query:      {args.query}")
    print(f"  Top-K:      {args.topk}")
    print(f"  Chunk size: {args.chunk_size} words")
    print(f"  Model:      {args.model}")
    print("=" * 60)

    results = run_pipeline(
        pdf_path   = args.pdf_path,
        query      = args.query,
        top_k      = args.topk,
        chunk_size = args.chunk_size,
        model      = args.model,
    )

    print("\n✅ Pipeline complete.")
