"""
rag_pipeline.py
───────────────
Retrieval-Augmented Generation (RAG) retrieval layer.

Responsibilities:
  1. Build a TF-IDF index from document chunks.
  2. Accept a natural-language query.
  3. Use cosine similarity to retrieve the top-k most relevant chunks.

Libraries: scikit-learn (TfidfVectorizer, cosine_similarity)
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise         import cosine_similarity


# ─────────────────────────────────────────────────────────────────────────────
# 1. Build TF-IDF Index
# ─────────────────────────────────────────────────────────────────────────────

def build_tfidf_index(
    chunks: list[str]
) -> tuple[TfidfVectorizer, np.ndarray]:
    """
    Fit a TF-IDF vectorizer on the provided text chunks and transform them
    into a document-term matrix.

    TF-IDF (Term Frequency–Inverse Document Frequency) weights each term by
    how frequently it appears in a chunk and how rare it is across all chunks,
    helping surface the most distinctive words.

    Args:
        chunks (list[str]): Preprocessed text chunks from the document.

    Returns:
        tuple:
          - vectorizer  (TfidfVectorizer): Fitted vectorizer (stores vocabulary).
          - doc_matrix  (np.ndarray):      Shape (n_chunks, n_features).
    """
    if not chunks:
        raise ValueError("[rag_pipeline] ERROR: Cannot build index from empty chunk list.")

    # sublinear_tf=True applies log normalization to term frequencies,
    # which reduces the dominance of very frequent terms.
    vectorizer = TfidfVectorizer(
        sublinear_tf=True,
        max_df=0.95,          # ignore terms appearing in >95% of chunks
        min_df=1,             # keep terms appearing in at least 1 chunk
        ngram_range=(1, 2),   # unigrams + bigrams for richer matching
    )

    doc_matrix = vectorizer.fit_transform(chunks)
    print(f"[rag_pipeline] TF-IDF index built → "
          f"{doc_matrix.shape[0]} chunks × {doc_matrix.shape[1]} features.")
    return vectorizer, doc_matrix


# ─────────────────────────────────────────────────────────────────────────────
# 2. Retrieve Top-K Relevant Chunks
# ─────────────────────────────────────────────────────────────────────────────

def retrieve_top_k(
    query:       str,
    vectorizer:  TfidfVectorizer,
    doc_matrix:  np.ndarray,
    raw_chunks:  list[str],
    k:           int = 5,
) -> list[tuple[int, float, str]]:
    """
    Given a query string, retrieve the top-k most relevant document chunks
    using cosine similarity in TF-IDF space.

    Cosine similarity measures the angle between two vectors; a score of 1
    means identical direction (highly relevant), 0 means orthogonal (unrelated).

    Args:
        query      (str):             Natural-language query string.
        vectorizer (TfidfVectorizer): Fitted TF-IDF vectorizer.
        doc_matrix (np.ndarray):      Pre-computed document-term matrix.
        raw_chunks (list[str]):       Original (un-preprocessed) chunks for display.
        k          (int):             Number of top chunks to retrieve (default 5).

    Returns:
        list[tuple[int, float, str]]:
            Each tuple contains (chunk_index, similarity_score, chunk_text).
            Sorted by similarity score descending.
    """
    if k > len(raw_chunks):
        k = len(raw_chunks)

    # Transform query into the same TF-IDF vector space
    query_vector = vectorizer.transform([query])

    # Compute cosine similarity between the query and every document chunk
    similarities = cosine_similarity(query_vector, doc_matrix).flatten()

    # Get indices of the top-k highest similarity scores (descending order)
    top_k_indices = np.argsort(similarities)[::-1][:k]

    results = []
    print(f"\n[rag_pipeline] Top-{k} retrieved chunks for query: '{query}'")
    print("─" * 60)
    for rank, idx in enumerate(top_k_indices, start=1):
        score = similarities[idx]
        chunk = raw_chunks[idx]
        print(f"  Rank {rank} | Chunk #{idx} | Similarity: {score:.4f}")
        print(f"  Preview: {chunk[:120].replace(chr(10), ' ')}...")
        print()
        results.append((int(idx), float(score), chunk))

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 3. Build Context String from Retrieved Chunks
# ─────────────────────────────────────────────────────────────────────────────

def build_context(retrieved: list[tuple[int, float, str]]) -> str:
    """
    Concatenate the text of retrieved chunks into a single context string
    that will be passed to the language model for summarization.

    Args:
        retrieved (list[tuple[int, float, str]]): Output of `retrieve_top_k`.

    Returns:
        str: Combined context with chunk separators.
    """
    parts = [chunk_text for (_, _, chunk_text) in retrieved]
    context = "\n\n---\n\n".join(parts)
    print(f"[rag_pipeline] Context built: {len(context)} characters from "
          f"{len(parts)} chunk(s).\n")
    return context
