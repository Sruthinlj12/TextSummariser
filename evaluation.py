"""
evaluation.py
─────────────
Evaluates a generated summary against a reference text using ROUGE metrics.

ROUGE (Recall-Oriented Understudy for Gisting Evaluation) measures the overlap
between machine-generated text and reference text:
  - ROUGE-1  : unigram overlap
  - ROUGE-2  : bigram overlap
  - ROUGE-L  : longest common subsequence (reflects fluency / order)

All scores are reported as F1 (harmonic mean of precision and recall).

Library: rouge-score (pip install rouge-score)
"""

from rouge_score import rouge_scorer


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation Function
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_summary(
    generated_summary: str,
    reference_text:    str,
) -> dict[str, dict[str, float]]:
    """
    Compute ROUGE-1, ROUGE-2, and ROUGE-L F1 scores between a generated
    summary and a reference text.

    Args:
        generated_summary (str): The summary produced by the ChatGPT model.
        reference_text    (str): The reference text to evaluate against.
                                 This can be the full document text or an
                                 extractive summary baseline.

    Returns:
        dict: {
            'rouge1': {'precision': float, 'recall': float, 'fmeasure': float},
            'rouge2': {'precision': float, 'recall': float, 'fmeasure': float},
            'rougeL': {'precision': float, 'recall': float, 'fmeasure': float},
        }
    """
    if not generated_summary.strip():
        raise ValueError("[evaluation] ERROR: Generated summary is empty.")
    if not reference_text.strip():
        raise ValueError("[evaluation] ERROR: Reference text is empty.")

    # Instantiate scorer for all three ROUGE variants
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True   # stem tokens before matching (improves recall)
    )

    scores = scorer.score(reference_text, generated_summary)

    # Convert named-tuple values to plain dicts for easy serialization
    results = {}
    for metric, score in scores.items():
        results[metric] = {
            "precision": round(score.precision, 4),
            "recall":    round(score.recall,    4),
            "fmeasure":  round(score.fmeasure,  4),
        }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Pretty-Print Helper
# ─────────────────────────────────────────────────────────────────────────────

def print_rouge_scores(scores: dict[str, dict[str, float]]) -> None:
    """
    Print ROUGE scores in a formatted table.

    Args:
        scores (dict): Output of `evaluate_summary`.
    """
    print("\n" + "═" * 55)
    print("  ROUGE EVALUATION SCORES")
    print("═" * 55)
    print(f"  {'Metric':<12} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("─" * 55)
    for metric, vals in scores.items():
        label = metric.upper()
        print(
            f"  {label:<12} "
            f"{vals['precision']:>10.4f} "
            f"{vals['recall']:>10.4f} "
            f"{vals['fmeasure']:>10.4f}"
        )
    print("═" * 55 + "\n")
