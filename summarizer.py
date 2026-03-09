"""
summarizer.py
─────────────
Generates a concise, structured summary using the OpenAI ChatGPT API.

Reads the OPENAI_API_KEY from the environment variable of the same name.
Set it before running:
  Windows PowerShell:  $env:OPENAI_API_KEY = "your-key-here"
  Windows CMD:         set OPENAI_API_KEY=your-key-here
  Linux / macOS:       export OPENAI_API_KEY="your-key-here"

Model used: gpt-3.5-turbo (cost-efficient; switch to gpt-4o for higher quality)
"""

import os
from openai import OpenAI

# ─────────────────────────────────────────────────────────────────────────────
# Initialize the OpenAI client
# The API key is read automatically from the OPENAI_API_KEY environment variable.
# ─────────────────────────────────────────────────────────────────────────────

def _get_client() -> OpenAI:
    """
    Instantiate and return an OpenAI client.
    Raises a clear error if the API key is missing.
    """
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError(
            "[summarizer] ERROR: OPENAI_API_KEY environment variable is not set.\n"
            "  PowerShell:  $env:OPENAI_API_KEY = 'your-key-here'\n"
            "  CMD:         set OPENAI_API_KEY=your-key-here\n"
            "  Linux/macOS: export OPENAI_API_KEY='your-key-here'"
        )
    return OpenAI(api_key=api_key)


# ─────────────────────────────────────────────────────────────────────────────
# Summary Generation
# ─────────────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are an expert document analyst specializing in concise, accurate summarization.
Your task is to summarize the provided document excerpts clearly and completely.
"""

_USER_PROMPT_TEMPLATE = """\
Below are the most relevant excerpts from a document, retrieved using a \
TF-IDF-based semantic search:

{context}

Based exclusively on these excerpts, write a well-structured summary that:
1. Captures the main ideas and key arguments.
2. Highlights any important findings, conclusions, or recommendations.
3. Is written in clear, professional prose (3–6 paragraphs).
4. Does NOT include information beyond what is provided above.

Summary:
"""


def generate_summary(
    context: str,
    model:   str = "gpt-3.5-turbo",
    max_tokens: int = 1024,
    temperature: float = 0.3,
) -> str:
    """
    Send the retrieved context to OpenAI ChatGPT and obtain a structured summary.

    Args:
        context     (str): Concatenated document chunks from the RAG retrieval step.
        model       (str): OpenAI model identifier (default: 'gpt-3.5-turbo').
        max_tokens  (int): Maximum tokens in the generated response.
        temperature (float): Sampling temperature — lower = more deterministic.

    Returns:
        str: The generated summary text.
    """
    client = _get_client()

    user_message = _USER_PROMPT_TEMPLATE.format(context=context)

    print(f"[summarizer] Sending context to OpenAI ({model}) ...")
    print(f"[summarizer] Context size: {len(context)} chars → "
          f"≈{len(context.split())} words.")

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
    )

    summary = response.choices[0].message.content.strip()

    usage = response.usage
    print(f"[summarizer] Tokens used — "
          f"prompt: {usage.prompt_tokens}, "
          f"completion: {usage.completion_tokens}, "
          f"total: {usage.total_tokens}.\n")

    return summary
