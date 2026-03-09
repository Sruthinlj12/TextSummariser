"""
pdf_loader.py
─────────────
Module responsible for extracting raw text from a PDF file.

Library used: pdfplumber
  - Handles multi-page PDFs gracefully.
  - Preserves text layout better than PyPDF2 for most documents.
"""

import pdfplumber


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract and return all text from a PDF file.

    Args:
        pdf_path (str): Absolute or relative path to the PDF file.

    Returns:
        str: Concatenated plain text extracted from every page.

    Raises:
        FileNotFoundError: If the PDF file does not exist at the given path.
        ValueError: If the PDF contains no extractable text.
    """
    extracted_pages = []

    try:
        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            print(f"[pdf_loader] Opened '{pdf_path}' — {total_pages} page(s) found.")

            for page_num, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text()
                if page_text:
                    extracted_pages.append(page_text)
                    print(f"[pdf_loader]   Page {page_num}/{total_pages} — "
                          f"{len(page_text)} characters extracted.")
                else:
                    print(f"[pdf_loader]   Page {page_num}/{total_pages} — "
                          f"No text found (may be image-based).")

    except FileNotFoundError:
        raise FileNotFoundError(f"[pdf_loader] ERROR: File not found → '{pdf_path}'")

    if not extracted_pages:
        raise ValueError(
            "[pdf_loader] ERROR: No text could be extracted from the PDF. "
            "The document may be scanned or image-only."
        )

    # Join pages with a newline separator so sentence boundaries are preserved
    full_text = "\n".join(extracted_pages)
    print(f"[pdf_loader] Total text length: {len(full_text)} characters.\n")
    return full_text
