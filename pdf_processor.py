"""
pdf_processor.py
----------------
Extracts and cleans text from PDF documents using PyMuPDF (fitz).
"""

import re
import fitz  # PyMuPDF


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract raw text from a PDF file.

    Args:
        pdf_path: Path to the PDF file (string or file-like object).

    Returns:
        Cleaned text string extracted from the PDF.
    """
    try:
        if hasattr(pdf_path, "read"):
            # Streamlit UploadedFile object
            pdf_bytes = pdf_path.read()
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        else:
            doc = fitz.open(pdf_path)
    except Exception as e:
        raise ValueError(f"Could not open PDF: {e}")

    full_text = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        if text.strip():
            full_text.append(text)

    doc.close()

    raw_text = "\n".join(full_text)
    cleaned_text = _clean_text(raw_text)
    return cleaned_text


def _clean_text(text: str) -> str:
    """
    Clean extracted PDF text by removing noise artifacts.

    Args:
        text: Raw extracted text.

    Returns:
        Cleaned text string.
    """
    # Remove excessive whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Remove standalone page numbers (e.g., "- 1 -", "Page 1", "1")
    text = re.sub(r'(?m)^\s*[-–]?\s*\d+\s*[-–]?\s*$', '', text)
    text = re.sub(r'(?i)page\s+\d+\s+of\s+\d+', '', text)

    # Remove form feed characters
    text = text.replace('\x0c', '\n')

    # Remove null bytes and control characters
    text = re.sub(r'[\x00-\x08\x0b\x0e-\x1f\x7f]', '', text)

    # Normalize unicode dashes and quotes
    text = text.replace('\u2019', "'").replace('\u2018', "'")
    text = text.replace('\u201c', '"').replace('\u201d', '"')
    text = text.replace('\u2013', '-').replace('\u2014', '-')

    # Collapse multiple spaces
    text = re.sub(r'[ \t]{2,}', ' ', text)

    # Strip trailing spaces per line
    lines = [line.rstrip() for line in text.split('\n')]
    text = '\n'.join(lines)

    return text.strip()


def get_document_metadata(pdf_path: str) -> dict:
    """
    Extract basic metadata from a PDF file.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        Dictionary containing page count and basic metadata.
    """
    try:
        if hasattr(pdf_path, "read"):
            pdf_bytes = pdf_path.read()
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        else:
            doc = fitz.open(pdf_path)

        metadata = {
            "page_count": len(doc),
            "title": doc.metadata.get("title", "Unknown"),
            "author": doc.metadata.get("author", "Unknown"),
            "format": doc.metadata.get("format", "PDF"),
        }
        doc.close()
        return metadata
    except Exception:
        return {"page_count": 0, "title": "Unknown", "author": "Unknown", "format": "PDF"}
