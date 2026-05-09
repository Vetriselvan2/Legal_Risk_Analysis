"""
clause_segmenter.py
-------------------
Segments legal document text into individual meaningful clauses.
Handles numbered clauses, lettered sub-clauses, and sentence boundaries.
"""

import re
from typing import List


# ── Constants ────────────────────────────────────────────────────────────────

MIN_WORDS = 10          # Discard clauses shorter than this
MAX_WORDS = 150         # Discard clauses longer than this (likely merged paragraphs)
MAX_CLAUSES = 25        # Hard cap for performance


# ── Public API ───────────────────────────────────────────────────────────────

def segment_clauses(text: str) -> List[str]:
    """
    Split document text into a list of clean, meaningful clauses.

    Strategy:
      1. Split on explicit clause markers (numbered / lettered headings).
      2. Split remaining chunks on sentence boundaries.
      3. Filter by word count.
      4. Deduplicate.
      5. Cap at MAX_CLAUSES.

    Args:
        text: Cleaned document text from pdf_processor.

    Returns:
        List of clause strings, max MAX_CLAUSES items.
    """
    # Step 1 – Split on numbered / lettered clause markers
    chunks = _split_on_clause_markers(text)

    # Step 2 – Further split long chunks on sentence boundaries
    sentences = []
    for chunk in chunks:
        if _word_count(chunk) > MAX_WORDS:
            sentences.extend(_split_on_sentences(chunk))
        else:
            sentences.append(chunk.strip())

    # Step 3 – Clean and filter
    clauses = []
    for s in sentences:
        s = _normalize(s)
        wc = _word_count(s)
        if MIN_WORDS <= wc <= MAX_WORDS:
            clauses.append(s)

    # Step 4 – Deduplicate (preserve order)
    clauses = _deduplicate(clauses)

    # Step 5 – Cap
    return clauses[:MAX_CLAUSES]


# ── Private helpers ──────────────────────────────────────────────────────────

def _split_on_clause_markers(text: str) -> List[str]:
    """
    Split text at legal clause numbering patterns such as:
      1.  /  1.1  /  (a)  /  (i)  /  CLAUSE 1  /  Article 1
    """
    # Pattern: start of line followed by numbering
    pattern = re.compile(
        r'(?m)(?=^\s*'
        r'(?:'
        r'\d+\.\d*\s+'          # 1. or 1.1
        r'|\(\s*[a-zA-Z]\s*\)\s+'  # (a) (b)
        r'|\(\s*[ivxlIVXL]+\s*\)\s+'  # (i) (ii)
        r'|(?:CLAUSE|ARTICLE|SECTION|SCHEDULE)\s+\d+'  # CLAUSE 1
        r')'
        r')'
    )
    parts = pattern.split(text)
    return [p.strip() for p in parts if p.strip()]


def _split_on_sentences(text: str) -> List[str]:
    """
    Split text into sentences using punctuation boundaries.
    Handles abbreviations and decimal numbers to avoid false splits.
    """
    # Protect common abbreviations
    abbrevs = ['Mr.', 'Mrs.', 'Dr.', 'Prof.', 'Sr.', 'Jr.', 'vs.', 'etc.',
               'i.e.', 'e.g.', 'approx.', 'Corp.', 'Ltd.', 'Inc.', 'Co.']
    protected = text
    for abbr in abbrevs:
        protected = protected.replace(abbr, abbr.replace('.', '<DOT>'))

    # Split on sentence-ending punctuation followed by whitespace + capital
    parts = re.split(r'(?<=[.;!?])\s+(?=[A-Z\(])', protected)

    # Restore abbreviations
    result = []
    for part in parts:
        result.append(part.replace('<DOT>', '.').strip())
    return result


def _normalize(text: str) -> str:
    """Normalize whitespace and strip leading clause numbers from clause text."""
    text = re.sub(r'\s+', ' ', text).strip()
    # Remove leading numbering artifacts
    text = re.sub(r'^[\d]+\.\d*\s+', '', text)
    text = re.sub(r'^\([a-zA-Z]\)\s+', '', text)
    return text


def _word_count(text: str) -> int:
    return len(text.split())


def _deduplicate(clauses: List[str]) -> List[str]:
    """Remove exact duplicates while preserving order."""
    seen = set()
    unique = []
    for clause in clauses:
        key = clause.lower().strip()
        if key not in seen:
            seen.add(key)
            unique.append(clause)
    return unique
