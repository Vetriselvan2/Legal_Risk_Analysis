"""
main.py
-------
Core pipeline orchestrator for the AI Legal Document Risk Analysis System.
Coordinates all modules and produces the final structured analysis output.
"""

import re
import numpy as np
from typing import List, Dict, Tuple, Optional

from pdf_processor import extract_text_from_pdf
from clause_segmenter import segment_clauses
from ml_model import get_embeddings, classify_clause, get_semantic_risk_score
from ambiguity_detector import detect_ambiguity
from rag_engine import get_rag_engine
from ai_engine import generate_explanation, generate_document_summary


# ── Pattern Scoring Registry ──────────────────────────────────────────────────

CRITICAL_PATTERNS = [
    r'\boverride\s+(?:any\s+)?(?:law|legislation|regulation|statute)\b',
    r'\bwaive[sd]?\s+(?:all\s+)?(?:legal\s+)?rights?\b',
    r'\bno\s+legal\s+action\b',
    r'\bwaive[sd]?\s+(?:the\s+)?right\s+to\s+(?:sue|court|trial|arbitration)\b',
    r'\bwaive[sd]?\s+(?:all\s+)?claims?\b',
    r'\bsupersede[sd]?\s+(?:applicable|all|any)\s+(?:law|regulation)\b',
]

HIGH_PATTERNS = [
    r'\bwithout\s+(?:prior\s+)?notice\b',
    r'\bterminate[sd]?\b',
    r'\bnot\s+liable\b',
    r'\bno\s+(?:legal\s+)?liability\b',
    r'\bimmediately\s+terminate\b',
    r'\bsuspend\s+(?:your\s+)?(?:account|service|access)\b',
    r'\bat\s+(?:its|our|their)\s+(?:sole\s+)?discretion\b',
    r'\birrevocable\b',
    r'\bperpetual\s+license\b',
]

MEDIUM_PATTERNS = [
    r'\bpenalt(?:y|ies)\b',
    r'\bnon-refundable\b',
    r'\bhidden\s+(?:fee|charge)\b',
    r'\bdata\s+shar(?:ing|e[sd]?)\b',
    r'\bthird.party\s+(?:shar|transf|disclos)\b',
    r'\bbinding\s+arbitration\b',
    r'\bclass\s+action\b',
    r'\bjury\s+(?:trial|waiver)\b',
    r'\bautomatic(?:ally)?\s+renew\b',
    r'\bmodif(?:y|ied|ication)\s+(?:price|fee|rate|term)\b',
]

CRITICAL_SCORE_ADD = 30
HIGH_SCORE_ADD = 20
MEDIUM_SCORE_ADD = 10
CRITICAL_FLOOR = 70   # Force score ≥ this if critical pattern detected


# ── Hybrid Risk Scoring ────────────────────────────────────────────────────────

def compute_pattern_score(clause: str) -> Tuple[float, str, bool]:
    """
    Compute pattern-based risk score for a clause.

    Returns:
        Tuple of (score_addition, highest_pattern_level, is_critical).
    """
    text = clause.lower()
    is_critical = False
    score = 0.0
    level = "NONE"

    for pattern in CRITICAL_PATTERNS:
        if re.search(pattern, text):
            score += CRITICAL_SCORE_ADD
            is_critical = True
            level = "CRITICAL"
            break

    for pattern in HIGH_PATTERNS:
        if re.search(pattern, text):
            score += HIGH_SCORE_ADD
            if level not in ("CRITICAL",):
                level = "HIGH"

    for pattern in MEDIUM_PATTERNS:
        if re.search(pattern, text):
            score += MEDIUM_SCORE_ADD
            if level not in ("CRITICAL", "HIGH"):
                level = "MEDIUM"

    return score, level, is_critical


def compute_structure_score(clause: str) -> float:
    """
    Score a clause based on structural complexity.

    Returns:
        Score addition (0, 5, or 10).
    """
    word_count = len(clause.split())
    comma_count = clause.count(',')
    score = 0.0
    if word_count > 25:
        score += 5
    if comma_count > 3:
        score += 5
    return score


def compute_composite_risk_score(
    semantic_score: float,
    ambiguity_score: float,
    pattern_score: float,
    structure_score: float,
    is_critical: bool,
) -> float:
    """
    Compute the final composite risk score using the hybrid formula.

    Formula:
        score = (semantic * 0.6) + (ambiguity * 0.2) + pattern + structure

    Returns:
        Final risk score clamped to [0, 100].
    """
    raw = (semantic_score * 0.6) + (ambiguity_score * 0.2) + pattern_score + structure_score

    if is_critical:
        raw = max(raw, CRITICAL_FLOOR)

    return round(min(raw, 100.0), 2)


def get_risk_level(score: float) -> str:
    """Map a risk score to a risk level label."""
    if score >= 65:
        return "HIGH"
    elif score >= 35:
        return "MEDIUM"
    return "LOW"


# ── Document-Level Scoring ─────────────────────────────────────────────────────

def compute_overall_score(clause_results: List[Dict]) -> float:
    """
    Compute an aggregate document risk score from all clause scores.
    Weights top clauses more heavily.

    Args:
        clause_results: List of clause analysis dicts, sorted by risk score (desc).

    Returns:
        Overall document risk score 0–100.
    """
    if not clause_results:
        return 0.0

    scores = [c["risk_score"] for c in clause_results]

    # Weighted average: top clause = 40%, rest distributed across remaining
    if len(scores) == 1:
        return scores[0]

    top_weight = 0.4
    rest_weight = 0.6

    top_score = scores[0]
    rest_avg = np.mean(scores[1:]) if len(scores) > 1 else 0.0

    overall = (top_score * top_weight) + (rest_avg * rest_weight)
    return round(min(overall, 100.0), 2)


def get_risk_decision(overall_score: float) -> str:
    """
    Map overall document risk score to a risk decision.

    Returns:
        'Accept', 'Review', or 'Reject'
    """
    if overall_score < 35:
        return "Accept"
    elif overall_score < 65:
        return "Review"
    return "Reject"


# ── Main Pipeline ──────────────────────────────────────────────────────────────

def analyze_document(
    pdf_source,
    openai_api_key: Optional[str] = None,
    progress_callback=None,
) -> Dict:
    """
    Full end-to-end legal document risk analysis pipeline.

    Args:
        pdf_source: Path to PDF file or Streamlit UploadedFile object.
        openai_api_key: Optional OpenAI API key (sets env var if provided).
        progress_callback: Optional callable(step: int, total: int, msg: str)
                           for progress reporting.

    Returns:
        Dict containing full analysis results:
            - document_text: str
            - clauses: list of str
            - clause_analyses: list of clause result dicts
            - overall_score: float
            - risk_decision: str
            - document_summary: str
            - top_categories: list of str
    """
    import os
    if openai_api_key:
        os.environ["OPENAI_API_KEY"] = openai_api_key

    total_steps = 7

    def _progress(step, msg):
        if progress_callback:
            progress_callback(step, total_steps, msg)

    # ── Step 1: Extract PDF text ──────────────────────────────────────────────
    _progress(1, "Extracting text from PDF...")
    document_text = extract_text_from_pdf(pdf_source)

    if len(document_text.strip()) < 100:
        raise ValueError("Could not extract sufficient text from the PDF. "
                         "The file may be scanned/image-based or empty.")

    # ── Step 2: Segment clauses ───────────────────────────────────────────────
    _progress(2, "Segmenting clauses...")
    clauses = segment_clauses(document_text)

    if not clauses:
        raise ValueError("No meaningful clauses could be extracted from the document.")

    # ── Step 3: Generate embeddings ───────────────────────────────────────────
    _progress(3, "Generating semantic embeddings...")
    embeddings = get_embeddings(clauses)

    # ── Step 4: Score each clause ─────────────────────────────────────────────
    _progress(4, "Scoring clauses with hybrid engine...")
    clause_analyses = []

    for i, (clause, embedding) in enumerate(zip(clauses, embeddings)):
        # ML semantic score
        category, similarity = classify_clause(embedding)
        semantic_score = get_semantic_risk_score(similarity)

        # Ambiguity score
        ambiguity_score, ambiguity_flags = detect_ambiguity(clause)

        # Pattern score
        pattern_score, pattern_level, is_critical = compute_pattern_score(clause)

        # Structure score
        structure_score = compute_structure_score(clause)

        # Composite score
        risk_score = compute_composite_risk_score(
            semantic_score, ambiguity_score, pattern_score, structure_score, is_critical
        )

        risk_level = get_risk_level(risk_score)

        clause_analyses.append({
            "index": i,
            "clause_text": clause,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "risk_category": category,
            "semantic_score": semantic_score,
            "ambiguity_score": ambiguity_score,
            "pattern_score": pattern_score,
            "structure_score": structure_score,
            "ambiguity_flags": ambiguity_flags,
            "is_critical": is_critical,
            "explanation": None,
        })

    # ── Step 5: Rank, deduplicate, filter ─────────────────────────────────────
    _progress(5, "Ranking and filtering clauses...")

    # Keep only HIGH and MEDIUM
    clause_analyses = [c for c in clause_analyses if c["risk_level"] in ("HIGH", "MEDIUM")]

    # Sort by risk score descending
    clause_analyses.sort(key=lambda x: x["risk_score"], reverse=True)

    # Remove near-duplicates (same first 60 chars)
    seen_prefixes = set()
    unique_analyses = []
    for c in clause_analyses:
        prefix = c["clause_text"][:60].lower().strip()
        if prefix not in seen_prefixes:
            seen_prefixes.add(prefix)
            unique_analyses.append(c)

    # Keep top 10
    top_clauses = unique_analyses[:10]

    # ── Step 6: RAG + LLM explanations for top 5 ─────────────────────────────
    _progress(6, "Generating AI explanations (top 5 clauses)...")
    rag = get_rag_engine()

    for i, clause_data in enumerate(top_clauses[:5]):
        retrieved = rag.retrieve(clause_data["clause_text"], top_k=3)
        context = rag.format_context(retrieved)

        explanation = generate_explanation(
            clause=clause_data["clause_text"],
            risk_score=clause_data["risk_score"],
            risk_category=clause_data["risk_category"],
            risk_level=clause_data["risk_level"],
            rag_context=context,
        )
        top_clauses[i]["explanation"] = explanation
        top_clauses[i]["rag_references"] = retrieved

    # ── Step 7: Overall score + summary ──────────────────────────────────────
    _progress(7, "Computing overall risk score and generating summary...")

    overall_score = compute_overall_score(top_clauses) if top_clauses else 0.0
    risk_decision = get_risk_decision(overall_score)

    # Top risk categories
    category_counts: Dict[str, int] = {}
    for c in top_clauses:
        cat = c["risk_category"]
        category_counts[cat] = category_counts.get(cat, 0) + 1
    top_categories = sorted(category_counts, key=category_counts.get, reverse=True)

    document_summary = generate_document_summary(
        document_text=document_text,
        overall_score=overall_score,
        risk_decision=risk_decision,
        top_categories=top_categories,
    )

    return {
        "document_text": document_text,
        "clauses": clauses,
        "clause_analyses": top_clauses,
        "overall_score": overall_score,
        "risk_decision": risk_decision,
        "document_summary": document_summary,
        "top_categories": top_categories,
    }
