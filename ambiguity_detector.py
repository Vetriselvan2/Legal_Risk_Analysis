"""
ambiguity_detector.py
----------------------
Detects vague, discretionary, and ambiguous language in legal clauses.
Returns a normalized ambiguity score (0–100) and a list of flagged terms.
"""

import re
from typing import Tuple, List


# ── Ambiguity term registry ───────────────────────────────────────────────────
# Format: (pattern, weight, description)
# Weight contributes directly to the raw ambiguity score.

AMBIGUITY_TERMS = [
    # Discretionary / unilateral control
    (r'\bat\s+(its|our|their|the\s+company\'?s?)\s+(?:sole\s+)?discretion\b', 0.30, "Unilateral discretion"),
    (r'\bat\s+(?:sole\s+)?discretion\b',                                        0.25, "Discretion clause"),
    (r'\bsole\s+discretion\b',                                                  0.25, "Sole discretion"),

    # Vague modal verbs
    (r'\bmay\s+(?!not\b)',                                                      0.15, "Permissive 'may'"),
    (r'\bmight\b',                                                              0.10, "Vague 'might'"),
    (r'\bcould\b',                                                              0.10, "Vague 'could'"),

    # Conditional / subject-to language
    (r'\bsubject\s+to\b',                                                       0.20, "Subject-to condition"),
    (r'\bcontingent\s+(?:on|upon)\b',                                           0.20, "Contingency clause"),
    (r'\bas\s+(?:deemed\s+)?appropriate\b',                                     0.15, "Vague qualifier 'as appropriate'"),
    (r'\bwhere\s+(?:deemed\s+)?necessary\b',                                    0.15, "Vague necessity"),
    (r'\bif\s+(?:and\s+)?(?:when|applicable)\b',                               0.12, "Conditional ambiguity"),

    # Vague time references
    (r'\bfrom\s+time\s+to\s+time\b',                                            0.18, "Temporal ambiguity"),
    (r'\bat\s+any\s+time\b',                                                    0.20, "Open-ended time"),
    (r'\bwithin\s+a\s+reasonable\s+(?:time|period)\b',                         0.15, "Vague time period"),

    # Subjective standards
    (r'\breasonable\b',                                                         0.10, "Subjective standard"),
    (r'\badequate\b',                                                           0.10, "Vague adequacy"),
    (r'\bsufficient\b',                                                         0.10, "Vague sufficiency"),
    (r'\bappropriate\b',                                                        0.10, "Vague appropriateness"),

    # Broad / catch-all language
    (r'\bincluding\s+but\s+not\s+limited\s+to\b',                             0.15, "Non-exhaustive list"),
    (r'\binter\s+alia\b',                                                       0.12, "Non-exhaustive 'inter alia'"),
    (r'\bwithout\s+limitation\b',                                               0.18, "Unlimited scope"),
    (r'\bany\s+and\s+all\b',                                                    0.15, "Overbroad scope"),
    (r'\bsuch\s+other\s+(?:terms|conditions|requirements)\b',                  0.15, "Vague catch-all"),

    # Modification / amendment rights
    (r'\breserves?\s+the\s+right\b',                                            0.20, "Unilateral right reserved"),
    (r'\bmay\s+(?:amend|modify|change|update|alter|revise)\b',                 0.22, "Unilateral modification right"),
    (r'\bwithout\s+(?:prior\s+)?notice\b',                                     0.30, "No-notice modification"),

    # Waiver of rights
    (r'\bwaive[sd]?\b',                                                         0.25, "Rights waiver"),
    (r'\bwaiver\b',                                                             0.25, "Waiver clause"),
]


# ── Public API ────────────────────────────────────────────────────────────────

def detect_ambiguity(clause: str) -> Tuple[float, List[str]]:
    """
    Analyse a clause for ambiguous or vague language.

    Args:
        clause: A single clause string.

    Returns:
        Tuple of:
          - ambiguity_score: float 0–100 (normalized)
          - flagged_terms: list of descriptions of detected terms
    """
    clause_lower = clause.lower()
    raw_score = 0.0
    flagged = []
    seen_descriptions = set()

    for pattern, weight, description in AMBIGUITY_TERMS:
        if re.search(pattern, clause_lower):
            raw_score += weight
            if description not in seen_descriptions:
                flagged.append(description)
                seen_descriptions.add(description)

    # Normalize to 0–100, cap at 100
    normalized_score = min(raw_score * 100, 100.0)

    return round(normalized_score, 2), flagged


def get_ambiguity_label(score: float) -> str:
    """Return a human-readable ambiguity level label."""
    if score >= 60:
        return "HIGH"
    elif score >= 30:
        return "MEDIUM"
    return "LOW"
