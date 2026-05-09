"""
ml_model.py
-----------
Semantic embedding and risk classification using SentenceTransformer.
Embeddings for risk-category reference sentences are cached in memory
after first computation to avoid redundant model calls.
"""

import numpy as np
from functools import lru_cache
from typing import List, Tuple, Dict
from sentence_transformers import SentenceTransformer


# ── Model ────────────────────────────────────────────────────────────────────

MODEL_NAME = "all-MiniLM-L6-v2"

# Risk categories with representative reference sentences.
# Multiple references per category improve matching coverage.
RISK_CATEGORIES: Dict[str, List[str]] = {
    "Liability Risk": [
        "The company shall not be held liable for any damages, losses, or injuries.",
        "All liability for consequential or indirect damages is hereby disclaimed.",
        "The service provider accepts no responsibility for any loss arising from use.",
    ],
    "Termination Risk": [
        "This agreement may be terminated without prior notice at any time.",
        "The company reserves the right to terminate services immediately without reason.",
        "Either party may end this contract unilaterally without notice or compensation.",
    ],
    "Data Privacy Risk": [
        "User data may be shared with third parties without explicit consent.",
        "Personal information collected may be transferred to affiliated entities.",
        "We may sell or disclose your data to business partners and advertisers.",
    ],
    "Financial Risk": [
        "All payments made under this agreement are non-refundable under any circumstances.",
        "Additional fees and charges may be applied at the discretion of the provider.",
        "The user shall be liable for all costs including hidden charges and penalties.",
    ],
    "Compliance Risk": [
        "This clause may override applicable local laws and statutory regulations.",
        "By agreeing, the user waives all rights under consumer protection laws.",
        "The user waives the right to take any legal action or seek court remedy.",
    ],
    "Intellectual Property Risk": [
        "All content created by the user becomes the property of the company.",
        "The company retains full rights to use and exploit user-generated content.",
        "Any intellectual property submitted grants the company a perpetual license.",
    ],
    "Dispute Resolution Risk": [
        "All disputes shall be resolved solely by binding arbitration.",
        "The user agrees to waive the right to a jury trial or class action.",
        "Any claims must be brought in the jurisdiction chosen by the company.",
    ],
}


# ── Singleton model loader ────────────────────────────────────────────────────

_model_instance: SentenceTransformer = None
_reference_embeddings: Dict[str, np.ndarray] = {}


def load_model() -> SentenceTransformer:
    """Load (or return cached) SentenceTransformer model."""
    global _model_instance
    if _model_instance is None:
        _model_instance = SentenceTransformer(MODEL_NAME)
    return _model_instance


def get_reference_embeddings() -> Dict[str, np.ndarray]:
    """
    Compute (or return cached) mean embeddings for each risk category.

    Returns:
        Dict mapping category name → mean embedding vector (np.ndarray).
    """
    global _reference_embeddings
    if not _reference_embeddings:
        model = load_model()
        for category, sentences in RISK_CATEGORIES.items():
            embeddings = model.encode(sentences, convert_to_numpy=True, normalize_embeddings=True)
            _reference_embeddings[category] = np.mean(embeddings, axis=0)
            # Re-normalize the mean vector
            norm = np.linalg.norm(_reference_embeddings[category])
            if norm > 0:
                _reference_embeddings[category] /= norm
    return _reference_embeddings


# ── Public API ───────────────────────────────────────────────────────────────

def get_embeddings(clauses: List[str]) -> np.ndarray:
    """
    Generate normalized embeddings for a list of clauses.

    Args:
        clauses: List of clause strings.

    Returns:
        2D numpy array of shape (len(clauses), embedding_dim).
    """
    model = load_model()
    return model.encode(clauses, convert_to_numpy=True, normalize_embeddings=True)


def classify_clause(clause_embedding: np.ndarray) -> Tuple[str, float]:
    """
    Classify a clause into the most similar risk category.

    Args:
        clause_embedding: Normalized embedding vector for a single clause.

    Returns:
        Tuple of (category_name, similarity_score 0.0–1.0).
    """
    ref_embeddings = get_reference_embeddings()
    best_category = "General Risk"
    best_score = 0.0

    for category, ref_emb in ref_embeddings.items():
        # Cosine similarity (both vectors are L2-normalized, so dot product = cosine)
        score = float(np.dot(clause_embedding, ref_emb))
        if score > best_score:
            best_score = score
            best_category = category

    return best_category, best_score


def get_semantic_risk_score(similarity: float) -> float:
    """
    Convert raw cosine similarity (0–1) to a risk score (0–100).
    Applies a non-linear scaling to amplify mid-range signals.

    Args:
        similarity: Cosine similarity score 0.0–1.0.

    Returns:
        Risk score 0–100.
    """
    # Scale: similarity of 0.3+ starts registering; 0.8+ is maximum
    clamped = max(0.0, min(1.0, similarity))
    scaled = (clamped ** 0.7) * 100
    return round(scaled, 2)
