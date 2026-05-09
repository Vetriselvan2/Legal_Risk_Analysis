"""
rag_engine.py
-------------
Retrieval-Augmented Generation engine.
Builds a FAISS vector index from a curated legal clause knowledge base,
then retrieves the top-K most similar reference clauses for any input clause.
Retrieved context is used by the LLM explanation layer for grounded outputs.
"""

import numpy as np
import faiss
from typing import List, Dict, Tuple

from ml_model import load_model


# ── Knowledge Base ────────────────────────────────────────────────────────────
# Each entry: (clause_text, risk_category, risk_level, annotation)

KNOWLEDGE_BASE: List[Tuple[str, str, str, str]] = [
    # ── Liability Risk ──────────────────────────────────────────────────────
    (
        "The Company shall not be liable for any indirect, incidental, special, consequential, or punitive damages.",
        "Liability Risk", "HIGH",
        "Broad liability exclusion covering almost all damage types, leaving users with no recourse."
    ),
    (
        "In no event shall our total liability exceed the amount paid by the user in the preceding month.",
        "Liability Risk", "HIGH",
        "Caps company liability at a nominal amount, severely limiting user compensation for serious harm."
    ),
    (
        "The service is provided 'as is' without any warranties, express or implied.",
        "Liability Risk", "HIGH",
        "Disclaims all warranties, meaning the company makes no promises about service quality or reliability."
    ),
    (
        "The user assumes all risk associated with the use of the platform.",
        "Liability Risk", "HIGH",
        "Transfers entire risk burden to the user, removing company accountability."
    ),
    (
        "We are not responsible for any loss of data, revenue, or profits arising from service interruptions.",
        "Liability Risk", "HIGH",
        "Explicitly excludes liability for financial losses from outages or service failures."
    ),

    # ── Termination Risk ────────────────────────────────────────────────────
    (
        "The Company may terminate this Agreement at any time without prior notice or cause.",
        "Termination Risk", "HIGH",
        "Unilateral termination right with no notice requirement creates severe service disruption risk."
    ),
    (
        "We reserve the right to suspend or terminate your account immediately for any reason.",
        "Termination Risk", "HIGH",
        "Immediate account suspension without explanation or appeal rights."
    ),
    (
        "This agreement shall terminate automatically upon any breach, as determined solely by us.",
        "Termination Risk", "HIGH",
        "Company has unilateral power to determine breach and auto-terminate without due process."
    ),
    (
        "Upon termination, all licenses granted hereunder shall immediately cease.",
        "Termination Risk", "MEDIUM",
        "Termination immediately invalidates all user licenses, potentially causing operational disruption."
    ),
    (
        "The Company may discontinue any feature or service at its sole discretion without liability.",
        "Termination Risk", "MEDIUM",
        "Features can be removed at any time, undermining the user's operational dependency on them."
    ),

    # ── Data Privacy Risk ───────────────────────────────────────────────────
    (
        "User data may be shared with third-party partners for marketing and analytics purposes.",
        "Data Privacy Risk", "HIGH",
        "Data sharing with third parties for commercial purposes without explicit per-instance consent."
    ),
    (
        "By accepting these terms, you consent to the transfer of your data to international jurisdictions.",
        "Data Privacy Risk", "HIGH",
        "Cross-border data transfer may expose user data to weaker privacy protections."
    ),
    (
        "We may retain your personal data indefinitely unless you submit a deletion request.",
        "Data Privacy Risk", "HIGH",
        "Default indefinite data retention with burden placed on user to request deletion."
    ),
    (
        "Your usage data, including browsing behavior and content interactions, may be collected and analyzed.",
        "Data Privacy Risk", "MEDIUM",
        "Broad behavioral data collection that may go beyond what users reasonably expect."
    ),
    (
        "In the event of a merger or acquisition, your personal data may be transferred to the new entity.",
        "Data Privacy Risk", "MEDIUM",
        "Data transferred in corporate transactions without user notification or consent."
    ),

    # ── Financial Risk ──────────────────────────────────────────────────────
    (
        "All subscription fees are non-refundable regardless of usage or cancellation timing.",
        "Financial Risk", "HIGH",
        "Zero refund policy exposes users to financial loss if they cancel or face service issues."
    ),
    (
        "Additional charges may be applied at any time without prior notification to the user.",
        "Financial Risk", "HIGH",
        "Unannounced fee increases create unpredictable financial exposure."
    ),
    (
        "Failure to pay within the stipulated period will attract a penalty of 2% per day.",
        "Financial Risk", "HIGH",
        "Extremely high daily penalty rate that can rapidly compound into disproportionate amounts."
    ),
    (
        "The Company may modify its pricing at any time with or without notice.",
        "Financial Risk", "MEDIUM",
        "Unilateral price changes without prior warning undermine budget predictability."
    ),
    (
        "The user shall be responsible for all applicable taxes, duties, and government charges.",
        "Financial Risk", "MEDIUM",
        "Broad tax liability placed on the user, including taxes that may be difficult to anticipate."
    ),

    # ── Compliance Risk ─────────────────────────────────────────────────────
    (
        "This agreement shall supersede all applicable local laws and statutory regulations to the extent permitted.",
        "Compliance Risk", "HIGH",
        "Attempts to override local legal protections, which may be unenforceable but creates legal uncertainty."
    ),
    (
        "By using this service, you waive all rights under applicable consumer protection legislation.",
        "Compliance Risk", "HIGH",
        "Blanket waiver of consumer rights is legally questionable in many jurisdictions."
    ),
    (
        "The user agrees to waive the right to initiate any legal proceedings or class action.",
        "Compliance Risk", "HIGH",
        "Restricts access to courts and class action rights, limiting remedies for widespread harm."
    ),
    (
        "All disputes shall be resolved through binding arbitration under rules selected by the Company.",
        "Compliance Risk", "HIGH",
        "Mandatory arbitration with company-selected rules significantly favors the company."
    ),
    (
        "The governing law of this agreement shall be the laws of [Jurisdiction] regardless of conflict of laws.",
        "Compliance Risk", "MEDIUM",
        "Choice of jurisdiction may strip users of protections available in their home jurisdiction."
    ),

    # ── Intellectual Property Risk ──────────────────────────────────────────
    (
        "Any content submitted by the user grants the Company a perpetual, irrevocable, worldwide license.",
        "Intellectual Property Risk", "HIGH",
        "Irrevocable perpetual license means the company can use submitted content forever."
    ),
    (
        "The Company retains ownership of all derivative works created from user-submitted content.",
        "Intellectual Property Risk", "HIGH",
        "Company claims ownership over works derived from user content without compensation."
    ),
    (
        "Users may not reproduce, distribute, or create derivative works from company materials.",
        "Intellectual Property Risk", "MEDIUM",
        "Broad restriction on user rights to engage with company content."
    ),

    # ── Dispute Resolution Risk ─────────────────────────────────────────────
    (
        "Any claim or dispute must be brought within 30 days of the event giving rise to the claim.",
        "Dispute Resolution Risk", "HIGH",
        "Extremely short limitation period that may prevent users from identifying and pursuing valid claims."
    ),
    (
        "The user waives the right to a jury trial for any claim arising under this agreement.",
        "Dispute Resolution Risk", "HIGH",
        "Jury waiver removes an important constitutional right and disadvantages individual users."
    ),
    (
        "Disputes shall be resolved only in courts located in [Company's Jurisdiction].",
        "Dispute Resolution Risk", "MEDIUM",
        "Exclusive jurisdiction clause forces users to litigate in a potentially distant or inconvenient forum."
    ),
]


# ── RAG Engine Class ──────────────────────────────────────────────────────────

class RAGEngine:
    """
    FAISS-backed retrieval engine for legal clause context.
    """

    def __init__(self):
        self.model = None
        self.index = None
        self.entries: List[Dict] = []
        self._built = False

    def build_index(self) -> None:
        """Build FAISS index from the knowledge base."""
        self.model = load_model()

        # Encode all knowledge base clauses
        texts = [entry[0] for entry in KNOWLEDGE_BASE]
        embeddings = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)

        dim = embeddings.shape[1]
        # Inner-product index on normalized vectors = cosine similarity
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings.astype(np.float32))

        # Store entries as dicts for easy access
        self.entries = [
            {
                "clause": entry[0],
                "category": entry[1],
                "risk_level": entry[2],
                "annotation": entry[3],
            }
            for entry in KNOWLEDGE_BASE
        ]

        self._built = True

    def retrieve(self, clause: str, top_k: int = 3) -> List[Dict]:
        """
        Retrieve the top-K most similar knowledge base entries for a clause.

        Args:
            clause: Input clause string.
            top_k: Number of similar entries to retrieve.

        Returns:
            List of dicts with keys: clause, category, risk_level, annotation.
        """
        if not self._built:
            self.build_index()

        embedding = self.model.encode([clause], convert_to_numpy=True, normalize_embeddings=True)
        scores, indices = self.index.search(embedding.astype(np.float32), top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.entries):
                entry = dict(self.entries[idx])
                entry["similarity_score"] = round(float(score), 3)
                results.append(entry)
        return results

    def format_context(self, retrieved: List[Dict]) -> str:
        """
        Format retrieved entries into a context string for the LLM prompt.

        Args:
            retrieved: List of retrieved entry dicts.

        Returns:
            Formatted context string.
        """
        lines = ["Similar high-risk clauses from legal knowledge base:\n"]
        for i, entry in enumerate(retrieved, 1):
            lines.append(
                f"[Reference {i}] ({entry['category']} | {entry['risk_level']})\n"
                f"Clause: {entry['clause']}\n"
                f"Risk Note: {entry['annotation']}\n"
            )
        return "\n".join(lines)


# ── Singleton ─────────────────────────────────────────────────────────────────

_rag_instance: RAGEngine = None


def get_rag_engine() -> RAGEngine:
    """Return a singleton RAGEngine instance (builds index on first call)."""
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = RAGEngine()
        _rag_instance.build_index()
    return _rag_instance
