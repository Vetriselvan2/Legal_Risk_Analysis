"""
ai_engine.py
------------
LLM explanation layer using OpenAI GPT-3.5-Turbo.
Generates structured, human-readable explanations for risky legal clauses
grounded in RAG-retrieved context.
"""

import os
import time
from typing import Dict, Optional
from openai import OpenAI


# ── Client ─────────────────────────────────────────────────────────────────────

def _get_client() -> OpenAI:
    """Instantiate the OpenAI client, reading API key from environment."""
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY environment variable is not set. "
            "Please set it before running the system."
        )
    return OpenAI(api_key=api_key)


# ── System Prompt ──────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert legal analyst specialising in contract risk assessment.
Your task is to analyse a specific clause from a legal document and explain its risks clearly.

You must respond in EXACTLY this format — no extra text before or after:

MEANING: [1-2 sentences explaining what the clause actually means in plain English]

WHY RISKY: [2-3 sentences explaining why this clause is legally or practically dangerous]

REAL-WORLD IMPACT: [1-2 sentences describing the concrete harm this could cause to the signing party]

RECOMMENDATION: [1 sentence advising what the user should do — negotiate, remove, or accept with caution]

Keep your language professional but accessible to non-lawyers. Be specific and direct."""


# ── Prompt Builder ─────────────────────────────────────────────────────────────

def _build_prompt(clause: str, risk_score: float, risk_category: str,
                  risk_level: str, rag_context: str) -> str:
    """
    Build the user prompt for the LLM.

    Args:
        clause: The risky clause text.
        risk_score: Computed composite risk score (0–100).
        risk_category: Classified risk category.
        risk_level: HIGH or MEDIUM.
        rag_context: Formatted retrieved context from RAG engine.

    Returns:
        Formatted prompt string.
    """
    prompt = f"""Analyse the following legal clause and explain its risks.

--- CLAUSE TO ANALYSE ---
"{clause}"

--- RISK ASSESSMENT ---
Risk Score: {risk_score:.1f}/100
Risk Level: {risk_level}
Risk Category: {risk_category}

--- REFERENCE CONTEXT (similar high-risk clauses) ---
{rag_context}

Now provide your structured analysis following the exact format specified."""
    return prompt


# ── Main Explanation Generator ────────────────────────────────────────────────

def generate_explanation(
    clause: str,
    risk_score: float,
    risk_category: str,
    risk_level: str,
    rag_context: str,
    max_retries: int = 2,
) -> str:
    """
    Generate an LLM-based explanation for a risky clause.

    Args:
        clause: The clause text.
        risk_score: Composite risk score.
        risk_category: Category of risk.
        risk_level: HIGH or MEDIUM.
        rag_context: Formatted RAG context string.
        max_retries: Number of retry attempts on API failure.

    Returns:
        Formatted explanation string (or rule-based fallback on failure).
    """
    prompt = _build_prompt(clause, risk_score, risk_category, risk_level, rag_context)

    for attempt in range(max_retries + 1):
        try:
            client = _get_client()
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=400,
                temperature=0.3,
            )
            explanation = response.choices[0].message.content.strip()
            return explanation

        except Exception as e:
            if attempt < max_retries:
                time.sleep(2 ** attempt)  # Exponential backoff
                continue
            # All retries exhausted — fall back to rule-based explanation
            return _rule_based_fallback(clause, risk_score, risk_category, risk_level)

    return _rule_based_fallback(clause, risk_score, risk_category, risk_level)


# ── Rule-Based Fallback ────────────────────────────────────────────────────────

def _rule_based_fallback(clause: str, risk_score: float,
                          risk_category: str, risk_level: str) -> str:
    """
    Generate a basic template-based explanation when the OpenAI API is unavailable.

    Args:
        clause: The clause text.
        risk_score: Composite risk score.
        risk_category: Category of risk.
        risk_level: HIGH or MEDIUM.

    Returns:
        Template explanation string.
    """
    templates = {
        "Liability Risk": (
            "MEANING: This clause limits or eliminates the company's responsibility for damages.\n\n"
            "WHY RISKY: Broad liability exclusions leave you with little recourse if the service causes harm. "
            "Courts in many jurisdictions may find overly broad disclaimers unenforceable, but enforcing that requires costly litigation.\n\n"
            "REAL-WORLD IMPACT: If you suffer financial loss or data loss due to the service, you may have no legal remedy.\n\n"
            "RECOMMENDATION: Negotiate to cap liability at a reasonable amount (e.g., total fees paid) rather than a full exclusion."
        ),
        "Termination Risk": (
            "MEANING: This clause allows the service provider to end the agreement without notice or explanation.\n\n"
            "WHY RISKY: Sudden termination without notice can disrupt your operations, especially if you are dependent on the service. "
            "There is no requirement to provide a reason or allow a cure period.\n\n"
            "REAL-WORLD IMPACT: Your access to the service and associated data could be cut off immediately with no transition time.\n\n"
            "RECOMMENDATION: Request a minimum 30-day notice period and the right to cure any alleged breach before termination."
        ),
        "Data Privacy Risk": (
            "MEANING: This clause permits your personal or business data to be shared with or transferred to third parties.\n\n"
            "WHY RISKY: Third-party data sharing exposes your information to entities whose privacy practices you cannot control. "
            "Cross-border transfers may place your data under weaker legal protections.\n\n"
            "REAL-WORLD IMPACT: Sensitive business or personal information could be used for purposes you did not intend or consent to.\n\n"
            "RECOMMENDATION: Request explicit consent requirements before data sharing and a list of approved third parties."
        ),
        "Financial Risk": (
            "MEANING: This clause creates financial obligations or restricts your ability to recover money paid.\n\n"
            "WHY RISKY: Non-refundable payments and hidden fees create unpredictable financial exposure. "
            "You may pay for services you cannot use or receive unexpected charges.\n\n"
            "REAL-WORLD IMPACT: You could lose significant amounts of money with no avenue for reimbursement.\n\n"
            "RECOMMENDATION: Negotiate for pro-rated refunds, clear fee schedules, and advance notice of any price changes."
        ),
        "Compliance Risk": (
            "MEANING: This clause attempts to override your legal rights or restrict your access to legal remedies.\n\n"
            "WHY RISKY: Waiving statutory rights or mandating arbitration removes important legal protections. "
            "While courts may void some waivers, asserting your rights still requires expensive legal action.\n\n"
            "REAL-WORLD IMPACT: You may be unable to join class actions or seek remedies in your home court.\n\n"
            "RECOMMENDATION: Consult a lawyer before signing; request removal of jury trial and class action waivers."
        ),
        "Intellectual Property Risk": (
            "MEANING: This clause grants the company broad rights over content you create or submit.\n\n"
            "WHY RISKY: Perpetual, irrevocable licenses mean the company can use your content indefinitely, "
            "even after you terminate the agreement, often without compensation.\n\n"
            "REAL-WORLD IMPACT: Valuable intellectual property you create could be exploited by the company commercially.\n\n"
            "RECOMMENDATION: Limit the license scope, duration, and permitted uses; retain explicit ownership of your IP."
        ),
        "Dispute Resolution Risk": (
            "MEANING: This clause restricts how and where you can resolve disputes with the company.\n\n"
            "WHY RISKY: Mandatory arbitration and exclusive jurisdiction clauses heavily favor the company, "
            "which drafts the terms and is familiar with the chosen forum.\n\n"
            "REAL-WORLD IMPACT: You may need to travel to a distant jurisdiction or pay arbitration fees that make small claims impractical.\n\n"
            "RECOMMENDATION: Request neutral dispute resolution terms and the option to resolve small claims in your local courts."
        ),
    }

    explanation = templates.get(
        risk_category,
        (
            f"MEANING: This clause ({risk_category}) poses a {risk_level} risk with a score of {risk_score:.1f}/100.\n\n"
            "WHY RISKY: The clause contains language that may disadvantage the signing party through vague obligations, "
            "broad exclusions, or unilateral rights reserved to the other party.\n\n"
            "REAL-WORLD IMPACT: Depending on how this clause is enforced, it could result in financial, legal, or operational harm.\n\n"
            "RECOMMENDATION: Review this clause carefully with a qualified legal professional before signing."
        )
    )

    return explanation


# ── Document Summary Generator ─────────────────────────────────────────────────

def generate_document_summary(
    document_text: str,
    overall_score: float,
    risk_decision: str,
    top_categories: list,
) -> str:
    """
    Generate a concise summary of the entire legal document.

    Args:
        document_text: First 2000 characters of the document.
        overall_score: Aggregate risk score.
        risk_decision: Accept / Review / Reject.
        top_categories: List of top risk category names.

    Returns:
        Summary paragraph string.
    """
    preview = document_text[:2000].replace('\n', ' ')
    categories_str = ", ".join(top_categories[:3]) if top_categories else "general legal risks"

    prompt = f"""Summarise the following legal document excerpt in 3-4 sentences for a non-lawyer.
Mention the document type (if apparent), its primary purpose, and key concerns.
Do NOT use bullet points. Write in plain paragraph form.

Document excerpt:
"{preview}"

Context: This document received an overall risk score of {overall_score:.1f}/100.
Risk decision: {risk_decision}.
Primary risk areas identified: {categories_str}."""

    try:
        client = _get_client()
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a concise legal document summariser."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=200,
            temperature=0.2,
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return (
            f"This legal document has been analysed and received an overall risk score of "
            f"{overall_score:.1f}/100, resulting in a '{risk_decision}' decision. "
            f"The primary areas of concern are: {categories_str}. "
            f"Please review the identified high-risk clauses carefully before signing."
        )
