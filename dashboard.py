"""
dashboard.py
------------
Streamlit dashboard for the AI Legal Document Risk Analysis System.
Run with: streamlit run dashboard.py
"""

import os
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

from main import analyze_document


# ── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Legal Risk Analyser",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* Main background */
    .main { background-color: #0f1117; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1d2e 0%, #12151f 100%);
        border-right: 1px solid #2d3147;
    }

    /* Cards */
    .risk-card {
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
        border-left: 5px solid;
        background: #1a1d2e;
    }
    .risk-card.high  { border-color: #ef4444; background: #1f1215; }
    .risk-card.medium { border-color: #f59e0b; background: #1f1a12; }
    .risk-card.low   { border-color: #22c55e; background: #121f16; }

    /* Decision badges */
    .badge {
        display: inline-block;
        padding: 8px 24px;
        border-radius: 50px;
        font-weight: 700;
        font-size: 1.2rem;
        letter-spacing: 1px;
        text-transform: uppercase;
    }
    .badge.accept { background:#064e3b; color:#34d399; border: 1px solid #059669; }
    .badge.review { background:#451a03; color:#fbbf24; border: 1px solid #d97706; }
    .badge.reject { background:#450a0a; color:#f87171; border: 1px solid #dc2626; }

    /* Score badge */
    .score-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.85rem;
    }

    /* Section headers */
    .section-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 12px;
        padding-bottom: 6px;
        border-bottom: 1px solid #2d3147;
    }

    /* Explanation block */
    .explanation-block {
        background: #0f1117;
        border-radius: 8px;
        padding: 14px;
        font-size: 0.9rem;
        line-height: 1.7;
        color: #cbd5e1;
        margin-top: 10px;
        white-space: pre-line;
    }

    /* Metric override */
    [data-testid="stMetricValue"] { font-size: 2rem !important; }

    /* Button */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.8rem;
        font-weight: 600;
        font-size: 1rem;
        width: 100%;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }

    /* Hide Streamlit branding */
    #MainMenu { visibility: hidden; }
    footer    { visibility: hidden; }
    header    { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Helper functions ──────────────────────────────────────────────────────────

def score_color(score: float) -> str:
    if score >= 65:
        return "#ef4444"
    elif score >= 35:
        return "#f59e0b"
    return "#22c55e"


def decision_color(decision: str) -> str:
    return {"Accept": "#34d399", "Review": "#fbbf24", "Reject": "#f87171"}.get(decision, "#94a3b8")


def level_color(level: str) -> str:
    return {"HIGH": "#ef4444", "MEDIUM": "#f59e0b", "LOW": "#22c55e"}.get(level, "#94a3b8")


def make_gauge(score: float) -> go.Figure:
    """Create a credit-score style risk gauge."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={
            "font": {"size": 48, "color": score_color(score)},
            "suffix": ""
        },
        gauge={
            "axis": {
                "range": [0, 100],
                "tickwidth": 2,
                "tickcolor": "#475569",
                "tickfont": {"color": "#94a3b8", "size": 11},
            },
            "bar": {"color": score_color(score), "thickness": 0.25},
            "bgcolor": "#1e2235",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 35],  "color": "#052e16"},
                {"range": [35, 65], "color": "#2d1a04"},
                {"range": [65, 100],"color": "#2d0505"},
            ],
            "threshold": {
                "line": {"color": "#ffffff", "width": 3},
                "thickness": 0.8,
                "value": score,
            },
        },
        title={
            "text": "OVERALL RISK SCORE",
            "font": {"size": 14, "color": "#64748b"},
        },
        domain={"x": [0, 1], "y": [0, 1]},
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=280,
        margin=dict(t=30, b=0, l=20, r=20),
        font={"color": "#cbd5e1"},
    )
    return fig


def make_distribution_pie(clause_analyses: list) -> go.Figure:
    """Pie chart of risk level distribution."""
    counts = {"HIGH": 0, "MEDIUM": 0}
    for c in clause_analyses:
        lvl = c.get("risk_level", "MEDIUM")
        if lvl in counts:
            counts[lvl] += 1

    colors = ["#ef4444", "#f59e0b"]
    fig = go.Figure(go.Pie(
        labels=list(counts.keys()),
        values=list(counts.values()),
        hole=0.55,
        marker=dict(colors=colors, line=dict(color="#0f1117", width=3)),
        textfont=dict(color="#ffffff", size=13),
        textinfo="percent+label",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        height=260,
        margin=dict(t=10, b=10, l=10, r=10),
        font=dict(color="#cbd5e1"),
    )
    return fig


def make_score_histogram(clause_analyses: list) -> go.Figure:
    """Histogram of clause risk scores."""
    scores = [c["risk_score"] for c in clause_analyses]
    fig = go.Figure(go.Histogram(
        x=scores,
        nbinsx=10,
        marker=dict(
            color=[score_color(s) for s in scores],
            line=dict(color="#0f1117", width=1),
        ),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            title="Risk Score", color="#94a3b8",
            gridcolor="#2d3147", range=[0, 100],
        ),
        yaxis=dict(title="Count", color="#94a3b8", gridcolor="#2d3147"),
        height=260,
        margin=dict(t=10, b=10, l=10, r=10),
        font=dict(color="#cbd5e1"),
        bargap=0.05,
    )
    return fig


def make_category_bar(clause_analyses: list) -> go.Figure:
    """Horizontal bar chart of risk categories."""
    counts: dict = {}
    for c in clause_analyses:
        cat = c.get("risk_category", "Other")
        counts[cat] = counts.get(cat, 0) + 1

    sorted_cats = sorted(counts.items(), key=lambda x: x[1])
    labels = [c[0] for c in sorted_cats]
    values = [c[1] for c in sorted_cats]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation='h',
        marker=dict(
            color=values,
            colorscale=[[0, "#f59e0b"], [1, "#ef4444"]],
            line=dict(color="#0f1117", width=1),
        ),
        text=values,
        textposition='outside',
        textfont=dict(color="#cbd5e1"),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(color="#94a3b8", gridcolor="#2d3147"),
        yaxis=dict(color="#94a3b8"),
        height=max(200, len(labels) * 42),
        margin=dict(t=10, b=10, l=10, r=40),
        font=dict(color="#cbd5e1"),
    )
    return fig


def render_clause_card(clause_data: dict, rank: int, show_explanation: bool = True):
    """Render a single risky clause card."""
    level = clause_data["risk_level"]
    score = clause_data["risk_score"]
    level_class = level.lower()
    color = level_color(level)
    sc = score_color(score)

    header = (
        f'<div class="risk-card {level_class}">'
        f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">'
        f'<span style="font-weight:700; color:{color}; font-size:0.95rem;">#{rank} &nbsp; {level} RISK</span>'
        f'<span style="background:{sc}22; color:{sc}; border:1px solid {sc}55; '
        f'padding:4px 14px; border-radius:20px; font-weight:700; font-size:0.9rem;">'
        f'Score: {score:.1f}</span>'
        f'</div>'
        f'<div style="color:#64748b; font-size:0.8rem; margin-bottom:6px;">Category: '
        f'<span style="color:#94a3b8;">{clause_data["risk_category"]}</span></div>'
    )

    clause_html = (
        f'<div style="background:#0f1117; border-radius:6px; padding:12px; '
        f'font-size:0.92rem; color:#e2e8f0; line-height:1.6; margin-bottom:10px;">'
        f'<em>"{clause_data["clause_text"]}"</em>'
        f'</div>'
    )

    score_breakdown = (
        f'<div style="display:flex; gap:10px; flex-wrap:wrap; margin-bottom:10px;">'
        f'<span style="background:#1e2235; color:#94a3b8; padding:3px 10px; border-radius:12px; font-size:0.78rem;">'
        f'Semantic: {clause_data["semantic_score"]:.1f}</span>'
        f'<span style="background:#1e2235; color:#94a3b8; padding:3px 10px; border-radius:12px; font-size:0.78rem;">'
        f'Ambiguity: {clause_data["ambiguity_score"]:.1f}</span>'
        f'<span style="background:#1e2235; color:#94a3b8; padding:3px 10px; border-radius:12px; font-size:0.78rem;">'
        f'Pattern: +{clause_data["pattern_score"]:.0f}</span>'
        f'<span style="background:#1e2235; color:#94a3b8; padding:3px 10px; border-radius:12px; font-size:0.78rem;">'
        f'Structure: +{clause_data["structure_score"]:.0f}</span>'
        f'</div>'
    )

    footer = '</div>'

    st.markdown(header + clause_html + score_breakdown + footer, unsafe_allow_html=True)

    if show_explanation and clause_data.get("explanation"):
        with st.expander("🔍 View AI Explanation", expanded=(rank <= 2)):
            explanation = clause_data["explanation"]
            # Parse and style the structured explanation
            sections = {
                "MEANING:": ("📖 What it Means", "#60a5fa"),
                "WHY RISKY:": ("⚠️ Why It's Risky", "#f59e0b"),
                "REAL-WORLD IMPACT:": ("💥 Real-World Impact", "#ef4444"),
                "RECOMMENDATION:": ("✅ Recommendation", "#34d399"),
            }
            remaining = explanation
            for key, (label, clr) in sections.items():
                if key in remaining:
                    parts = remaining.split(key, 1)
                    remaining_after = parts[1] if len(parts) > 1 else ""
                    # Find next section
                    next_idx = len(remaining_after)
                    for other_key in sections:
                        if other_key != key and other_key in remaining_after:
                            idx = remaining_after.index(other_key)
                            if idx < next_idx:
                                next_idx = idx
                    content = remaining_after[:next_idx].strip()
                    remaining = remaining_after[next_idx:]
                    st.markdown(
                        f'<div style="margin-bottom:10px;">'
                        f'<span style="color:{clr}; font-weight:700; font-size:0.88rem;">{label}</span><br>'
                        f'<span style="color:#cbd5e1; font-size:0.9rem; line-height:1.7;">{content}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

    if clause_data.get("ambiguity_flags"):
        flags = clause_data["ambiguity_flags"]
        st.markdown(
            '<div style="margin-top:-8px; margin-bottom:12px;">'
            + " ".join(
                f'<span style="background:#1e2235; color:#94a3b8; '
                f'padding:2px 8px; border-radius:8px; font-size:0.75rem; margin-right:4px;">'
                f'{flag}</span>'
                for flag in flags[:5]
            )
            + '</div>',
            unsafe_allow_html=True,
        )


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown(
            '<div style="text-align:center; padding:16px 0;">'
            '<span style="font-size:2.5rem;">⚖️</span><br>'
            '<span style="font-size:1.2rem; font-weight:700; color:#e2e8f0;">Legal Risk Analyser</span><br>'
            '<span style="font-size:0.8rem; color:#64748b;">AI-Powered Contract Review</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.divider()

        # API Key
        st.markdown('<div class="section-title">Configuration</div>', unsafe_allow_html=True)
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            placeholder="sk-...",
            help="Your key is used only for this session and never stored.",
        )

        st.divider()

        # Risk scale legend
        st.markdown('<div class="section-title">Risk Scale</div>', unsafe_allow_html=True)
        for label, clr, rng in [
            ("LOW RISK",    "#22c55e", "0 – 34"),
            ("MEDIUM RISK", "#f59e0b", "35 – 64"),
            ("HIGH RISK",   "#ef4444", "65 – 100"),
        ]:
            st.markdown(
                f'<div style="display:flex; align-items:center; gap:10px; margin-bottom:8px;">'
                f'<div style="width:12px; height:12px; border-radius:50%; background:{clr};"></div>'
                f'<span style="color:#cbd5e1; font-size:0.85rem;">{label}</span>'
                f'<span style="color:#475569; font-size:0.8rem; margin-left:auto;">{rng}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown(
            '<div style="color:#475569; font-size:0.75rem; text-align:center;">'
            'For informational purposes only.<br>Not a substitute for legal advice.'
            '</div>',
            unsafe_allow_html=True,
        )

    return api_key


# ── Main App ──────────────────────────────────────────────────────────────────

def main():
    api_key = render_sidebar()

    # ── Header ──────────────────────────────────────────────────────────────
    st.markdown(
        '<h1 style="text-align:center; color:#e2e8f0; font-size:2rem; '
        'font-weight:800; margin-bottom:4px;">AI Legal Document Risk Analyser</h1>'
        '<p style="text-align:center; color:#64748b; margin-bottom:32px;">'
        'Upload a legal PDF to detect risky clauses with semantic AI analysis</p>',
        unsafe_allow_html=True,
    )

    # ── Upload Zone ──────────────────────────────────────────────────────────
    uploaded_file = st.file_uploader(
        "Drop your legal PDF here",
        type=["pdf"],
        help="Supported: contracts, NDAs, employment agreements, loan documents, etc.",
        label_visibility="collapsed",
    )

    if uploaded_file is None:
        st.markdown(
            '<div style="border:2px dashed #2d3147; border-radius:16px; padding:48px; '
            'text-align:center; color:#475569;">'
            '<div style="font-size:3rem; margin-bottom:12px;">📄</div>'
            '<div style="font-size:1.1rem; color:#64748b;">Upload a PDF document to begin analysis</div>'
            '<div style="font-size:0.85rem; margin-top:8px;">Supports contracts, NDAs, agreements, loan documents</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    # ── Analyse Button ───────────────────────────────────────────────────────
    col_btn, col_info = st.columns([2, 5])
    with col_btn:
        run = st.button("🔍 Analyse Document", use_container_width=True)
    with col_info:
        st.markdown(
            f'<div style="padding:10px 0; color:#64748b; font-size:0.9rem;">'
            f'📎 <strong style="color:#94a3b8;">{uploaded_file.name}</strong> &nbsp;|&nbsp; '
            f'{uploaded_file.size / 1024:.1f} KB</div>',
            unsafe_allow_html=True,
        )

    if not run:
        return

    if not api_key:
        st.warning("⚠️ Please enter your OpenAI API key in the sidebar to enable AI explanations.")
        return

    # ── Run Analysis ─────────────────────────────────────────────────────────
    progress_bar = st.progress(0)
    status_text = st.empty()
    step_labels = [
        "Extracting PDF text...",
        "Segmenting clauses...",
        "Generating embeddings...",
        "Scoring with hybrid engine...",
        "Ranking and filtering...",
        "Generating AI explanations...",
        "Computing overall risk score...",
    ]

    def progress_callback(step, total, msg):
        pct = int((step / total) * 100)
        progress_bar.progress(pct)
        status_text.markdown(
            f'<div style="color:#94a3b8; font-size:0.9rem;">⚙️ {msg}</div>',
            unsafe_allow_html=True,
        )

    try:
        results = analyze_document(
            pdf_source=uploaded_file,
            openai_api_key=api_key,
            progress_callback=progress_callback,
        )
    except Exception as e:
        progress_bar.empty()
        status_text.empty()
        st.error(f"❌ Analysis failed: {str(e)}")
        return

    progress_bar.progress(100)
    status_text.empty()
    progress_bar.empty()

    # ── Results Layout ────────────────────────────────────────────────────────
    overall_score = results["overall_score"]
    risk_decision = results["risk_decision"]
    clause_analyses = results["clause_analyses"]
    document_summary = results["document_summary"]

    st.markdown("---")

    # ── Row 1: Gauge + Decision + Summary ────────────────────────────────────
    col_gauge, col_right = st.columns([1, 2])

    with col_gauge:
        st.plotly_chart(make_gauge(overall_score), use_container_width=True, config={"displayModeBar": False})

        decision_class = risk_decision.lower()
        decision_clr = decision_color(risk_decision)
        icons = {"Accept": "✅", "Review": "⚠️", "Reject": "🚫"}
        st.markdown(
            f'<div style="text-align:center; margin-top:-16px;">'
            f'<span class="badge {decision_class}">{icons.get(risk_decision,"")} {risk_decision}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with col_right:
        # Key metrics
        m1, m2, m3 = st.columns(3)
        high_count  = sum(1 for c in clause_analyses if c["risk_level"] == "HIGH")
        med_count   = sum(1 for c in clause_analyses if c["risk_level"] == "MEDIUM")

        m1.metric("🔴 High Risk Clauses",   str(high_count))
        m2.metric("🟡 Medium Risk Clauses", str(med_count))
        m3.metric("📋 Total Analysed",       str(len(clause_analyses)))

        st.markdown('<div class="section-title" style="margin-top:16px;">Document Summary</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div style="background:#1a1d2e; border-radius:10px; padding:16px; '
            f'color:#cbd5e1; font-size:0.92rem; line-height:1.7; border:1px solid #2d3147;">'
            f'{document_summary}'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── Row 2: Charts ─────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">Risk Analytics</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown('<div style="color:#94a3b8; font-size:0.85rem; text-align:center; margin-bottom:4px;">Risk Level Distribution</div>', unsafe_allow_html=True)
        st.plotly_chart(make_distribution_pie(clause_analyses), use_container_width=True, config={"displayModeBar": False})

    with c2:
        st.markdown('<div style="color:#94a3b8; font-size:0.85rem; text-align:center; margin-bottom:4px;">Risk Score Distribution</div>', unsafe_allow_html=True)
        st.plotly_chart(make_score_histogram(clause_analyses), use_container_width=True, config={"displayModeBar": False})

    with c3:
        st.markdown('<div style="color:#94a3b8; font-size:0.85rem; text-align:center; margin-bottom:4px;">Risk by Category</div>', unsafe_allow_html=True)
        st.plotly_chart(make_category_bar(clause_analyses), use_container_width=True, config={"displayModeBar": False})

    st.markdown("---")

    # ── Row 3: Top 5 Clause Cards ─────────────────────────────────────────────
    st.markdown('<div class="section-title">Top 5 Risky Clauses (AI Explained)</div>', unsafe_allow_html=True)

    top5 = [c for c in clause_analyses[:5]]
    if top5:
        for i, clause_data in enumerate(top5, 1):
            render_clause_card(clause_data, rank=i, show_explanation=True)
    else:
        st.success("✅ No significant risk clauses detected in this document.")

    # ── Row 4: Full Clause Table ──────────────────────────────────────────────
    if len(clause_analyses) > 5:
        st.markdown("---")
        st.markdown('<div class="section-title">All Analysed Clauses</div>', unsafe_allow_html=True)

        with st.expander(f"View all {len(clause_analyses)} analysed clauses", expanded=False):
            table_data = []
            for c in clause_analyses:
                table_data.append({
                    "Risk Score": c["risk_score"],
                    "Level": c["risk_level"],
                    "Category": c["risk_category"],
                    "Clause (Preview)": c["clause_text"][:120] + ("..." if len(c["clause_text"]) > 120 else ""),
                })
            df = pd.DataFrame(table_data)
            st.dataframe(
                df.style.background_gradient(subset=["Risk Score"], cmap="RdYlGn_r"),
                use_container_width=True,
                hide_index=True,
            )

            # Remaining clauses (6–10) as expandable cards
            for i, clause_data in enumerate(clause_analyses[5:], 6):
                render_clause_card(clause_data, rank=i, show_explanation=False)

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        '<div style="text-align:center; color:#334155; font-size:0.78rem;">'
        'AI Legal Document Risk Analyser &nbsp;|&nbsp; For informational purposes only &nbsp;|&nbsp; '
        'Not a substitute for professional legal advice'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
