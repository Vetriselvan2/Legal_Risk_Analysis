"""
dashboard.py
------------
Enhanced Streamlit dashboard for the AI Legal Document Risk Analysis System.
Run with: streamlit run dashboard.py
"""

import os
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

from main import analyze_document


# ──────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Legal Risk Analyser",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ──────────────────────────────────────────────────────────────────────────────
# ENHANCED CUSTOM CSS
# ──────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>

/* Import font */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

/* Global */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: #e2e8f0;
}

/* Main app background */
.stApp {
    background-color: #0b1020;
}

/* Main content */
.main {
    background-color: #0b1020;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #0f172a 0%,
        #111827 100%
    );
    border-right: 1px solid #334155;
    box-shadow: 4px 0px 20px rgba(0,0,0,0.35);
}

/* Sidebar text */
[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

/* Headers */
h1, h2, h3, h4, h5 {
    color: #f8fafc !important;
}

/* Paragraphs */
p {
    color: #cbd5e1;
}

/* Cards */
.risk-card {
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 18px;
    border-left: 5px solid;
    background: #111827;
    box-shadow: 0 4px 20px rgba(0,0,0,0.25);
    border: 1px solid #1e293b;
}

.risk-card.high {
    border-color: #ef4444;
    background: linear-gradient(
        135deg,
        rgba(127,29,29,0.18),
        rgba(17,24,39,1)
    );
}

.risk-card.medium {
    border-color: #f59e0b;
    background: linear-gradient(
        135deg,
        rgba(120,53,15,0.18),
        rgba(17,24,39,1)
    );
}

.risk-card.low {
    border-color: #22c55e;
    background: linear-gradient(
        135deg,
        rgba(20,83,45,0.18),
        rgba(17,24,39,1)
    );
}

/* Section titles */
.section-title {
    font-size: 1.15rem;
    font-weight: 800;
    color: #cbd5e1;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 14px;
    padding-bottom: 8px;
    border-bottom: 1px solid #334155;
}

/* Decision badges */
.badge {
    display: inline-block;
    padding: 10px 28px;
    border-radius: 999px;
    font-weight: 800;
    font-size: 1rem;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.badge.accept {
    background: rgba(34,197,94,0.15);
    color: #4ade80;
    border: 1px solid #22c55e;
}

.badge.review {
    background: rgba(245,158,11,0.15);
    color: #fbbf24;
    border: 1px solid #f59e0b;
}

.badge.reject {
    background: rgba(239,68,68,0.15);
    color: #f87171;
    border: 1px solid #ef4444;
}

/* Upload box */
[data-testid="stFileUploader"] {
    background: #111827;
    border-radius: 16px;
    border: 1px dashed #475569;
    padding: 10px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(
        135deg,
        #7c3aed 0%,
        #4f46e5 100%
    );
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.85rem 1.8rem;
    font-weight: 700;
    font-size: 1rem;
    width: 100%;
    box-shadow: 0 4px 14px rgba(124,58,237,0.35);
    transition: all 0.25s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 18px rgba(124,58,237,0.45);
}

/* Metrics */
[data-testid="stMetric"] {
    background: #111827;
    border: 1px solid #1e293b;
    padding: 16px;
    border-radius: 14px;
    box-shadow: 0 4px 16px rgba(0,0,0,0.2);
}

[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #f8fafc !important;
    font-size: 2rem !important;
    font-weight: 800 !important;
}

/* Expanders */
.streamlit-expanderHeader {
    background-color: #111827 !important;
    border-radius: 10px !important;
    color: #f8fafc !important;
    font-weight: 700 !important;
    border: 1px solid #334155;
}

.streamlit-expanderContent {
    background-color: #161b2e !important;
    border-radius: 10px;
    padding: 18px !important;
    border: 1px solid #334155;
}

.streamlit-expanderContent p,
.streamlit-expanderContent span,
.streamlit-expanderContent div {
    color: #e2e8f0 !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    background-color: #111827 !important;
    border-radius: 12px;
    border: 1px solid #334155;
}

/* Chart containers */
.chart-container {
    background: #111827;
    border: 1px solid #1e293b;
    border-radius: 16px;
    padding: 14px;
    box-shadow: 0 4px 18px rgba(0,0,0,0.25);
}

/* Input fields */
input {
    background-color: #111827 !important;
    color: #f8fafc !important;
}

/* Divider */
hr {
    border-color: #334155 !important;
}

/* Hide Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ──────────────────────────────────────────────────────────────────────────────

def score_color(score: float) -> str:
    if score >= 65:
        return "#ef4444"
    elif score >= 35:
        return "#f59e0b"
    return "#22c55e"


def decision_color(decision: str) -> str:
    return {
        "Accept": "#22c55e",
        "Review": "#f59e0b",
        "Reject": "#ef4444"
    }.get(decision, "#94a3b8")


def level_color(level: str) -> str:
    return {
        "HIGH": "#ef4444",
        "MEDIUM": "#f59e0b",
        "LOW": "#22c55e"
    }.get(level, "#94a3b8")


# ──────────────────────────────────────────────────────────────────────────────
# GAUGE CHART
# ──────────────────────────────────────────────────────────────────────────────

def make_gauge(score: float) -> go.Figure:

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,

        number={
            "font": {
                "size": 58,
                "color": score_color(score)
            }
        },

        gauge={

            "axis": {
                "range": [0, 100],
                "tickwidth": 1,
                "tickcolor": "#64748b",
                "tickfont": {
                    "color": "#94a3b8",
                    "size": 11
                },
            },

            "bar": {
                "color": score_color(score),
                "thickness": 0.18
            },

            "bgcolor": "#111827",

            "borderwidth": 0,

            "steps": [
                {"range": [0, 35], "color": "#14532d"},
                {"range": [35, 65], "color": "#78350f"},
                {"range": [65, 100], "color": "#7f1d1d"},
            ],

            "threshold": {
                "line": {
                    "color": "#ffffff",
                    "width": 4
                },
                "thickness": 0.75,
                "value": score,
            },
        },

        title={
            "text": "OVERALL RISK SCORE",
            "font": {
                "size": 16,
                "color": "#cbd5e1"
            }
        },
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=300,
        margin=dict(t=40, b=10, l=20, r=20),
        font={"color": "#e2e8f0"},
    )

    return fig


# ──────────────────────────────────────────────────────────────────────────────
# PIE CHART
# ──────────────────────────────────────────────────────────────────────────────

def make_distribution_pie(clause_analyses: list) -> go.Figure:

    counts = {"HIGH": 0, "MEDIUM": 0}

    for c in clause_analyses:
        lvl = c.get("risk_level", "MEDIUM")
        if lvl in counts:
            counts[lvl] += 1

    fig = go.Figure(go.Pie(

        labels=list(counts.keys()),
        values=list(counts.values()),

        hole=0.58,

        marker=dict(
            colors=["#ef4444", "#f59e0b"],
            line=dict(color="#0b1020", width=4)
        ),

        textfont=dict(
            color="#ffffff",
            size=14
        ),

        textinfo="percent+label",
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        height=280,
        margin=dict(t=10, b=10, l=10, r=10),
        font=dict(color="#e2e8f0"),
    )

    return fig
# ──────────────────────────────────────────────────────────────────────────────
# HISTOGRAM
# ──────────────────────────────────────────────────────────────────────────────

def make_score_histogram(clause_analyses: list) -> go.Figure:

    scores = [c["risk_score"] for c in clause_analyses]

    fig = go.Figure(go.Histogram(

        x=scores,
        nbinsx=10,

        marker=dict(
            color="#7c3aed",
            line=dict(color="#111827", width=1)
        ),

    ))

    fig.update_layout(

        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",

        xaxis=dict(
            title="Risk Score",
            color="#94a3b8",
            gridcolor="#1e293b",
            range=[0, 100]
        ),

        yaxis=dict(
            title="Count",
            color="#94a3b8",
            gridcolor="#1e293b"
        ),

        height=280,

        margin=dict(
            t=10,
            b=10,
            l=10,
            r=10
        ),

        font=dict(color="#e2e8f0"),

        bargap=0.08,
    )

    return fig


# ──────────────────────────────────────────────────────────────────────────────
# CATEGORY BAR CHART
# ──────────────────────────────────────────────────────────────────────────────

def make_category_bar(clause_analyses: list) -> go.Figure:

    counts = {}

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
            colorscale=[
                [0, "#f59e0b"],
                [1, "#ef4444"]
            ],
            line=dict(
                color="#111827",
                width=1
            ),
        ),

        text=values,
        textposition='outside',

        textfont=dict(
            color="#e2e8f0"
        ),
    ))

    fig.update_layout(

        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",

        xaxis=dict(
            color="#94a3b8",
            gridcolor="#1e293b"
        ),

        yaxis=dict(
            color="#94a3b8"
        ),

        height=max(240, len(labels) * 45),

        margin=dict(
            t=10,
            b=10,
            l=10,
            r=40
        ),

        font=dict(
            color="#e2e8f0"
        ),
    )

    return fig


# ──────────────────────────────────────────────────────────────────────────────
# CLAUSE CARD
# ──────────────────────────────────────────────────────────────────────────────

def render_clause_card(clause_data: dict, rank: int, show_explanation: bool = True):

    level = clause_data["risk_level"]
    score = clause_data["risk_score"]

    level_class = level.lower()

    color = level_color(level)
    sc = score_color(score)

    header = (

        f'<div class="risk-card {level_class}">'

        f'<div style="display:flex; justify-content:space-between; '
        f'align-items:center; margin-bottom:12px;">'

        f'<span style="font-weight:800; color:{color}; '
        f'font-size:1rem;">'

        f'#{rank} &nbsp; {level} RISK'

        f'</span>'

        f'<span style="background:{sc}22; '
        f'color:{sc}; '
        f'border:1px solid {sc}55; '
        f'padding:6px 16px; '
        f'border-radius:999px; '
        f'font-weight:800; '
        f'font-size:0.9rem;">'

        f'Score: {score:.1f}'

        f'</span>'
        f'</div>'

        f'<div style="color:#94a3b8; '
        f'font-size:0.82rem; '
        f'margin-bottom:10px;">'

        f'Category: '

        f'<span style="color:#e2e8f0;">'
        f'{clause_data["risk_category"]}'
        f'</span>'

        f'</div>'
    )

    clause_html = (

        f'<div style="background:#0b1020; '
        f'border-radius:10px; '
        f'padding:14px; '
        f'font-size:0.95rem; '
        f'color:#f8fafc; '
        f'line-height:1.8; '
        f'margin-bottom:14px; '
        f'border:1px solid #1e293b;">'

        f'<em>"{clause_data["clause_text"]}"</em>'

        f'</div>'
    )

    score_breakdown = (

        f'<div style="display:flex; gap:10px; '
        f'flex-wrap:wrap; margin-bottom:10px;">'

        f'<span style="background:#1e293b; '
        f'color:#cbd5e1; '
        f'padding:4px 12px; '
        f'border-radius:999px; '
        f'font-size:0.78rem;">'

        f'Semantic: {clause_data["semantic_score"]:.1f}'

        f'</span>'

        f'<span style="background:#1e293b; '
        f'color:#cbd5e1; '
        f'padding:4px 12px; '
        f'border-radius:999px; '
        f'font-size:0.78rem;">'

        f'Ambiguity: {clause_data["ambiguity_score"]:.1f}'

        f'</span>'

        f'<span style="background:#1e293b; '
        f'color:#cbd5e1; '
        f'padding:4px 12px; '
        f'border-radius:999px; '
        f'font-size:0.78rem;">'

        f'Pattern: +{clause_data["pattern_score"]:.0f}'

        f'</span>'

        f'<span style="background:#1e293b; '
        f'color:#cbd5e1; '
        f'padding:4px 12px; '
        f'border-radius:999px; '
        f'font-size:0.78rem;">'

        f'Structure: +{clause_data["structure_score"]:.0f}'

        f'</span>'

        f'</div>'
    )

    footer = '</div>'

    st.markdown(
        header + clause_html + score_breakdown + footer,
        unsafe_allow_html=True
    )

    # ── AI Explanation ────────────────────────────────────────────────────

    if show_explanation and clause_data.get("explanation"):

        with st.expander("🔍 View AI Explanation", expanded=(rank <= 2)):

            explanation = clause_data["explanation"]

            sections = {

                "MEANING:": (
                    "📖 What it Means",
                    "#60a5fa"
                ),

                "WHY RISKY:": (
                    "⚠️ Why It's Risky",
                    "#f59e0b"
                ),

                "REAL-WORLD IMPACT:": (
                    "💥 Real-World Impact",
                    "#ef4444"
                ),

                "RECOMMENDATION:": (
                    "✅ Recommendation",
                    "#22c55e"
                ),
            }

            remaining = explanation

            for key, (label, clr) in sections.items():

                if key in remaining:

                    parts = remaining.split(key, 1)

                    remaining_after = (
                        parts[1]
                        if len(parts) > 1
                        else ""
                    )

                    next_idx = len(remaining_after)

                    for other_key in sections:

                        if other_key != key and other_key in remaining_after:

                            idx = remaining_after.index(other_key)

                            if idx < next_idx:
                                next_idx = idx

                    content = remaining_after[:next_idx].strip()

                    remaining = remaining_after[next_idx:]

                    st.markdown(

                        f'<div style="margin-bottom:18px;">'

                        f'<div style="color:{clr}; '
                        f'font-weight:800; '
                        f'font-size:1rem; '
                        f'margin-bottom:6px;">'

                        f'{label}'

                        f'</div>'

                        f'<div style="color:#e2e8f0; '
                        f'font-size:0.93rem; '
                        f'line-height:1.9;">'

                        f'{content}'

                        f'</div>'

                        f'</div>',

                        unsafe_allow_html=True,
                    )

    # ── Ambiguity Flags ───────────────────────────────────────────────────

    if clause_data.get("ambiguity_flags"):

        flags = clause_data["ambiguity_flags"]

        st.markdown(

            '<div style="margin-top:-6px; margin-bottom:16px;">'

            + " ".join(

                f'<span style="background:#312e81; '
                f'color:#c7d2fe; '
                f'padding:4px 10px; '
                f'border-radius:999px; '
                f'font-size:0.74rem; '
                f'margin-right:5px;">'

                f'{flag}'

                f'</span>'

                for flag in flags[:5]

            )

            + '</div>',

            unsafe_allow_html=True,
        )


# ──────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────────────────────────

def render_sidebar():

    with st.sidebar:

        st.markdown(

            '<div style="text-align:center; padding:18px 0;">'

            '<div style="font-size:3rem;">⚖️</div>'

            '<div style="font-size:1.4rem; '
            'font-weight:800; '
            'color:#f8fafc; '
            'margin-top:8px;">'

            'Legal Risk Analyser'

            '</div>'

            '<div style="font-size:0.85rem; '
            'color:#94a3b8; '
            'margin-top:4px;">'

            'AI-Powered Contract Review'

            '</div>'

            '</div>',

            unsafe_allow_html=True,
        )

        st.divider()

        # ── Configuration ───────────────────────────────────────────────

        st.markdown(
            '<div class="section-title">Configuration</div>',
            unsafe_allow_html=True
        )

        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            placeholder="sk-...",
            help="Your API key is used only for this session."
        )

        st.divider()

        # ── Risk Scale ──────────────────────────────────────────────────

        st.markdown(
            '<div class="section-title">Risk Scale</div>',
            unsafe_allow_html=True
        )

        for label, clr, rng in [

            ("LOW RISK", "#22c55e", "0 – 34"),

            ("MEDIUM RISK", "#f59e0b", "35 – 64"),

            ("HIGH RISK", "#ef4444", "65 – 100"),

        ]:

            st.markdown(

                f'<div style="display:flex; '
                f'align-items:center; '
                f'gap:10px; '
                f'margin-bottom:12px;">'

                f'<div style="width:12px; '
                f'height:12px; '
                f'border-radius:50%; '
                f'background:{clr}; '
                f'box-shadow:0 0 10px {clr};"></div>'

                f'<span style="color:#e2e8f0; '
                f'font-size:0.88rem;">'

                f'{label}'

                f'</span>'

                f'<span style="color:#64748b; '
                f'font-size:0.8rem; '
                f'margin-left:auto;">'

                f'{rng}'

                f'</span>'

                f'</div>',

                unsafe_allow_html=True,
            )

        st.divider()

        st.markdown(

            '<div style="color:#64748b; '
            'font-size:0.75rem; '
            'text-align:center;">'

            'For informational purposes only.<br>'
            'Not a substitute for legal advice.'

            '</div>',

            unsafe_allow_html=True,
        )

    return api_key
# ──────────────────────────────────────────────────────────────────────────────
# MAIN APP
# ──────────────────────────────────────────────────────────────────────────────

def main():

    api_key = render_sidebar()

    # ── Hero Header ───────────────────────────────────────────────────────

    st.markdown("""

    <div style="
    background: linear-gradient(135deg,#111827,#1e293b);
    padding:28px;
    border-radius:20px;
    border:1px solid #334155;
    margin-bottom:28px;
    box-shadow:0 6px 24px rgba(0,0,0,0.28);
    ">

    <h1 style="
    color:#f8fafc;
    margin:0;
    font-size:2.2rem;
    font-weight:800;
    ">
    ⚖️ AI Legal Document Risk Analysis
    </h1>

    <p style="
    color:#94a3b8;
    margin-top:10px;
    font-size:1rem;
    line-height:1.7;
    ">
    Semantic AI-powered contract review and legal risk intelligence platform
    </p>

    </div>

    """, unsafe_allow_html=True)

    # ── Upload Zone ──────────────────────────────────────────────────────

    uploaded_file = st.file_uploader(
        "Upload Legal PDF",
        type=["pdf"],
        help="Supported: contracts, NDAs, employment agreements, loan documents",
        label_visibility="collapsed",
    )

    # ── Empty Upload Screen ──────────────────────────────────────────────

    if uploaded_file is None:

        st.markdown("""

        <div style="
        border:2px dashed #334155;
        border-radius:20px;
        padding:60px;
        text-align:center;
        background:#111827;
        ">

        <div style="
        font-size:4rem;
        margin-bottom:16px;
        ">
        📄
        </div>

        <div style="
        font-size:1.2rem;
        color:#f8fafc;
        font-weight:700;
        ">
        Upload a Legal PDF Document
        </div>

        <div style="
        font-size:0.92rem;
        color:#94a3b8;
        margin-top:10px;
        line-height:1.8;
        ">
        Analyse contracts using AI-powered semantic risk detection,<br>
        hybrid scoring, and contextual legal explanations.
        </div>

        </div>

        """, unsafe_allow_html=True)

        return

    # ── Analyse Button ───────────────────────────────────────────────────

    col_btn, col_info = st.columns([2, 5])

    with col_btn:

        run = st.button(
            "🔍 Analyse Document",
            use_container_width=True
        )

    with col_info:

        st.markdown(

            f'<div style="padding:12px 0; '
            f'color:#94a3b8; '
            f'font-size:0.92rem;">'

            f'📎 <strong style="color:#f8fafc;">'
            f'{uploaded_file.name}'
            f'</strong>'

            f' &nbsp; | &nbsp; '

            f'{uploaded_file.size / 1024:.1f} KB'

            f'</div>',

            unsafe_allow_html=True,
        )

    if not run:
        return

    # ── API KEY VALIDATION ───────────────────────────────────────────────

    if not api_key:

        st.warning(
            "⚠️ Please enter your OpenAI API key in the sidebar."
        )

        return

    # ── Progress UI ──────────────────────────────────────────────────────

    progress_bar = st.progress(0)

    status_text = st.empty()

    def progress_callback(step, total, msg):

        pct = int((step / total) * 100)

        progress_bar.progress(pct)

        status_text.markdown(

            f'<div style="color:#cbd5e1; '
            f'font-size:0.95rem; '
            f'margin-top:6px;">'

            f'⚙️ {msg}'

            f'</div>',

            unsafe_allow_html=True,
        )

    # ── Run Analysis ─────────────────────────────────────────────────────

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

    # ── Results ──────────────────────────────────────────────────────────

    overall_score = results["overall_score"]

    risk_decision = results["risk_decision"]

    clause_analyses = results["clause_analyses"]

    document_summary = results["document_summary"]

    st.markdown("---")

    # ─────────────────────────────────────────────────────────────────────
    # TOP SECTION
    # ─────────────────────────────────────────────────────────────────────

    col_gauge, col_right = st.columns([1, 2])

    # ── Gauge ────────────────────────────────────────────────────────────

    with col_gauge:

        st.markdown(
            '<div class="chart-container">',
            unsafe_allow_html=True
        )

        st.plotly_chart(
            make_gauge(overall_score),
            use_container_width=True,
            config={"displayModeBar": False}
        )

        decision_class = risk_decision.lower()

        icons = {
            "Accept": "✅",
            "Review": "⚠️",
            "Reject": "🚫"
        }

        st.markdown(

            f'<div style="text-align:center; margin-top:-10px;">'

            f'<span class="badge {decision_class}">'

            f'{icons.get(risk_decision,"")} '
            f'{risk_decision}'

            f'</span>'

            f'</div>',

            unsafe_allow_html=True,
        )

        st.markdown('</div>', unsafe_allow_html=True)

    # ── Right Panel ──────────────────────────────────────────────────────

    with col_right:

        high_count = sum(
            1 for c in clause_analyses
            if c["risk_level"] == "HIGH"
        )

        med_count = sum(
            1 for c in clause_analyses
            if c["risk_level"] == "MEDIUM"
        )

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "🔴 High Risk",
            str(high_count)
        )

        m2.metric(
            "🟡 Medium Risk",
            str(med_count)
        )

        m3.metric(
            "📄 Clauses",
            str(len(clause_analyses))
        )

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown(
            '<div class="section-title">'
            'Document Summary'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown(

            f'<div style="background:#111827; '
            f'border-radius:16px; '
            f'padding:20px; '
            f'border:1px solid #1e293b; '
            f'color:#e2e8f0; '
            f'line-height:1.9; '
            f'font-size:0.95rem; '
            f'box-shadow:0 4px 18px rgba(0,0,0,0.22);">'

            f'{document_summary}'

            f'</div>',

            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ─────────────────────────────────────────────────────────────────────
    # ANALYTICS SECTION
    # ─────────────────────────────────────────────────────────────────────

    st.markdown(

        '<div class="section-title">'
        'Risk Analytics'
        '</div>',

        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    # ── Pie Chart ────────────────────────────────────────────────────────

    with c1:

        st.markdown(
            '<div class="chart-container">',
            unsafe_allow_html=True
        )

        st.markdown(

            '<div style="color:#cbd5e1; '
            'font-size:0.9rem; '
            'font-weight:700; '
            'text-align:center; '
            'margin-bottom:8px;">'

            'Risk Level Distribution'

            '</div>',

            unsafe_allow_html=True,
        )

        st.plotly_chart(
            make_distribution_pie(clause_analyses),
            use_container_width=True,
            config={"displayModeBar": False}
        )

        st.markdown('</div>', unsafe_allow_html=True)

    # ── Histogram ────────────────────────────────────────────────────────

    with c2:

        st.markdown(
            '<div class="chart-container">',
            unsafe_allow_html=True
        )

        st.markdown(

            '<div style="color:#cbd5e1; '
            'font-size:0.9rem; '
            'font-weight:700; '
            'text-align:center; '
            'margin-bottom:8px;">'

            'Risk Score Distribution'

            '</div>',

            unsafe_allow_html=True,
        )

        st.plotly_chart(
            make_score_histogram(clause_analyses),
            use_container_width=True,
            config={"displayModeBar": False}
        )

        st.markdown('</div>', unsafe_allow_html=True)

    # ── Category Bar ─────────────────────────────────────────────────────

    with c3:

        st.markdown(
            '<div class="chart-container">',
            unsafe_allow_html=True
        )

        st.markdown(

            '<div style="color:#cbd5e1; '
            'font-size:0.9rem; '
            'font-weight:700; '
            'text-align:center; '
            'margin-bottom:8px;">'

            'Risk Categories'

            '</div>',

            unsafe_allow_html=True,
        )

        st.plotly_chart(
            make_category_bar(clause_analyses),
            use_container_width=True,
            config={"displayModeBar": False}
        )

        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    # ─────────────────────────────────────────────────────────────────────
    # TOP RISKY CLAUSES
    # ─────────────────────────────────────────────────────────────────────

    st.markdown(

        '<div class="section-title">'
        'Top 5 Risky Clauses (AI Explained)'
        '</div>',

        unsafe_allow_html=True
    )

    top5 = [c for c in clause_analyses[:5]]

    if top5:

        for i, clause_data in enumerate(top5, 1):

            render_clause_card(
                clause_data,
                rank=i,
                show_explanation=True
            )

    else:

        st.success(
            "✅ No significant risk clauses detected."
        )

    # ─────────────────────────────────────────────────────────────────────
    # FULL CLAUSE TABLE
    # ─────────────────────────────────────────────────────────────────────

    if len(clause_analyses) > 5:

        st.markdown("---")

        st.markdown(

            '<div class="section-title">'
            'All Analysed Clauses'
            '</div>',

            unsafe_allow_html=True
        )

        with st.expander(
            f"View all {len(clause_analyses)} analysed clauses",
            expanded=False
        ):

            table_data = []

            for c in clause_analyses:

                table_data.append({

                    "Risk Score": c["risk_score"],

                    "Level": c["risk_level"],

                    "Category": c["risk_category"],

                    "Clause Preview":
                        c["clause_text"][:120]
                        + ("..." if len(c["clause_text"]) > 120 else ""),

                })

            df = pd.DataFrame(table_data)

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
            )

            # Remaining clauses

            for i, clause_data in enumerate(clause_analyses[5:], 6):

                render_clause_card(
                    clause_data,
                    rank=i,
                    show_explanation=False
                )

    # ─────────────────────────────────────────────────────────────────────
    # FOOTER
    # ─────────────────────────────────────────────────────────────────────

    st.markdown("---")

    st.markdown("""

    <div style="
    text-align:center;
    color:#475569;
    font-size:0.8rem;
    padding-bottom:20px;
    ">

    AI Legal Document Risk Analyser <br><br>

    For informational purposes only — not a substitute for professional legal advice.

    </div>

    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()