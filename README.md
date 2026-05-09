# ⚖️ AI Legal Document Risk Analysis System

An AI-powered pipeline that analyses legal PDFs, detects risky clauses,
scores them with a hybrid engine, and generates human-readable explanations
via OpenAI GPT — all inside a clean Streamlit dashboard.

---

## 📁 Project Structure

```
legal_risk_system/
├── pdf_processor.py       # PDF text extraction (PyMuPDF)
├── clause_segmenter.py    # Clause segmentation & filtering
├── ml_model.py            # SentenceTransformer embeddings
├── ambiguity_detector.py  # Vague language detection
├── rag_engine.py          # FAISS vector search (RAG)
├── ai_engine.py           # OpenAI LLM explanation generator
├── main.py                # Pipeline orchestrator
├── dashboard.py           # Streamlit UI
├── requirements.txt       # Python dependencies
└── README.md
```

---

## ⚙️ Setup Instructions

### 1. Create a virtual environment (recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** The first run will download the `all-MiniLM-L6-v2` model (~90 MB) automatically.

### 3. Set your OpenAI API key

You can either:

**Option A — Enter it in the sidebar** when the dashboard opens (easiest).

**Option B — Set it as an environment variable:**

```bash
# Windows (Command Prompt)
set OPENAI_API_KEY=sk-your-key-here

# Windows (PowerShell)
$env:OPENAI_API_KEY = "sk-your-key-here"

# Mac / Linux
export OPENAI_API_KEY="sk-your-key-here"
```

---

## 🚀 Run the Dashboard

```bash
streamlit run dashboard.py
```

The dashboard will open at **http://localhost:8501** in your browser.

---

## 🧠 How It Works

### Pipeline

```
PDF Upload
   ↓
PDF Processing     — PyMuPDF text extraction + cleaning
   ↓
Clause Segmentation — Split into meaningful clauses (max 25)
   ↓
ML Embeddings      — SentenceTransformer (all-MiniLM-L6-v2)
   ↓
Hybrid Risk Scoring:
   ├── Semantic Score    (embedding cosine similarity × 0.6)
   ├── Ambiguity Score   (vague terms × 0.2)
   ├── Pattern Score     (legal risk signals + critical floor)
   └── Structure Score   (length + complexity)
   ↓
Ranking & Filtering   — Top 10 unique risky clauses
   ↓
RAG Retrieval         — FAISS search over 30 reference clauses
   ↓
LLM Explanation       — OpenAI GPT explanations for top 5
   ↓
Streamlit Dashboard   — Gauge, decision, cards, charts
```

### Risk Score Formula

```
Final Score = (Semantic × 0.6) + (Ambiguity × 0.2) + Pattern Score + Structure Score
```

| Component       | Source                    | Max Contribution |
|-----------------|---------------------------|-----------------|
| Semantic Score  | SentenceTransformer       | 60              |
| Ambiguity Score | Keyword/regex detection   | 20              |
| Pattern Score   | Legal risk signals        | 30 per tier     |
| Structure Score | Length + comma complexity | 10              |

**Critical Floor:** If a critical pattern is detected (e.g., "waive rights", "override law"), the score is forced to ≥ 70.

### Risk Decisions

| Score Range | Decision |
|-------------|----------|
| 0 – 34      | ✅ Accept |
| 35 – 64     | ⚠️ Review |
| 65 – 100    | 🚫 Reject |

---

## 💡 Tips

- Works best with **text-based PDFs** (not scanned images).
- For scanned documents, use OCR software (e.g., Adobe Acrobat) to create a searchable PDF first.
- The model download happens only on the first run; subsequent runs are faster.
- API calls are made only for the top 5 clauses to minimise cost.

---

## 🔒 Privacy

- Your PDF is processed locally on your machine.
- Only the top 5 risky clause texts are sent to OpenAI for explanation generation.
- Your API key is used only for the current session.

---

## 📋 Requirements

- Python 3.9+
- OpenAI API key (GPT-3.5-Turbo access)
- ~500 MB disk space (model + dependencies)
- Internet connection (for model download and OpenAI API)
