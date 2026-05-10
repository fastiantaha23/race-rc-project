"""
app.py  –  Streamlit UI for the Intelligent Reading Comprehension & Quiz System
==============================================================================
Four screens:
  1. Article Input
  2. Question & Answer Quiz View
  3. Hint Panel
  4. Developer / Analytics Dashboard

Run:  streamlit run ui/app.py
"""

import os
import sys
import time
import random
import json
import io
import csv
import datetime

import streamlit as st
import pandas as pd
import numpy as np

# ── make sure src/ is importable ─────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="QuizMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0e0f1a;
    color: #e8eaf0;
}

h1, h2, h3 { font-family: 'Syne', sans-serif; }

.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #7c6af7 0%, #4ecdc4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}
.hero-sub {
    color: #8b8fa8;
    font-size: 1.05rem;
    margin-bottom: 1.5rem;
}

/* Card containers */
.card {
    background: #161828;
    border: 1px solid #252840;
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
}

/* Option buttons */
.option-btn {
    display: block;
    width: 100%;
    padding: 0.8rem 1.2rem;
    margin: 0.4rem 0;
    border-radius: 10px;
    border: 2px solid #252840;
    background: #1c1e2e;
    color: #e8eaf0;
    cursor: pointer;
    text-align: left;
    font-size: 0.95rem;
    transition: all 0.2s;
}
.option-btn:hover { border-color: #7c6af7; background: #22254a; }
.option-correct  { border-color: #22c55e !important; background: #052e16 !important; }
.option-wrong    { border-color: #ef4444 !important; background: #2d0f0f !important; }
.option-selected { border-color: #7c6af7 !important; background: #22254a !important; }

/* Result badges */
.badge-correct { background:#052e16; color:#4ade80; border-radius:6px;
                 padding:4px 12px; font-weight:700; font-size:0.95rem; }
.badge-wrong   { background:#2d0f0f; color:#f87171; border-radius:6px;
                 padding:4px 12px; font-weight:700; font-size:0.95rem; }

/* Hint cards */
.hint-card {
    background: #1c1e2e;
    border-left: 4px solid #7c6af7;
    border-radius: 8px;
    padding: 0.8rem 1rem;
    margin: 0.5rem 0;
    font-size: 0.9rem;
    color: #c5c8e0;
}

/* Metric cards in dashboard */
.metric-card {
    background: #161828;
    border: 1px solid #252840;
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
}
.metric-val  { font-size: 2rem; font-weight: 700; color: #7c6af7; }
.metric-lab  { font-size: 0.8rem; color: #8b8fa8; margin-top: 2px; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #12142a;
    border-right: 1px solid #252840;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0e0f1a; }
::-webkit-scrollbar-thumb { background: #7c6af7; border-radius: 3px; }

/* Streamlit overrides */
.stButton > button {
    background: linear-gradient(135deg, #7c6af7, #4ecdc4);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 0.5rem 1.5rem;
}
.stButton > button:hover { opacity: 0.9; }
.stTextArea textarea {
    background: #1c1e2e;
    border: 1px solid #252840;
    color: #e8eaf0;
    border-radius: 8px;
}
div[data-baseweb="select"] > div {
    background: #1c1e2e;
    border-color: #252840;
}
.stAlert { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE DEFAULTS
# ─────────────────────────────────────────────────────────────────────────────
defaults = {
    "quiz_data":        None,
    "selected_option":  None,
    "checked":          False,
    "hints_shown":      0,
    "revealed":         False,
    "session_log":      [],
    "model_a_metrics":  [],
    "model_b_metrics":  [],
    "inference_log":    [],
    "quiz_system":      None,
    "system_ready":     False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ─────────────────────────────────────────────────────────────────────────────
# LOAD QUIZ SYSTEM (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_quiz_system():
    """Load the QuizSystem once and cache it."""
    try:
        from inference import QuizSystem
        qs = QuizSystem()
        return qs, qs.is_ready
    except Exception as e:
        return None, False


def ensure_system():
    if st.session_state.quiz_system is None:
        with st.spinner("🔄 Loading AI models… (first run may take a moment)"):
            qs, ready = load_quiz_system()
            st.session_state.quiz_system = qs
            st.session_state.system_ready = ready


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 QuizMind AI")
    st.markdown("*Intelligent Reading Comprehension*")
    st.divider()

    page = st.radio(
        "Navigate",
        ["📄 Article Input", "📝 Quiz View", "💡 Hint Panel", "📊 Dashboard"],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("### ℹ️ System Info")
    ensure_system()
    qs = st.session_state.quiz_system

    if qs and st.session_state.system_ready:
        st.success("✅ Models Loaded")
    else:
        st.warning("⚠️ Models not trained yet.\nRun preprocessing + training first.")

    st.markdown(f"**Session Attempts:** {len(st.session_state.session_log)}")
    st.markdown(f"**Hints Used:** {st.session_state.hints_shown}")


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: record inference event
# ─────────────────────────────────────────────────────────────────────────────
def log_inference(model: str, latency_ms: float, result: str):
    st.session_state.inference_log.append({
        "timestamp": datetime.datetime.now().isoformat(),
        "model":     model,
        "latency_ms": round(latency_ms, 2),
        "result":    result,
    })


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 — ARTICLE INPUT
# ─────────────────────────────────────────────────────────────────────────────
if page == "📄 Article Input":
    st.markdown('<p class="hero-title">📄 Article Input</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">Paste a reading passage or load a random RACE sample to generate a quiz.</p>',
                unsafe_allow_html=True)

    col_input, col_info = st.columns([3, 1])

    with col_input:
        mode = st.radio("Input Mode", ["✏️ Manual Text", "🎲 Random RACE Sample"],
                        horizontal=True)

        article_text = ""
        if mode == "✏️ Manual Text":
            article_text = st.text_area(
                "Paste your reading passage here:",
                height=260,
                placeholder="Once upon a time, in a land far away…\n\nPaste a paragraph or two here.",
            )
        else:
            if st.button("🎲 Load Random Sample"):
                if qs and st.session_state.system_ready:
                    sample = qs.random_race_sample()
                    if sample:
                        st.session_state.quiz_data = sample
                        st.session_state.selected_option = None
                        st.session_state.checked         = False
                        st.session_state.hints_shown     = 0
                        st.session_state.revealed        = False
                        st.success("✅ Sample loaded! Go to 📝 Quiz View.")
                    else:
                        st.error("Could not load RACE sample. Ensure data is preprocessed.")
                else:
                    st.error("Models not loaded. Please run training pipeline first.")

            if st.session_state.quiz_data:
                st.text_area("Loaded Article Preview:",
                             st.session_state.quiz_data["article"][:500] + "…",
                             height=160, disabled=True)

        # Submit button for manual text
        if mode == "✏️ Manual Text":
            if st.button("🚀 Generate Quiz from Text"):
                if not article_text.strip():
                    st.error("⚠️ Please paste a reading passage first.")
                elif len(article_text.strip().split()) < 30:
                    st.warning("⚠️ The passage seems too short. Please provide at least 30 words.")
                else:
                    if qs and st.session_state.system_ready:
                        with st.spinner("🤖 Generating question, distractors, and hints…"):
                            t0   = time.time()
                            data = qs.generate_full_quiz(article_text)
                            lat  = (time.time() - t0) * 1000
                        st.session_state.quiz_data       = data
                        st.session_state.selected_option = None
                        st.session_state.checked         = False
                        st.session_state.hints_shown     = 0
                        st.session_state.revealed        = False
                        log_inference("Model A+B (full quiz)", lat, "generated")
                        st.success("✅ Quiz generated! Go to 📝 Quiz View.")
                    else:
                        # Demo mode — build a minimal quiz without models
                        st.warning("Running in demo mode (models not trained).")
                        sentences = [s.strip() for s in article_text.split(".") if len(s.strip()) > 20]
                        q = f"What is the main topic discussed in the passage?"
                        a = sentences[0][:50] if sentences else "the topic"
                        data = {
                            "article":       article_text,
                            "question":      q,
                            "options":       {"A": a, "B": "An unrelated topic", "C": "Something else", "D": "None of the above"},
                            "correct_label": "A",
                            "correct_text":  a,
                            "hints":         ["Read the first sentence.", "Focus on the main subject.", sentences[0][:100] if sentences else ""]
                        }
                        st.session_state.quiz_data       = data
                        st.session_state.selected_option = None
                        st.session_state.checked         = False
                        st.session_state.hints_shown     = 0
                        st.session_state.revealed        = False
                        st.info("Demo quiz created. Navigate to 📝 Quiz View.")

    with col_info:
        st.markdown("""
        <div class="card">
        <b>💡 Tips</b><br><br>
        • Use passages of 100–500 words for best results.<br><br>
        • The AI will generate a question, 3 distractors, and 3 graduated hints.<br><br>
        • Or load a real RACE exam question!
        </div>
        """, unsafe_allow_html=True)

        if st.session_state.quiz_data:
            st.markdown("""
            <div class="card" style="border-color:#22c55e;">
            ✅ <b>Quiz ready!</b><br>
            Navigate to<br><b>📝 Quiz View</b>
            </div>
            """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 — QUIZ VIEW
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📝 Quiz View":
    st.markdown('<p class="hero-title">📝 Quiz View</p>', unsafe_allow_html=True)

    if not st.session_state.quiz_data:
        st.info("👈 Please go to **📄 Article Input** first to load or generate a quiz.")
        st.stop()

    data    = st.session_state.quiz_data
    article = data["article"]
    question = data["question"]
    options  = data["options"]
    correct  = data["correct_label"]

    # ── Article display ──────────────────────────────────────────────────────
    with st.expander("📖 Reading Passage", expanded=True):
        st.markdown(f'<div class="card" style="max-height:220px;overflow-y:auto;">{article}</div>',
                    unsafe_allow_html=True)

    st.divider()

    # ── Question ─────────────────────────────────────────────────────────────
    st.markdown(f"### ❓ {question}")
    st.caption("⚠️ AI-generated question — answers may contain errors.")

    # ── Option buttons ────────────────────────────────────────────────────────
    sel = st.session_state.selected_option
    checked = st.session_state.checked

    cols = st.columns(2)
    for i, (label, text) in enumerate(options.items()):
        col = cols[i % 2]
        with col:
            disabled = checked  # lock after checking
            clicked  = st.button(
                f"**{label}.** {text}",
                key=f"opt_{label}",
                disabled=disabled,
                use_container_width=True,
            )
            if clicked and not checked:
                st.session_state.selected_option = label
                st.rerun()

    # ── Colour-coded feedback ─────────────────────────────────────────────────
    if sel and not checked:
        st.info(f"You selected **{sel}**: {options[sel]}")

        check_col, _ = st.columns([1, 3])
        with check_col:
            if st.button("✅ Check Answer", type="primary"):
                st.session_state.checked = True

                # Model A verification
                if qs and st.session_state.system_ready:
                    t0 = time.time()
                    is_correct, conf, lat = qs.verify_answer(
                        article, question, options[sel])
                    log_inference("Model A (verifier)", lat,
                                   "correct" if is_correct else "wrong")

                    # Record to session log
                    st.session_state.session_log.append({
                        "question":      question[:80],
                        "selected":      sel,
                        "correct_label": correct,
                        "correct":       (sel == correct),
                        "model_conf":    round(conf, 3),
                        "timestamp":     datetime.datetime.now().isoformat(),
                    })

                    # Model A metrics update
                    st.session_state.model_a_metrics.append({
                        "y_true": 1 if sel == correct else 0,
                        "y_pred": 1 if is_correct    else 0,
                        "confidence": conf,
                        "latency_ms": lat,
                    })
                else:
                    # Heuristic fallback
                    st.session_state.session_log.append({
                        "question":      question[:80],
                        "selected":      sel,
                        "correct_label": correct,
                        "correct":       (sel == correct),
                        "model_conf":    0.0,
                        "timestamp":     datetime.datetime.now().isoformat(),
                    })
                st.rerun()

    if checked:
        user_correct = (sel == correct)
        if user_correct:
            st.markdown('<span class="badge-correct">✅ Correct!</span>',
                        unsafe_allow_html=True)
            st.success(f"The correct answer is **{correct}**: {options[correct]}")
        else:
            st.markdown('<span class="badge-wrong">❌ Incorrect</span>',
                        unsafe_allow_html=True)
            st.error(f"Your answer: **{sel}** — Correct: **{correct}**: {options[correct]}")

        # Show per-option explanations
        st.markdown("---")
        st.markdown("**Explanation:**")
        for label, text in options.items():
            if label == correct:
                st.markdown(f"✅ **{label}.** {text} — *This is the correct answer.*")
            elif label == sel and sel != correct:
                st.markdown(f"❌ **{label}.** {text} — *Distractor — plausible but incorrect.*")
            else:
                st.markdown(f"🔸 **{label}.** {text}")

        # New quiz button
        st.divider()
        if st.button("🔄 New Quiz"):
            st.session_state.quiz_data        = None
            st.session_state.selected_option  = None
            st.session_state.checked          = False
            st.session_state.hints_shown      = 0
            st.session_state.revealed         = False
            st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 — HINT PANEL
# ─────────────────────────────────────────────────────────────────────────────
elif page == "💡 Hint Panel":
    st.markdown('<p class="hero-title">💡 Hint Panel</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">Graduated hints guide you toward the answer without giving it away.</p>',
                unsafe_allow_html=True)

    if not st.session_state.quiz_data:
        st.info("👈 Please go to **📄 Article Input** first to load or generate a quiz.")
        st.stop()

    data    = st.session_state.quiz_data
    hints   = data.get("hints", [])
    if not hints:
        hints = [
            "Read the passage carefully from the beginning.",
            "Focus on the paragraph most relevant to the question.",
            "Look for the specific sentence that contains the answer.",
        ]

    n_hints = len(hints)
    shown   = st.session_state.hints_shown

    st.markdown(f"**Question:** {data['question']}")
    st.divider()

    # ── Progressive hint reveal ───────────────────────────────────────────────
    hint_labels = ["🟡 General Clue", "🟠 More Specific", "🔴 Near-Explicit"]
    for i in range(n_hints):
        label = hint_labels[i] if i < len(hint_labels) else f"Hint {i+1}"
        if i < shown:
            st.markdown(
                f'<div class="hint-card"><b>{label}</b><br>{hints[i]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="hint-card" style="opacity:0.35;filter:blur(4px);">'
                f'<b>{label}</b><br>{"█" * 60}</div>',
                unsafe_allow_html=True,
            )

    st.divider()

    # ── Hint buttons ──────────────────────────────────────────────────────────
    btn_cols = st.columns(3)
    with btn_cols[0]:
        if shown < n_hints:
            if st.button(f"💡 Show Hint {shown + 1}"):
                st.session_state.hints_shown += 1
                st.rerun()
        else:
            st.info("All hints revealed.")

    with btn_cols[1]:
        if shown >= n_hints and not st.session_state.revealed:
            if st.button("👁️ Reveal Answer"):
                st.session_state.revealed = True
                st.rerun()

    if st.session_state.revealed:
        correct_lbl  = data.get("correct_label", "?")
        correct_text = data.get("correct_text",  data.get("options",{}).get(correct_lbl,"?"))
        st.success(f"**Correct Answer — {correct_lbl}:** {correct_text}")

    # ── Hint progress bar ─────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(f"**Hints used:** {shown} / {n_hints}")
    st.progress(shown / max(n_hints, 1))


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4 — ANALYTICS DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📊 Dashboard":
    st.markdown('<p class="hero-title">📊 Analytics Dashboard</p>', unsafe_allow_html=True)

    # ── Model A live metrics ──────────────────────────────────────────────────
    st.subheader("Model A – Answer Verifier Performance")
    ma = st.session_state.model_a_metrics

    if ma:
        y_true = [r["y_true"] for r in ma]
        y_pred = [r["y_pred"] for r in ma]
        confs  = [r["confidence"] for r in ma]
        lats   = [r["latency_ms"] for r in ma]

        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
        acc  = accuracy_score(y_true, y_pred)
        f1   = f1_score(y_true, y_pred, average="macro", zero_division=0)
        prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
        rec  = recall_score(y_true, y_pred, average="macro", zero_division=0)
        avg_lat = np.mean(lats)

        c1, c2, c3, c4, c5 = st.columns(5)
        for col, val, lab in zip(
            [c1, c2, c3, c4, c5],
            [acc, f1, prec, rec, avg_lat],
            ["Accuracy", "Macro F1", "Precision", "Recall", "Avg Latency (ms)"]
        ):
            with col:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-val">{val:.3f}</div>'
                    f'<div class="metric-lab">{lab}</div></div>',
                    unsafe_allow_html=True,
                )

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=[0,1])
        cm_df = pd.DataFrame(cm,
                              index=["True 0","True 1"],
                              columns=["Pred 0","Pred 1"])
        st.markdown("**Confusion Matrix (session)**")
        st.dataframe(cm_df, use_container_width=False)
    else:
        st.info("No Model A inference data yet. Answer some quiz questions first.")

    # ── Load trained model metrics from CSV ───────────────────────────────────
    report_dir = os.path.join(ROOT, "report")
    results_path = os.path.join(report_dir, "model_a_results.csv")
    if os.path.exists(results_path):
        st.markdown("---")
        st.markdown("**Trained Model A Results (from last training run)**")
        df_res = pd.read_csv(results_path)
        st.dataframe(df_res, use_container_width=True)

    st.divider()

    # ── Model B metrics ────────────────────────────────────────────────────────
    st.subheader("Model B – Distractor & Hint Generator")
    dist_path = os.path.join(report_dir, "model_b_distractor_results.csv")
    hint_path = os.path.join(report_dir, "model_b_hint_results.csv")

    if os.path.exists(dist_path):
        st.markdown("**Distractor Ranker Results**")
        st.dataframe(pd.read_csv(dist_path), use_container_width=True)
    else:
        st.info("Distractor results not available. Run Model B training first.")

    if os.path.exists(hint_path):
        st.markdown("**Hint Scorer Results (Regression)**")
        st.dataframe(pd.read_csv(hint_path), use_container_width=True)

    st.divider()

    # ── Inference log ──────────────────────────────────────────────────────────
    st.subheader("Inference Log")
    log = st.session_state.inference_log
    if log:
        df_log = pd.DataFrame(log)
        st.dataframe(df_log, use_container_width=True)

        # Export button
        csv_buf = io.StringIO()
        df_log.to_csv(csv_buf, index=False)
        st.download_button(
            "⬇️ Export Log (CSV)",
            data=csv_buf.getvalue(),
            file_name="inference_log.csv",
            mime="text/csv",
        )
    else:
        st.info("No inference events logged yet.")

    # ── Session quiz log ───────────────────────────────────────────────────────
    st.subheader("Session Quiz History")
    sl = st.session_state.session_log
    if sl:
        df_sl = pd.DataFrame(sl)
        correct_count = df_sl["correct"].sum()
        total = len(df_sl)
        st.metric("Session Score", f"{correct_count} / {total}",
                   delta=f"{correct_count/total*100:.1f}%" if total else "0%")
        st.dataframe(df_sl[["question","selected","correct_label","correct","model_conf"]],
                     use_container_width=True)

        csv_buf2 = io.StringIO()
        df_sl.to_csv(csv_buf2, index=False)
        st.download_button(
            "⬇️ Export Session Log (CSV)",
            data=csv_buf2.getvalue(),
            file_name="session_log.csv",
            mime="text/csv",
        )
    else:
        st.info("No quiz attempts yet. Answer some questions first.")
