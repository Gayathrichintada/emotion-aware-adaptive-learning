
import os
import html

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from emotion_engine import analyze_emotion
from ml_emotion_engine import analyze_ensemble
from gemini_service import generate_guidance
from adaptive_engine import get_adaptive_action


load_dotenv()

st.set_page_config(
    page_title="Emotion-Aware Adaptive Learning",
    page_icon="🧠",
    layout="wide",
)


# ============================================================
# STYLING
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --accent: #6558d3;
        --accent-soft: rgba(101, 88, 211, 0.10);
        --surface: var(--secondary-background-color);
        --border: rgba(128, 128, 128, 0.22);
    }

    .block-container {
        max-width: 1200px;
        padding-top: 2.6rem;
        padding-bottom: 3rem;
    }

    .main-title {
        display: block;
        font-size: clamp(1.8rem, 3vw, 2.45rem);
        font-weight: 800;
        letter-spacing: -0.035em;
        line-height: 1.25;
        margin-top: 0.1rem;
        margin-bottom: 0.45rem;
        overflow: visible;
    }

    .subtitle {
        color: var(--text-color);
        opacity: 0.72;
        margin-bottom: 1.5rem;
        font-size: 0.98rem;
    }

    .section-kicker {
        display: block;
        color: #8b80e8;
        font-size: 0.78rem;
        font-weight: 750;
        letter-spacing: 0.10em;
        text-transform: uppercase;
        line-height: 1.5;
        padding-top: 0.15rem;
        margin-top: 0.15rem;
        margin-bottom: 0.45rem;
        overflow: visible;
    }

    .chat-user {
        background: var(--accent-soft);
        padding: 14px 16px;
        border-radius: 16px 16px 5px 16px;
        margin: 12px 0 12px 9%;
        border: 1px solid rgba(101, 88, 211, 0.22);
        overflow-wrap: anywhere;
    }

    .chat-ai {
        background: var(--secondary-background-color);
        padding: 15px 17px;
        border-radius: 16px 16px 16px 5px;
        margin: 12px 9% 12px 0;
        border: 1px solid var(--border);
        overflow-wrap: anywhere;
    }

    .metric-card {
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 16px;
        background: var(--secondary-background-color);
    }

    .recommendation {
        padding: 15px 16px;
        border-radius: 14px;
        border: 1px solid var(--border);
        margin-bottom: 12px;
        background: var(--secondary-background-color);
    }

    div[data-testid="stForm"] {
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 1rem 1rem 0.65rem 1rem;
        background: var(--secondary-background-color);
    }

    div[data-testid="stTabs"] button {
        font-weight: 650;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        border-radius: 11px;
        font-weight: 650;
        min-height: 2.7rem;
    }

    div[data-testid="stMetric"] {
        border: 1px solid var(--border);
        padding: 14px 16px;
        border-radius: 14px;
        background: var(--secondary-background-color);
    }

    div[data-testid="stAlert"] {
        border-radius: 12px;
    }

    @media (max-width: 700px) {
        .block-container {
            padding-top: 1.2rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }
        .chat-user {
            margin-left: 3%;
        }
        .chat-ai {
            margin-right: 3%;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# CONFIGURATION
# ============================================================

LOG_FILE = "data/interactions.csv"

EMOTIONS = [
    "Confused",
    "Frustrated",
    "Curious",
    "Confident",
    "Bored",
]

RECOMMENDATIONS = {
    "Confused": [
        "Review the fundamentals of the current topic.",
        "Break difficult concepts into smaller steps.",
        "Solve one easy practice question before moving forward.",
    ],
    "Frustrated": [
        "Focus on one concept instead of the entire topic.",
        "Study a small worked example before attempting a problem.",
        "Take a short break if needed, then try a simpler question.",
    ],
    "Bored": [
        "Try an interactive exercise or coding challenge.",
        "Connect the concept to a practical, real-world example.",
        "Change the learning activity to make practice more engaging.",
    ],
    "Curious": [
        "Explore related concepts and additional examples.",
        "Investigate a deeper question about the current topic.",
        "Explore an advanced application of the concept.",
    ],
    "Confident": [
        "Attempt a more challenging problem.",
        "Explore edge cases and advanced concepts.",
        "Test your understanding without looking at the solution.",
    ],
}


# ============================================================
# CSV HELPERS
# ============================================================

def save_interaction(row):
    """Append an interaction to the CSV log."""

    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)

    df = pd.DataFrame([row])

    if os.path.exists(LOG_FILE) and os.path.getsize(LOG_FILE) > 0:
        df.to_csv(
            LOG_FILE,
            mode="a",
            header=False,
            index=False,
        )
    else:
        df.to_csv(LOG_FILE, index=False)


def load_interactions():
    """Load interaction history safely."""

    if not os.path.exists(LOG_FILE):
        return pd.DataFrame()

    try:
        df = pd.read_csv(LOG_FILE)

        if df.empty:
            return df

        # Handle older CSV files with missing columns.
        expected_columns = [
            "timestamp",
            "topic",
            "input",
            "emotion",
            "confidence",
            "adaptive_action",
            "gemini_response",
        ]

        for column in expected_columns:
            if column not in df.columns:
                df[column] = None

        df["confidence"] = pd.to_numeric(
            df["confidence"],
            errors="coerce",
        )

        return df

    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


# ============================================================
# PERSONALIZED RECOMMENDATION LOGIC
# ============================================================

def get_recommendation_emotion(df):
    """
    Use recent interactions for immediate recommendations.
    Fall back to the overall most frequent emotion when needed.
    """

    if df.empty or "emotion" not in df.columns:
        return None

    valid = df[df["emotion"].isin(EMOTIONS)]

    if valid.empty:
        return None

    recent = valid.tail(3)
    recent_emotions = recent["emotion"].dropna()

    if not recent_emotions.empty:
        return recent_emotions.mode().iloc[0]

    return valid["emotion"].mode().iloc[0]


def get_topic_recommendation(df):
    """Find the latest meaningful topic, ignoring blank/placeholder values."""
    if df.empty or "topic" not in df.columns:
        return "Not specified"
    topics = df["topic"].dropna().astype(str).str.strip()
    topics = topics[~topics.str.lower().isin(["", "not specified", "none", "nan", "unknown"])]
    return topics.iloc[-1] if not topics.empty else "Not specified"


def build_topic_recommendations(topic, emotion, latest_input=""):
    """Create concrete next steps tailored to the topic, question, and emotion."""
    topic = topic if topic and topic != "Not specified" else "your current subject"
    topic_safe = html.escape(str(topic))
    input_text = str(latest_input or "").strip()
    input_safe = html.escape(input_text[:240])

    # Focus on the most recently mentioned concept, not the first one found.
    # Example: in "I understand 2NF now. How does 3NF improve design?",
    # choose 3NF because it is the concept in the latest part of the question.
    concept = ""
    if input_text:
        import re
        patterns = [
            (r"partial dependency", "partial dependency"),
            (r"functional dependency", "functional dependency"),
            (r"normalization|normalisation", "normalization"),
            (r"\b1NF\b", "1NF"),
            (r"\b2NF\b", "2NF"),
            (r"\b3NF\b", "3NF"),
            (r"primary key", "primary key"),
            (r"foreign key", "foreign key"),
            (r"transitive dependency", "transitive dependency"),
        ]
        matches = []
        for pattern, label in patterns:
            for match in re.finditer(pattern, input_text, flags=re.IGNORECASE):
                matches.append((match.start(), match.end(), label))
        if matches:
            # Latest mention wins; for ties, prefer the longer/more specific phrase.
            matches.sort(key=lambda item: (item[0], item[1] - item[0]))
            concept = matches[-1][2]

    focus = html.escape(concept) if concept else topic_safe

    if emotion == "Confused":
        if concept:
            items = [
                (f"Understand {focus} in simple words",
                 f"Start with a short definition of {focus}, then explain what problem it solves. Your question was: {input_safe}"),
                (f"Work through one small {focus} example",
                 "Use a tiny table and identify each step. Explain why the step is needed before moving on."),
                (f"Check your understanding of {focus}",
                 "Answer one short question about this concept without looking at the solution. If you get stuck, review only that step."),
            ]
        else:
            items = [
                (f"Review the core idea in {topic_safe}", f"Start with the definition and the one prerequisite concept most relevant to your question: {input_safe}" if input_text else f"Write down what you understand about {topic_safe} and the exact step that is unclear."),
                (f"Work through one guided {topic_safe} example", "Follow the example one step at a time, and explain why each step is needed before moving on."),
                (f"Check understanding of {topic_safe}", "Answer one short practice question without looking at the solution. If you get stuck, revisit only that step."),
            ]
    elif emotion == "Frustrated":
        items = [
            (f"Reduce {topic_safe} to one small goal", "Choose the single part causing the most difficulty instead of trying to revise the whole topic at once."),
            (f"Study a worked example for {topic_safe}", "Compare each step with the expected result, then retry a similar question with the solution hidden."),
            ("Reset and try a shorter practice task", "Take a brief pause if needed, then attempt one easier question and build up gradually."),
        ]
    elif emotion == "Bored":
        items = [
            (f"Apply {topic_safe} to a practical problem", "Find a real-world use case or a small coding/problem-solving task that uses this concept."),
            (f"Try an interactive challenge on {topic_safe}", "Set a 10-minute target and solve one question before checking the explanation."),
            ("Increase the challenge gradually", "If the basics feel easy, attempt a question with an extra condition or edge case."),
        ]
    elif emotion == "Curious":
        items = [
            (f"Explore a related concept in {topic_safe}", "Identify one concept that builds directly on what you just studied and learn how the two connect."),
            (f"Investigate a deeper {topic_safe} question", "Ask why the method works, when it should be used, and what its limitations are."),
            (f"Apply {topic_safe} in a mini-task", "Use the concept in a small example or practical problem, then explain your approach in your own words."),
        ]
    else:  # Confident or an unrecognized label
        items = [
            (f"Attempt a harder {topic_safe} question", "Solve it independently before checking the answer or hints."),
            (f"Test edge cases in {topic_safe}", "Try an unusual input or boundary condition and explain how the result changes."),
            (f"Teach back the key idea in {topic_safe}", "Summarize the concept in 2–3 sentences, then solve one question without notes."),
        ]
    return items


# ============================================================
# SESSION STATE
# ============================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "current_topic" not in st.session_state:
    st.session_state.current_topic = ""

if "latest_analysis" not in st.session_state:
    st.session_state.latest_analysis = None


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="section-kicker">PERSONALIZED STUDY SPACE</div>'
    '<div class="main-title">🧠 Emotion-Aware Learning</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'A learning companion that adapts explanations and practice to your learning needs.'
    '</div>',
    unsafe_allow_html=True,
)


tab1, tab2 = st.tabs(
    ["🎓 Learning Assistant", "📊 Progress Dashboard"]
)


# ============================================================
# TAB 1: LEARNING ASSISTANT
# ============================================================

with tab1:
    st.subheader("💬 Learning Assistant")
    st.caption("Ask a question, explore an idea, or request a simpler explanation.")

    header_left, header_right = st.columns([5, 1])

    with header_left:
        st.write(
            "Your tutor keeps the conversation in context and adjusts its guidance "
            "using the prototype's estimated emotion."
        )

    with header_right:
        if st.button("🗑️ New Chat", width="stretch"):
            st.session_state.chat_history = []
            st.session_state.current_topic = ""
            st.session_state.latest_analysis = None
            st.rerun()

    # Display conversation with styled user bubbles and Markdown assistant replies.
    for message in st.session_state.chat_history:
        role = message.get("role", "assistant")
        content = str(message.get("text", ""))

        if role == "user":
            safe_content = html.escape(content).replace("\\n", "<br>")
            st.markdown(
                f'<div class="chat-user">'
                f'<b>👤 You</b><br>{safe_content}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown('<div class="chat-ai"><b>🤖 Gemini</b></div>', unsafe_allow_html=True)
            st.markdown(content)

    st.divider()

    with st.form("learning_question_form", clear_on_submit=True):
        text = st.text_area(
            "Your study question or difficulty",
            placeholder=(
                "Example: I understand 1NF, but I am confused "
                "about 2NF. Can you explain it?"
            ),
            height=120,
        )

        topic = st.text_input(
            "Topic ",
            value=st.session_state.current_topic,
            placeholder="e.g. DBMS, Python, Machine Learning",
        )

        submitted = st.form_submit_button(
            "Analyze & Personalize",
            type="primary",
            width="stretch",
        )

    if submitted:
        if not text.strip():
            st.warning("Please enter a study-related question.")
        else:
            selected_topic = (
                topic.strip()
                or st.session_state.current_topic
                or "Not specified"
            )

            # Keep the topic available for follow-up questions.
            st.session_state.current_topic = selected_topic

            # 1. Detect emotion using the Rule-based + BiLSTM + DistilBERT ensemble.
            result = analyze_ensemble(text, analyze_emotion)

            emotion = result["primary_emotion"]
            confidence = result["confidence"]
            scores = result["scores"]

            # 2. Choose adaptive learning support.
            action = get_adaptive_action(emotion)

            # 3. Pass PREVIOUS messages to Gemini.
            # The current message is added only after generation.
            with st.spinner("Preparing personalized guidance..."):
                guidance = generate_guidance(
                    student_text=text,
                    topic=selected_topic,
                    emotion=emotion,
                    confidence=confidence,
                    adaptive_action=action,
                    chat_history=st.session_state.chat_history,
                )

            # 4. Save the current exchange to session memory.
            st.session_state.chat_history.append(
                {
                    "role": "user",
                    "text": text,
                }
            )

            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "text": guidance,
                }
            )

            # Keep session history bounded.
            st.session_state.chat_history = (
                st.session_state.chat_history[-20:]
            )

            st.session_state.latest_analysis = {
                "emotion": emotion,
                "confidence": confidence,
                "action": action,
                "scores": scores,
                "topic": selected_topic,
                "model": result.get("model", "Ensemble"),
                "models_used": result.get("models_used", []),
                "model_errors": result.get("model_errors", []),
            }

            # 5. Log this interaction.
            save_interaction(
                {
                    "timestamp": pd.Timestamp.now().isoformat(
                        timespec="seconds"
                    ),
                    "topic": selected_topic,
                    "input": text.replace("\n", " "),
                    "emotion": emotion,
                    "confidence": round(float(confidence), 3),
                    "adaptive_action": action["short"],
                    "gemini_response": guidance.replace("\n", " "),
                }
            )

            # Rerun to display the latest exchange consistently.
            st.rerun()

    # Show the latest emotion analysis after submission.
    analysis = st.session_state.latest_analysis

    if analysis:
        st.divider()
        st.subheader("🧠 Latest Emotion Analysis")

        c1, c2, c3 = st.columns(3)

        c1.metric("Detected Emotion", analysis["emotion"])
        c2.metric("Confidence", f'{analysis["confidence"]:.0%}')
        c3.metric("Adaptive Action", analysis["action"]["short"])

        models_used = analysis.get("models_used", [])
        if models_used:
            st.caption("Detection method: " + " + ".join(models_used))

        model_errors = analysis.get("model_errors", [])
        if model_errors:
            st.warning(
                "One or more models could not run; the ensemble used the "
                "available predictions. Details: " + "; ".join(map(str, model_errors))
            )

        left, right = st.columns(2)

        with left:
            st.markdown("#### Emotion Scores")

            score_df = pd.DataFrame(
                {
                    "Emotion": list(analysis["scores"].keys()),
                    "Score": list(analysis["scores"].values()),
                }
            ).sort_values("Score", ascending=False)

            st.bar_chart(score_df.set_index("Emotion"))

            st.caption(
                "The current prototype uses the configured demo "
                "emotion layer. These scores are estimates, not "
                "medical assessments."
            )

        with right:
            st.markdown("#### Recommended Learning Support")
            st.info(analysis["action"]["detail"])

            st.markdown("#### Latest Gemini Guidance")
            # Render as Markdown, not raw HTML.
            st.markdown(
                st.session_state.chat_history[-1]["text"]
                if st.session_state.chat_history
                and st.session_state.chat_history[-1]["role"] == "assistant"
                else "No guidance available."
            )


# ============================================================
# TAB 2: PROGRESS DASHBOARD
# ============================================================

with tab2:
    st.subheader("📊 Learner Progress Dashboard")
    st.caption("A summary of your recorded study interactions and suggested next steps.")

    df = load_interactions()

    if df.empty:
        st.info(
            "No interactions recorded yet. Start with the "
            "Learning Assistant to build your progress history."
        )

    else:
        overview_tab, recommendations_tab = st.tabs([
            "📈 Progress Overview",
            "💡 Personalized Recommendations",
        ])

        with overview_tab:
            # Summary metrics
            valid_emotions = df["emotion"].dropna()
            valid_topics = df["topic"].dropna()
            most_frequent_emotion = (
                valid_emotions.mode().iloc[0]
                if not valid_emotions.empty
                else "N/A"
            )
            average_confidence = df["confidence"].mean()

            a, b, c, d = st.columns(4)
            a.metric("Interactions", len(df))
            b.metric("Topics Studied", valid_topics.nunique())
            c.metric(
                "Average Detection Confidence",
                f"{average_confidence:.0%}"
                if pd.notna(average_confidence)
                else "N/A",
            )
            d.metric("Most Frequent Emotion", most_frequent_emotion)

            st.divider()
            st.markdown("### 📈 Emotion Distribution")
            emotion_counts = valid_emotions.value_counts()
            if not emotion_counts.empty:
                st.bar_chart(emotion_counts)

            st.markdown("### 📚 Topics Studied")
            topic_counts = (
                df["topic"].dropna().astype(str).str.strip()
            )
            topic_counts = topic_counts[topic_counts.ne("")].value_counts()
            if not topic_counts.empty:
                st.bar_chart(topic_counts)

            st.markdown("### 📝 Interaction History")
            history_columns = [
                "timestamp", "topic", "input", "emotion",
                "confidence", "adaptive_action", "gemini_response",
            ]
            available_columns = [
                column for column in history_columns if column in df.columns
            ]
            history_view = df[available_columns].iloc[::-1].copy()
            if "input" in history_view.columns:
                history_view["input"] = (
                    history_view["input"].fillna("").astype(str).str.slice(0, 140)
                )
            if "gemini_response" in history_view.columns:
                history_view["gemini_response"] = (
                    history_view["gemini_response"].fillna("").astype(str).str.slice(0, 220)
                )
            st.dataframe(
                history_view,
                width="stretch",
                hide_index=True,
            )

        with recommendations_tab:
            st.markdown("### 💡 Your Next Learning Steps")
            recommendation_emotion = get_recommendation_emotion(df)
            latest_topic = get_topic_recommendation(df)

            st.markdown(f"**Current learning focus:** {html.escape(latest_topic)}")
            if recommendation_emotion:
                st.markdown(
                    "**Recent learning pattern:** "
                    f"{html.escape(recommendation_emotion)}"
                )
                st.caption(
                    "Based on the most common detected emotion in your "
                    "last three recorded interactions. Use this as a guide, "
                    "not a definitive assessment of how you feel."
                )

                latest_input = ""
                if "input" in df.columns:
                    nonblank_inputs = df["input"].dropna().astype(str).str.strip()
                    nonblank_inputs = nonblank_inputs[nonblank_inputs.ne("")]
                    if not nonblank_inputs.empty:
                        latest_input = nonblank_inputs.iloc[-1]

                suggestions = build_topic_recommendations(
                    latest_topic, recommendation_emotion, latest_input
                )
                for index, (heading, detail) in enumerate(suggestions, start=1):
                    st.markdown(
                        f'<div class="recommendation">'
                        f'<b>{index}. {heading}</b><br>'
                        f'<span>{detail}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info(
                    "Your personalized recommendations will appear after "
                    "you submit a question in the Learning Assistant."
                )

            st.markdown("### 🔄 Recommended learning cycle")
            st.caption("Review the concept → Try a practice task → Check your understanding → Ask for another explanation if needed.")
