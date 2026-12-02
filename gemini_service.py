
import os
import re
import time

from dotenv import load_dotenv

# Load API key from the .env file
load_dotenv()


def clean_markdown_response(text):
    """Remove unnecessary escaping from common Markdown markers."""
    if not text:
        return text

    # Gemini sometimes returns escaped Markdown such as \\*\\*bold\\*\\*
    # or \\| table cells. Only unescape common Markdown punctuation.
    return re.sub(r"\\\\([\\\\`*_{}\\[\\]()#+.!|>\-])", r"\\1", text)


def generate_guidance(
    student_text,
    topic,
    emotion,
    confidence,
    adaptive_action,
    chat_history=None,
):
    """
    Generate emotion-aware learning guidance with Gemini.
    Previous conversation messages provide context for follow-up questions.
    """

    api_key = (
        os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
    )

    # Local fallback when the API key is unavailable
    if not api_key:
        return (
            "Gemini API key is not configured yet.\n\n"
            "**Demo guidance:** Start with the "
            f"**{adaptive_action['short'].lower()}** strategy. "
            f"{adaptive_action['detail']}"
        )

    try:
        from google import genai

        client = genai.Client(api_key=api_key)

        # Include recent conversation context
        history_text = ""

        if chat_history:
            history_lines = []

            for message in chat_history[-8:]:
                role = (
                    "Student"
                    if message.get("role") == "user"
                    else "Assistant"
                )
                history_lines.append(
                    f"{role}: {message.get('text', '')}"
                )

            history_text = "\n".join(history_lines)

        if not history_text:
            history_text = "This is the start of the conversation."

        prompt = f"""
You are an educational AI assistant inside an
Emotion-Aware Adaptive Learning Platform.

Your goal is to help students understand academic concepts
through clear explanations and personalized learning support.

PREVIOUS CONVERSATION:
{history_text}

Use this conversation to understand follow-up questions.
Remember the topic and concepts already discussed.
Answer the student's latest question directly.
Do not repeat the entire previous explanation unless requested.

CURRENT STUDENT MESSAGE:
{student_text}

CURRENT TOPIC:
{topic}

DETECTED EMOTION:
{emotion}

EMOTION DETECTION CONFIDENCE:
{confidence:.0%}

ADAPTIVE LEARNING ACTION:
{adaptive_action['short']} — {adaptive_action['detail']}

INSTRUCTIONS:
1. Adapt the difficulty, tone, and structure to the detected
   emotion and the adaptive learning action.
2. If the student is confused, explain simply and step by step.
3. If frustrated, reduce cognitive load and be encouraging.
4. If bored, use engaging examples and practical applications.
5. If curious, explore related ideas and deeper concepts.
6. If confident, introduce challenging questions or advanced ideas.
7. Answer follow-up questions in the context of the conversation.
8. Include a short explanation, a relevant example, and a practice
   question when appropriate. For simple follow-ups, answer directly.
9. Keep the response clear, accurate, and student-friendly.
10. Do not diagnose mental health conditions or claim that emotion
    detection is medically accurate.
11. Use standard Markdown syntax without unnecessary backslashes
    before markers such as **, |, and ---.
"""

        # Retry transient Gemini failures up to three times
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model="gemini-2.5-flash-lite",
                    contents=prompt,
                )

                if response.text:
                    return clean_markdown_response(response.text)

                if attempt < 2:
                    time.sleep(2)

            except Exception as error:
                if attempt < 2:
                    time.sleep(2)
                    continue

                return (
                    "Gemini connection failed, so the application "
                    "is using its local fallback.\n\n"
                    f"**Reason:** `{type(error).__name__}`\n\n"
                    f"**Adaptive guidance:** "
                    f"{adaptive_action['detail']}"
                )

        return (
            "Gemini returned no text.\n\n"
            f"**Adaptive guidance:** {adaptive_action['detail']}"
        )

    except Exception as error:
        return (
            "Gemini connection failed, so the application "
            "is using its local fallback.\n\n"
            f"**Reason:** `{type(error).__name__}`\n\n"
            f"**Adaptive guidance:** {adaptive_action['detail']}"
        )