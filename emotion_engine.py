import re

EMOTIONS = ["Confused", "Frustrated", "Curious", "Confident", "Bored"]

KEYWORDS = {
    "Confused": [
        "confused", "don't understand", "dont understand", "not understand",
        "unclear", "stuck", "what does this mean", "how does this work",
        "can't understand", "cannot understand", "difficult to understand",
    ],
    "Frustrated": [
        "frustrated", "frustrating", "annoyed", "angry", "fed up",
        "trying again", "again and again", "still can't", "still cannot",
        "struggling", "giving up",
    ],
    "Curious": [
        "curious", "want to know", "want to learn", "interested",
        "tell me more", "explore", "why does", "how can i",
        "what if", "learn more",
    ],
    "Confident": [
        "confident", "understand", "i know", "easy", "comfortable",
        "ready", "mastered", "good at", "i can solve", "i understand",
    ],
    "Bored": [
        "bored", "boring", "not interesting", "dull", "sleepy",
        "tired of", "not engaging", "same thing again",
    ],
}

def analyze_emotion(text: str):
    t = text.lower()
    scores = {e: 0.05 for e in EMOTIONS}

    for emotion, words in KEYWORDS.items():
        for phrase in words:
            if phrase in t:
                scores[emotion] += 1.0

    # Context signals
    if re.search(r"\b(exam|test|deadline)\b", t):
        scores["Frustrated"] += 0.15
    if "?" in text:
        scores["Curious"] += 0.20

    total = sum(scores.values())
    normalized = {k: v / total for k, v in scores.items()}

    primary = max(normalized, key=normalized.get)

    # Keep the demo decisive when no keyword matches.
    if max(normalized.values()) < 0.30:
        primary = "Curious"
        normalized["Curious"] += 0.25
        total2 = sum(normalized.values())
        normalized = {k: v / total2 for k, v in normalized.items()}

    return {
        "primary_emotion": primary,
        "confidence": normalized[primary],
        "scores": normalized,
    }
