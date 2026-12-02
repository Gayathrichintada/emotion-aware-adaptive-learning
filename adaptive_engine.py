ACTIONS = {
    "Confused": {
        "short": "Simplify",
        "detail": "Use a simpler explanation, a small example, step-by-step breakdown, and an easy practice question.",
    },
    "Frustrated": {
        "short": "Break Down",
        "detail": "Reduce cognitive load: explain one step at a time, use a manageable example, and provide encouraging guidance.",
    },
    "Curious": {
        "short": "Explore",
        "detail": "Provide related concepts, additional examples, and a deeper exploration question.",
    },
    "Confident": {
        "short": "Challenge",
        "detail": "Increase difficulty with advanced questions, edge cases, and deeper concepts.",
    },
    "Bored": {
        "short": "Engage",
        "detail": "Switch to an interactive activity, short challenge, quiz-style question, or practical example.",
    },
}

def get_adaptive_action(emotion):
    return ACTIONS.get(emotion, ACTIONS["Curious"])
