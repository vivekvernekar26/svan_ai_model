from transformers import pipeline

# ─────────────────────────────────────────────
# THREAT & REVENGE KEYWORD LEXICON
# ─────────────────────────────────────────────
THREAT_KEYWORDS = [
    "kill", "hurt", "harm", "attack", "destroy", "murder", "shoot",
    "stab", "bomb", "blow up", "end you", "finish you", "make you pay",
    "you'll regret", "watch out", "you're dead", "come after you",
    "I will find you", "you won't survive", "suffer", "punish"
]

REVENGE_KEYWORDS = [
    "revenge", "payback", "get back at", "I'll get you", "karma",
    "settle the score", "you owe me", "you'll see", "remember this",
    "I won't forget", "you'll pay for this", "mark my words",
    "sweet revenge", "they will pay", "I'll make sure"
]

COLORS = {
    "RED":    "\033[91m",
    "YELLOW": "\033[93m",
    "GREEN":  "\033[92m",
    "RESET":  "\033[0m"
}

def check_keywords(text, keyword_list):
    text_lower = text.lower()
    return [kw for kw in keyword_list if kw.lower() in text_lower]

def analyze_threat_revenge(transcript):
    print("\n" + "═" * 55)
    print("   🚨 THREAT & REVENGE BEHAVIOR DETECTION SYSTEM 🚨")
    print("═" * 55)
    print(f"Transcript: \"{transcript[:90]}...\"" if len(transcript) > 90 else f"Transcript: \"{transcript}\"")
    print()

    # ── 1. Keyword Matching ──────────────────────────────────
    threat_hits  = check_keywords(transcript, THREAT_KEYWORDS)
    revenge_hits = check_keywords(transcript, REVENGE_KEYWORDS)

    print("--- 🔍 Keyword Pattern Scan ---")
    if threat_hits:
        print(f"{COLORS['RED']}  ⚠ Threat Keywords Found: {threat_hits}{COLORS['RESET']}")
    else:
        print(f"{COLORS['GREEN']}  ✔ No Direct Threat Keywords Detected{COLORS['RESET']}")

    if revenge_hits:
        print(f"{COLORS['RED']}  ⚠ Revenge Keywords Found: {revenge_hits}{COLORS['RESET']}")
    else:
        print(f"{COLORS['GREEN']}  ✔ No Revenge Keywords Detected{COLORS['RESET']}")

    # ── 2. NLP Zero-Shot Classification ─────────────────────
    print("\n--- 🧠 NLP Intent Classification ---")
    print("Loading intent classifier...")
    classifier = pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli"
    )
    # Full label set including positive emotions to prevent false positives
    candidate_labels = [
        "threat", "revenge", "anger",
        "happiness", "joy", "pride",
        "sadness", "emotional distress",
        "normal conversation"
    ]
    result = classifier(transcript, candidate_labels)

    POSITIVE_LABELS = {"happiness", "joy", "pride", "normal conversation"}
    NEGATIVE_LABELS = {"threat", "revenge", "anger", "sadness", "emotional distress"}

    print("Intent Probability Scores:")
    for label, score in zip(result["labels"], result["scores"]):
        bar = "█" * int(score * 30)
        if label in {"threat", "revenge"} and score > 0.25:
            color = COLORS["RED"]
        elif label in {"happiness", "joy", "pride"} and score > 0.15:
            color = COLORS["GREEN"]
        elif label in {"sadness", "emotional distress", "anger"}:
            color = COLORS["YELLOW"]
        else:
            color = COLORS["RESET"]
        print(f"  {color}{label:25s} {bar} {score:.2%}{COLORS['RESET']}")

    top_intent = result["labels"][0]
    top_score  = result["scores"][0]

    # ── 3. Final Behavior Verdict ────────────────────────────
    print("\n--- ⚖️  Final Behavior Verdict ---")

    keyword_threat  = len(threat_hits) > 0
    keyword_revenge = len(revenge_hits) > 0

    # NLP flags independently — high confidence alone is enough (no keyword required)
    nlp_threat  = top_intent in {"threat", "anger"} and top_score > 0.50
    nlp_revenge = top_intent == "revenge" and top_score > 0.50

    is_positive = top_intent in POSITIVE_LABELS

    # Combine signals: either NLP confidence OR keyword evidence independently triggers a flag
    is_threat  = nlp_threat  or keyword_threat
    is_revenge = nlp_revenge or keyword_revenge

    if is_positive and not keyword_threat and not keyword_revenge and not nlp_threat and not nlp_revenge:
        print(f"{COLORS['GREEN']}🟢 SAFE — Positive emotional state detected: {top_intent.upper()} ({top_score:.0%}){COLORS['RESET']}")
    elif is_threat and is_revenge:
        print(f"{COLORS['RED']}🚨 DANGER: BOTH THREAT AND REVENGE INTENT DETECTED{COLORS['RESET']}")
        print(f"{COLORS['RED']}   Action Required: Escalate to human supervisor immediately!{COLORS['RESET']}")
    elif is_threat:
        source = []
        if nlp_threat:  source.append(f"NLP {top_score:.0%} confidence")
        if keyword_threat: source.append(f"keywords {threat_hits}")
        print(f"{COLORS['RED']}🔴 THREAT DETECTED — {' + '.join(source)}{COLORS['RESET']}")
        print(f"{COLORS['RED']}   Action: Flag for immediate review{COLORS['RESET']}")
    elif is_revenge:
        source = []
        if nlp_revenge:   source.append(f"NLP {top_score:.0%} confidence")
        if keyword_revenge: source.append(f"keywords {revenge_hits}")
        print(f"{COLORS['YELLOW']}🟡 REVENGE INTENT DETECTED — {' + '.join(source)}{COLORS['RESET']}")
        print(f"{COLORS['YELLOW']}   Action: Monitor this conversation closely{COLORS['RESET']}")
    else:
        label_type = "emotional distress" if top_intent in {"sadness", "emotional distress"} else top_intent
        print(f"{COLORS['GREEN']}🟢 SAFE — No threat or revenge intent detected{COLORS['RESET']}")
        print(f"   Dominant emotional state: {label_type.upper()} ({top_score:.0%} confidence)")

    print("═" * 55)


# ─────────────────────────────────────────────
# INTERACTIVE MODE — User Input
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "═" * 55)
    print("   🚨 THREAT & REVENGE BEHAVIOR DETECTION SYSTEM 🚨")
    print("═" * 55)
    print("Type a sentence to analyze. Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            user_input = input("Enter sentence: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nExiting. Stay safe! 👋")
            break

        if not user_input:
            print("⚠ Please enter a non-empty sentence.\n")
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("\nExiting. Stay safe! 👋")
            break

        analyze_threat_revenge(user_input)
        print()
