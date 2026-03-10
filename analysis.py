"""
analysis.py — Intent matching and response selection logic using NLTK
"""

import json
import random
import re
from pathlib import Path

from nltk.sentiment import SentimentIntensityAnalyzer
from nltk import FreqDist

from preprocessing import full_pipeline, get_pos_tags, tokenize_words


# ── Load intents ──────────────────────────────────────────────────────────────

_INTENTS_PATH = Path(__file__).parent / "data" / "intents.json"


def load_intents(path: Path = _INTENTS_PATH) -> list[dict]:
    """Load intent patterns and responses from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["intents"]


# ── Similarity helpers ────────────────────────────────────────────────────────

def _jaccard_similarity(set_a: set, set_b: set) -> float:
    """Compute Jaccard similarity between two token sets."""
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def _edit_distance(s1: str, s2: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
    if len(s1) < len(s2):
        return _edit_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1,
                            prev[j] + (0 if c1 == c2 else 1)))
        prev = curr
    return prev[-1]


def _fuzzy_word_match(word: str, vocab: set, max_dist: int = 1) -> bool:
    """Return True if word is within max_dist edits of any word in vocab."""
    for v in vocab:
        if abs(len(word) - len(v)) <= max_dist:
            if _edit_distance(word, v) <= max_dist:
                return True
    return False


# ── Intent matching ───────────────────────────────────────────────────────────

def match_intent(user_input: str, intents: list[dict]) -> dict:
    """
    Find the best-matching intent for the user input using a 4-pass approach:
      1. Direct regex match on full patterns.
      2. Keyword containment on raw + lemmatized tokens.
      3. Fuzzy word matching (handles typos).
      4. Jaccard similarity fallback.
    """
    lowered = user_input.lower().strip()
    user_raw = set(re.findall(r'\b\w+\b', lowered))
    user_lemmas = set(full_pipeline(user_input))
    combined = user_raw | user_lemmas

    # Pass 1: Direct regex match on full pattern phrase
    for intent in intents:
        if intent["tag"] == "fallback":
            continue
        for pattern in intent["patterns"]:
            if re.search(r'\b' + re.escape(pattern) + r'\b', lowered):
                return intent

    # Pass 2: Keyword containment
    for intent in intents:
        if intent["tag"] == "fallback":
            continue
        for pattern in intent["patterns"]:
            pattern_words = set(re.findall(r'\b\w+\b', pattern.lower()))
            # Single keyword: match directly in raw tokens
            if len(pattern_words) == 1 and pattern_words & user_raw:
                return intent
            # Multi-word: all lemmatized pattern words in combined user tokens
            pattern_lemmas = set(full_pipeline(pattern))
            if pattern_lemmas and pattern_lemmas.issubset(combined):
                return intent

    # Pass 3: Fuzzy matching — handles typos (e.g. "helo" → "hello")
    for intent in intents:
        if intent["tag"] == "fallback":
            continue
        for pattern in intent["patterns"]:
            pattern_words = set(re.findall(r'\b\w+\b', pattern.lower()))
            if not pattern_words:
                continue
            # For each word in user input, check fuzzy match against pattern words
            matches = sum(
                1 for w in user_raw
                if len(w) > 3 and _fuzzy_word_match(w, pattern_words)
            )
            if matches > 0 and matches >= len(pattern_words) * 0.5:
                return intent

    # Pass 4: Jaccard similarity on lemmatized tokens
    best_intent = None
    best_score = 0.0

    for intent in intents:
        if intent["tag"] == "fallback":
            continue
        for pattern in intent["patterns"]:
            pattern_lemmas = set(full_pipeline(pattern))
            if not pattern_lemmas:
                continue
            score = _jaccard_similarity(user_lemmas, pattern_lemmas)
            if score > best_score:
                best_score = score
                best_intent = intent

    if best_score >= 0.15 and best_intent:
        return best_intent

    return next(i for i in intents if i["tag"] == "fallback")


def pick_response(intent: dict) -> str:
    """Randomly select a response from the matched intent."""
    return random.choice(intent["responses"])


# ── Sentiment enrichment ──────────────────────────────────────────────────────

_sia = SentimentIntensityAnalyzer()


def analyze_sentiment(text: str) -> dict:
    """Return VADER sentiment scores and a label for the text."""
    scores = _sia.polarity_scores(text)
    compound = scores["compound"]
    if compound >= 0.05:
        label = "positive 😊"
    elif compound <= -0.05:
        label = "negative 😞"
    else:
        label = "neutral 😐"
    scores["label"] = label
    return scores


# ── POS summary ───────────────────────────────────────────────────────────────

def summarize_pos(text: str) -> str:
    """Return a short POS composition summary of the input text."""
    tagged = get_pos_tags(text)
    tags = [tag for _, tag in tagged]
    fdist = FreqDist(tags)
    lines = ["POS breakdown of your message:"]
    for tag, count in fdist.most_common():
        lines.append(f"  {tag}: {count}")
    return "\n".join(lines)


# ── Keyword extraction ────────────────────────────────────────────────────────

def extract_keywords(text: str, top_n: int = 5) -> list[str]:
    """Extract the most meaningful keywords using lemmatization + FreqDist."""
    tokens = full_pipeline(text)
    fdist = FreqDist(tokens)
    return [word for word, _ in fdist.most_common(top_n)]


# ── Exit detection ────────────────────────────────────────────────────────────

_EXIT_WORDS = {"bye", "goodbye", "exit", "quit", "farewell", "cya", "later",
               "see ya", "gotta go", "adios", "ttyl"}


def is_exit(text: str) -> bool:
    """Return True if the user wants to end the conversation."""
    tokens = set(tokenize_words(text.lower()))
    return bool(tokens & _EXIT_WORDS)
