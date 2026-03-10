"""
chatbot.py — NLTKChatbot class: ties preprocessing, analysis, and conversation together
"""

from analysis import (
    load_intents,
    match_intent,
    pick_response,
    analyze_sentiment,
    summarize_pos,
    extract_keywords,
    is_exit,
)
from preprocessing import get_pos_tags, full_pipeline


class NLTKChatbot:
    """
    A pattern-matching chatbot powered by NLTK.

    Features:
      • Regex + Jaccard-similarity intent matching
      • VADER sentiment detection on user input
      • POS tagging analysis mode
      • Keyword extraction mode
      • Lemmatization for flexible matching
    """

    def __init__(self):
        self.intents   = load_intents()
        self.should_exit = False
        self._mode     = "chat"          # modes: chat | pos | sentiment | keywords
        self._history: list[dict] = []   # conversation log

    # ── Public interface ──────────────────────────────────────────────────────

    def respond(self, user_input: str) -> str:
        """
        Process user input and return the chatbot's response.
        """
        self._history.append({"role": "user", "text": user_input})

        # Special commands
        command_response = self._handle_commands(user_input)
        if command_response:
            self._log("bot", command_response)
            return command_response

        # Check for exit intent
        if is_exit(user_input):
            self.should_exit = True
            response = "Goodbye! It was great chatting with you. Have a wonderful day! 👋"
            self._log("bot", response)
            return response

        # Dispatch to active mode
        if self._mode == "pos":
            response = self._pos_mode(user_input)
        elif self._mode == "sentiment":
            response = self._sentiment_mode(user_input)
        elif self._mode == "keywords":
            response = self._keyword_mode(user_input)
        else:
            response = self._chat_mode(user_input)

        self._log("bot", response)
        return response

    # ── Mode handlers ─────────────────────────────────────────────────────────

    def _chat_mode(self, user_input: str) -> str:
        """Normal conversational mode with enriched responses."""
        intent   = match_intent(user_input, self.intents)
        response = pick_response(intent)

        # Enrich: add sentiment note if the input has strong sentiment
        sentiment = analyze_sentiment(user_input)
        if abs(sentiment["compound"]) >= 0.4:
            response += f"\n  [I noticed your message has a {sentiment['label']} tone.]"

        return response

    def _pos_mode(self, user_input: str) -> str:
        """Show POS tags for each word in the input."""
        tagged = get_pos_tags(user_input)
        lines  = ["POS Tags for your input:"]
        for word, tag in tagged:
            lines.append(f"  {word:20s} → {tag}")
        lines.append("\nType 'mode chat' to return to conversation mode.")
        return "\n".join(lines)

    def _sentiment_mode(self, user_input: str) -> str:
        """Show detailed VADER sentiment scores."""
        scores = analyze_sentiment(user_input)
        return (
            f"VADER Sentiment Analysis:\n"
            f"  Positive  : {scores['pos']:.3f}\n"
            f"  Neutral   : {scores['neu']:.3f}\n"
            f"  Negative  : {scores['neg']:.3f}\n"
            f"  Compound  : {scores['compound']:.3f}\n"
            f"  Label     : {scores['label']}\n"
            f"\nType 'mode chat' to return to conversation mode."
        )

    def _keyword_mode(self, user_input: str) -> str:
        """Extract and display top keywords from the input."""
        keywords = extract_keywords(user_input, top_n=5)
        lemmas   = full_pipeline(user_input)
        return (
            f"Keyword Extraction:\n"
            f"  Preprocessed tokens : {lemmas}\n"
            f"  Top keywords        : {keywords}\n"
            f"\nType 'mode chat' to return to conversation mode."
        )

    # ── Command handling ──────────────────────────────────────────────────────

    def _handle_commands(self, text: str) -> str | None:
        """
        Handle special mode-switch and diagnostic commands.
        Returns a response string, or None if not a command.
        """
        lowered = text.lower().strip()

        if lowered in ("help", "commands"):
            return (
                "Available commands:\n"
                "  mode pos       — Switch to POS tagging mode\n"
                "  mode sentiment — Switch to sentiment analysis mode\n"
                "  mode keywords  — Switch to keyword extraction mode\n"
                "  mode chat      — Return to normal chat mode\n"
                "  history        — Show conversation history\n"
                "  help           — Show this message\n"
                "  quit / bye     — Exit the chatbot"
            )

        if lowered.startswith("mode "):
            mode_arg = lowered.split("mode ", 1)[1].strip()
            return self._switch_mode(mode_arg)

        if lowered == "history":
            return self._show_history()

        return None

    def _switch_mode(self, mode: str) -> str:
        valid = {"chat", "pos", "sentiment", "keywords"}
        if mode not in valid:
            return f"Unknown mode '{mode}'. Valid modes: {', '.join(valid)}."
        self._mode = mode
        descriptions = {
            "chat"      : "Normal conversation mode.",
            "pos"       : "POS Tagging mode — I'll tag every word you type.",
            "sentiment" : "Sentiment Analysis mode — I'll score the sentiment of each message.",
            "keywords"  : "Keyword Extraction mode — I'll extract key lemmatized terms.",
        }
        return f"Switched to {mode.upper()} mode. {descriptions[mode]}"

    def _show_history(self) -> str:
        if not self._history:
            return "No conversation history yet."
        lines = ["Conversation History:"]
        for i, entry in enumerate(self._history[-10:], 1):  # last 10 turns
            role = "You    " if entry["role"] == "user" else "Chatbot"
            lines.append(f"  {i:2d}. {role}: {entry['text'][:80]}")
        return "\n".join(lines)

    def _log(self, role: str, text: str):
        self._history.append({"role": role, "text": text})
