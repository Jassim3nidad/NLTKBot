"""
api.py — Flask REST API server for NLTKBot
Run with: python api.py
Endpoints:
  POST /api/chat        — Send a message, get a response
  POST /api/pos         — POS tag any text
  POST /api/sentiment   — VADER sentiment analysis
  POST /api/keywords    — Keyword extraction
  POST /api/mode        — Switch chatbot mode
  GET  /api/history     — Get conversation history
  POST /api/reset       — Reset the session
  GET  /api/health      — Health check
"""

import nltk
import sys

# Download required NLTK data
print("Downloading NLTK resources...")
for pkg in ['punkt', 'punkt_tab', 'stopwords', 'wordnet',
            'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng',
            'maxent_ne_chunker', 'maxent_ne_chunker_tab',
            'words', 'vader_lexicon']:
    nltk.download(pkg, quiet=True)
print("NLTK ready.\n")

from flask import Flask, request, jsonify, Response
from chatbot import NLTKChatbot
from analysis import analyze_sentiment, extract_keywords
from preprocessing import get_pos_tags, full_pipeline

app = Flask(__name__)

# Single shared bot instance (one session per server run)
bot = NLTKChatbot()


# ── CORS helper ───────────────────────────────────────────────────────────────

def _cors(response: Response) -> Response:
    response.headers["Access-Control-Allow-Origin"]  = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


@app.after_request
def after_request(response):
    return _cors(response)


@app.before_request
def handle_options():
    if request.method == "OPTIONS":
        return _cors(jsonify({}))


# ── Helpers ───────────────────────────────────────────────────────────────────

def bad(msg: str, code: int = 400):
    return jsonify({"error": msg}), code


def ok(data: dict):
    return jsonify({"ok": True, **data})


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    return ok({"status": "running", "mode": bot._mode, "nltk": "ready"})


@app.post("/api/chat")
def chat():
    body = request.get_json(silent=True) or {}
    text = (body.get("message") or "").strip()
    if not text:
        return bad("'message' field is required")

    response = bot.respond(text)
    sentiment = analyze_sentiment(text)

    return ok({
        "response": response,
        "mode":     bot._mode,
        "exited":   bot.should_exit,
        "sentiment": {
            "pos":      round(sentiment["pos"],      3),
            "neg":      round(sentiment["neg"],      3),
            "neu":      round(sentiment["neu"],      3),
            "compound": round(sentiment["compound"], 3),
            "label":    sentiment["label"],
        }
    })


@app.post("/api/pos")
def pos_tag_endpoint():
    body = request.get_json(silent=True) or {}
    text = (body.get("text") or "").strip()
    if not text:
        return bad("'text' field is required")

    tagged = get_pos_tags(text)
    return ok({
        "text": text,
        "tags": [{"word": w, "tag": t} for w, t in tagged]
    })


@app.post("/api/sentiment")
def sentiment_endpoint():
    body = request.get_json(silent=True) or {}
    text = (body.get("text") or "").strip()
    if not text:
        return bad("'text' field is required")

    scores = analyze_sentiment(text)
    return ok({
        "text": text,
        "scores": {
            "pos":      round(scores["pos"],      3),
            "neg":      round(scores["neg"],      3),
            "neu":      round(scores["neu"],      3),
            "compound": round(scores["compound"], 3),
        },
        "label": scores["label"]
    })


@app.post("/api/keywords")
def keywords_endpoint():
    body = request.get_json(silent=True) or {}
    text = (body.get("text") or "").strip()
    n    = int(body.get("top_n", 5))
    if not text:
        return bad("'text' field is required")

    keywords = extract_keywords(text, top_n=n)
    tokens   = full_pipeline(text)
    return ok({
        "text":     text,
        "tokens":   tokens,
        "keywords": keywords
    })


@app.post("/api/mode")
def set_mode():
    body = request.get_json(silent=True) or {}
    mode = (body.get("mode") or "").strip().lower()
    valid = {"chat", "pos", "sentiment", "keywords"}
    if mode not in valid:
        return bad(f"Invalid mode. Choose from: {', '.join(valid)}")

    result = bot._switch_mode(mode)
    return ok({"mode": bot._mode, "message": result})


@app.get("/api/history")
def history():
    return ok({"history": bot._history})


@app.post("/api/reset")
def reset():
    global bot
    bot = NLTKChatbot()
    return ok({"message": "Session reset. New conversation started."})


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("  NLTKBot API Server")
    print("  http://localhost:5000")
    print("=" * 50)
    app.run(host="0.0.0.0", port=5000, debug=False)
