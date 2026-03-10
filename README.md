# 🤖 NLTKBot — Pattern-Matching Chatbot

**Midterm Activity — Natural Language Processing with NLTK**  
Lyceum of the Philippines University | College of Computer Studies | Department of Computer Science

---

## 👥 Group Members

| Name |
|------|
| Casibua, Joevin Russel L. |
| Manilla, Khristopher Ben B. |
| Tagab, Mark Rainier M. |
| Trinidad, Jassim Eman M. |

---

## 📌 Project Overview

This project implements **Project 7: Simple Chatbot with Pattern Matching** using Python and the NLTK (Natural Language Toolkit) library.

The chatbot uses:
- **Regex + Jaccard similarity** for 4-pass intent matching
- **Lemmatization** (WordNetLemmatizer) for flexible word matching
- **Fuzzy matching** (Levenshtein edit distance) for typo handling
- **POS Tagging** (`pos_tag`) for grammar analysis
- **VADER Sentiment Analysis** for tone detection
- **Keyword Extraction** via `FreqDist`
- **Flask REST API** for a connected web UI

---

## 📁 Project Structure

```
NLTKBot/
├── api.py               ← Flask REST API server
├── main.py              ← CLI entry point
├── chatbot.py           ← NLTKChatbot class
├── analysis.py          ← Intent matching, sentiment, keywords
├── preprocessing.py     ← Tokenization, lemmatization pipeline
├── index.html           ← Web UI (connects to Flask API)
├── requirements.txt     ← Python dependencies
├── .gitignore
├── data/
│   └── intents.json     ← 38 intents with patterns & responses
└── output/              ← Generated charts/results (runtime)
```

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/NLTKBot.git
cd NLTKBot
```

### 2. Create and activate a virtual environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4a. Run the Web UI (recommended)
```bash
python api.py
```
Then open `index.html` in your browser and click **Connect**.

### 4b. Run the CLI version
```bash
python main.py
```

---

## 🌐 REST API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Check server status |
| `POST` | `/api/chat` | Send a message, get a response |
| `POST` | `/api/pos` | POS tag any text |
| `POST` | `/api/sentiment` | VADER sentiment analysis |
| `POST` | `/api/keywords` | Keyword extraction |
| `POST` | `/api/mode` | Switch chatbot mode |
| `GET` | `/api/history` | Get conversation history |
| `POST` | `/api/reset` | Reset the session |

### Example Request
```bash
curl -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "hello"}'
```

### Example Response
```json
{
  "ok": true,
  "response": "Hey there! What can I do for you?",
  "mode": "chat",
  "exited": false,
  "sentiment": {
    "pos": 0.0,
    "neg": 0.0,
    "neu": 1.0,
    "compound": 0.0,
    "label": "neutral 😐"
  }
}
```

---

## 🧠 NLTK Modules Used

| Module | Purpose |
|--------|---------|
| `word_tokenize` | Split text into word tokens |
| `sent_tokenize` | Split text into sentence tokens |
| `stopwords` | Filter common English stopwords |
| `WordNetLemmatizer` | Reduce words to base dictionary form |
| `pos_tag` | Assign grammatical POS labels |
| `SentimentIntensityAnalyzer` | VADER sentiment scoring |
| `FreqDist` | Word frequency for keyword extraction |

---

## 💬 Chat Modes

| Mode | Command | Description |
|------|---------|-------------|
| Chat | `mode chat` | Normal conversation (38 intents) |
| POS Tagger | `mode pos` | Tags every word with grammatical label |
| Sentiment | `mode sentiment` | VADER scores (pos/neg/neu/compound) |
| Keywords | `mode keywords` | Extracts key lemmatized terms |

---

## 📦 Dependencies

```
nltk>=3.8
matplotlib>=3.7
flask>=3.0
wordcloud>=1.9
```

---

## 📄 Documentation

See `NLTKProject_Documentation.pdf` for the full project documentation including methodology, implementation details, results, and references.

---

## 📚 References

1. Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly. https://www.nltk.org/book/
2. NLTK Project. (2024). *NLTK Official Documentation*. https://www.nltk.org/
3. Hutto, C.J. & Gilbert, E.E. (2014). *VADER: A Parsimonious Rule-based Model for Sentiment Analysis*. ICWSM-2014.
4. Python Software Foundation. (2024). *Python 3 Documentation*. https://docs.python.org/3/
5. Pallets Projects. (2024). *Flask Documentation*. https://flask.palletsprojects.com/
