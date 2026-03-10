"""
preprocessing.py — Text cleaning and preprocessing utilities
"""

import re
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag


# Initialize tools once
_lemmatizer = WordNetLemmatizer()
_stop_words  = set(stopwords.words('english'))


def tokenize_words(text: str) -> list[str]:
    """Split text into word tokens."""
    return word_tokenize(text)


def tokenize_sentences(text: str) -> list[str]:
    """Split text into sentence tokens."""
    return sent_tokenize(text)


def to_lowercase(tokens: list[str]) -> list[str]:
    """Convert all tokens to lowercase."""
    return [t.lower() for t in tokens]


def remove_punctuation(tokens: list[str]) -> list[str]:
    """Remove punctuation-only tokens."""
    return [t for t in tokens if re.match(r'\w', t)]


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Remove common English stop words."""
    return [t for t in tokens if t.lower() not in _stop_words]


def lemmatize(tokens: list[str]) -> list[str]:
    """Lemmatize a list of tokens using POS context."""
    tagged = pos_tag(tokens)
    lemmatized = []
    for word, tag in tagged:
        wn_pos = _get_wordnet_pos(tag)
        lemmatized.append(_lemmatizer.lemmatize(word, pos=wn_pos))
    return lemmatized


def _get_wordnet_pos(treebank_tag: str) -> str:
    """Map a Treebank POS tag to a WordNet POS tag."""
    if treebank_tag.startswith('J'):
        return nltk.corpus.wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return nltk.corpus.wordnet.VERB
    elif treebank_tag.startswith('N'):
        return nltk.corpus.wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return nltk.corpus.wordnet.ADV
    else:
        return nltk.corpus.wordnet.NOUN


def full_pipeline(text: str) -> list[str]:
    """
    Full preprocessing pipeline:
    tokenize → lowercase → remove punctuation → remove stopwords → lemmatize
    """
    tokens = tokenize_words(text)
    tokens = to_lowercase(tokens)
    tokens = remove_punctuation(tokens)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize(tokens)
    return tokens


def get_pos_tags(text: str) -> list[tuple]:
    """Return (word, POS_tag) pairs for the input text."""
    tokens = word_tokenize(text)
    return pos_tag(tokens)
