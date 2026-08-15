"""
preprocessing.py
-----------------
Text cleaning and preprocessing utilities for the phishing email detector.

Steps performed:
    1. Remove HTML tags
    2. Remove URLs (kept as a separate feature note, but stripped from text)
    3. Remove punctuation and numbers
    4. Convert to lowercase
    5. Tokenize
    6. Remove stopwords
    7. Return cleaned, joined text ready for TF-IDF vectorization
"""

import re
import string

# ---------------------------------------------------------------------------
# NLTK setup (with safe fallback in case NLTK data is not downloaded yet)
# ---------------------------------------------------------------------------
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize

    try:
        stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)

    try:
        word_tokenize("test")
    except LookupError:
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)

    STOPWORDS = set(stopwords.words("english"))
    NLTK_AVAILABLE = True

except Exception:
    # Fallback stopword list used only if NLTK / its data is unavailable.
    # Running `pip install -r requirements.txt` on the student's machine
    # will install NLTK properly and this branch will not be needed.
    STOPWORDS = {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
        "your", "yours", "yourself", "yourselves", "he", "him", "his",
        "himself", "she", "her", "hers", "herself", "it", "its", "itself",
        "they", "them", "their", "theirs", "themselves", "what", "which",
        "who", "whom", "this", "that", "these", "those", "am", "is", "are",
        "was", "were", "be", "been", "being", "have", "has", "had", "having",
        "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
        "or", "because", "as", "until", "while", "of", "at", "by", "for",
        "with", "about", "against", "between", "into", "through", "during",
        "before", "after", "above", "below", "to", "from", "up", "down",
        "in", "out", "on", "off", "over", "under", "again", "further",
        "then", "once", "here", "there", "when", "where", "why", "how",
        "all", "any", "both", "each", "few", "more", "most", "other",
        "some", "such", "no", "nor", "not", "only", "own", "same", "so",
        "than", "too", "very", "s", "t", "can", "will", "just", "don",
        "should", "now",
    }
    NLTK_AVAILABLE = False


def remove_html_tags(text: str) -> str:
    """Remove HTML tags from text."""
    clean = re.sub(r"<.*?>", " ", text)
    return clean


def remove_urls(text: str) -> str:
    """Remove URLs from text (phishing emails are full of links)."""
    return re.sub(r"http\S+|www\.\S+", " ", text)


def remove_punctuation_and_numbers(text: str) -> str:
    """Remove punctuation marks and digits."""
    text = re.sub(r"[%s]" % re.escape(string.punctuation), " ", text)
    text = re.sub(r"\d+", " ", text)
    return text


def tokenize(text: str):
    """Split text into tokens (words)."""
    if NLTK_AVAILABLE:
        try:
            from nltk.tokenize import word_tokenize
            return word_tokenize(text)
        except Exception:
            pass
    return text.split()


def remove_stopwords(tokens):
    """Remove common English stopwords from a list of tokens."""
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def clean_text(text: str) -> str:
    """
    Full preprocessing pipeline used both during training and inference.
    Returns a single cleaned string ready to be passed to the TF-IDF vectorizer.
    """
    if not isinstance(text, str):
        return ""

    text = remove_html_tags(text)
    text = remove_urls(text)
    text = text.lower()
    text = remove_punctuation_and_numbers(text)
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    return " ".join(tokens)


def extract_suspicious_keywords(text: str):
    """
    Very simple keyword spotter used for the report generator - looks for
    common phishing trigger words/phrases in the raw (uncleaned) email text.
    """
    suspicious_words = [
        "verify", "urgent", "suspended", "click here", "password",
        "confirm", "bank account", "credit card", "winner", "prize",
        "limited time", "act now", "security alert", "update your",
        "login attempt", "claim your", "unusual activity", "locked",
        "invoice", "payment", "pin", "ssn", "social security",
    ]
    text_lower = text.lower()
    found = [w for w in suspicious_words if w in text_lower]
    return found
