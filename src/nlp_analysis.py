"""
nlp_analysis.py
NLP Analysis: Sentiment Analysis (VADER) + Topic Modeling (LDA) + Language Detection
Uses sklearn's LatentDirichletAllocation for topic modeling (no C compiler required).
"""
import re
import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from langdetect import detect, LangDetectException
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

# Download VADER lexicon if not present
try:
    nltk.data.find("sentiment/vader_lexicon.zip")
except LookupError:
    nltk.download("vader_lexicon", quiet=True)

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)


# ---------------------------------------------------------------------------
# Sentiment Analysis
# ---------------------------------------------------------------------------

def run_sentiment_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Adds compound, sentiment_label columns using VADER."""
    sia = SentimentIntensityAnalyzer()
    text_df = df[df["media_flag"] == 0].copy()

    scores = text_df["message"].apply(lambda m: sia.polarity_scores(m)["compound"])
    text_df["compound"] = scores

    def label(score):
        if score >= 0.05:
            return "Positive"
        elif score <= -0.05:
            return "Negative"
        else:
            return "Neutral"

    text_df["sentiment_label"] = text_df["compound"].apply(label)
    return text_df[["datetime", "date", "author", "message", "compound", "sentiment_label"]]


def sentiment_by_user(sentiment_df: pd.DataFrame) -> pd.DataFrame:
    """Returns average compound sentiment per user."""
    return (
        sentiment_df.groupby("author")["compound"]
        .mean()
        .round(3)
        .reset_index()
        .rename(columns={"compound": "avg_sentiment"})
        .sort_values("avg_sentiment", ascending=False)
    )


def sentiment_distribution(sentiment_df: pd.DataFrame) -> pd.Series:
    return sentiment_df["sentiment_label"].value_counts()


# ---------------------------------------------------------------------------
# Language Detection
# ---------------------------------------------------------------------------

def detect_language(message: str) -> str:
    try:
        return detect(message)
    except LangDetectException:
        return "unknown"


def language_distribution(df: pd.DataFrame) -> pd.DataFrame:
    text_df = df[df["media_flag"] == 0].copy()
    text_df["language"] = text_df["message"].apply(detect_language)
    return text_df["language"].value_counts().reset_index().rename(columns={"index": "language", "language": "count", "count": "count"})


# ---------------------------------------------------------------------------
# Topic Modeling (LDA) -- sklearn-based (no C compiler required)
# ---------------------------------------------------------------------------

_LDA_STOPWORDS = {
    "the","a","an","and","or","but","in","on","at","to","for","of","is","are",
    "it","this","that","was","be","with","i","you","he","she","we","they","my",
    "your","our","me","him","her","us","them","what","how","when","where","which",
    "who","do","did","have","had","will","would","could","should","not","no","yes",
    "ok","okay","yeah","haha","lol","hi","hey","hello","bye","just","going","get",
    "got","know","like","can","also","really","good","great","want","need","think",
    "one","come","take","make","ve","don","ll","re","its","been","than","then",
    "about","from","out","up","so","if","too","all","well","some","there","here",
    "still","very","much","back","more","even","now","day","today","sure","let",
    "media","omitted","message","deleted","will","going","told","said","see",
}


def run_lda(df: pd.DataFrame, num_topics: int = 5, num_words: int = 8):
    """
    Run LDA topic modeling on the chat messages using sklearn.
    Returns a list of (topic_id, [(word, weight), ...]) tuples.
    """
    text_df = df[df["media_flag"] == 0]
    docs = text_df["message"].tolist()

    if len(docs) < 10:
        return []

    vectorizer = CountVectorizer(
        max_features=1000,
        min_df=2,
        max_df=0.85,
        token_pattern=r"\b[a-zA-Z]{4,}\b",
        stop_words=list(_LDA_STOPWORDS),
    )

    try:
        dtm = vectorizer.fit_transform(docs)
    except ValueError:
        return []

    if dtm.shape[1] < num_topics:
        return []

    lda = LatentDirichletAllocation(
        n_components=num_topics,
        random_state=42,
        max_iter=15,
        learning_method="batch",
    )
    lda.fit(dtm)

    feature_names = vectorizer.get_feature_names_out()
    topics = []
    for topic_id, topic_vec in enumerate(lda.components_):
        top_indices = topic_vec.argsort()[:-num_words - 1:-1]
        word_weights = [(feature_names[i], round(float(topic_vec[i]), 4)) for i in top_indices]
        topics.append((topic_id, word_weights))

    return topics
