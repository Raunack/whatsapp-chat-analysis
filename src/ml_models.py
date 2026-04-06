"""
ml_models.py
Machine Learning Models:
  1. Spam vs Ham Classifier   – TF-IDF + Naive Bayes / Logistic Regression
  2. Active User Predictor    – RandomForest on hour features
"""
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, accuracy_score, confusion_matrix
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# 1. Spam Detection
# ---------------------------------------------------------------------------

# Heuristic labels: messages with URLs + short messages = spam-like
def _label_spam(df: pd.DataFrame) -> pd.Series:
    """
    Simple rule-based labelling for training:
    - Message has URL  → spam
    - Message contains promo keywords → spam
    - Otherwise → ham
    """
    promo_keywords = r"(win|free|click|offer|prize|deal|discount|buy|sale|limited|urgent|claim|congrats|congratulations|lottery|earn|cash|bonus|subscribe)"
    labels = []
    for _, row in df.iterrows():
        msg = row["message"].lower()
        if row["url_flag"] and re.search(promo_keywords, msg):
            labels.append("spam")
        elif re.search(promo_keywords, msg) and row["word_count"] < 20:
            labels.append("spam")
        else:
            labels.append("ham")
    return pd.Series(labels, index=df.index)


def train_spam_classifier(df: pd.DataFrame, model_type: str = "nb"):
    """
    Train a spam vs ham classifier.
    model_type: 'nb' for Naive Bayes, 'lr' for Logistic Regression
    Returns: pipeline, metrics dict
    """
    text_df = df[df["media_flag"] == 0].copy()
    text_df["label"] = _label_spam(text_df)
    text_df["clean_msg"] = text_df["message"].apply(_clean_text)

    X = text_df["clean_msg"]
    y = text_df["label"]

    if y.nunique() < 2:
        return None, {"error": "Not enough class variety to train classifier"}

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = MultinomialNB() if model_type == "nb" else LogisticRegression(max_iter=1000)
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
        ("clf", clf),
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "report": classification_report(y_test, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classes": sorted(y.unique().tolist()),
        "spam_count": int((y == "spam").sum()),
        "ham_count": int((y == "ham").sum()),
    }
    return pipeline, metrics


def predict_spam(pipeline, messages: list) -> list:
    """Predict spam/ham for a list of raw message strings."""
    cleaned = [_clean_text(m) for m in messages]
    return pipeline.predict(cleaned).tolist()


# ---------------------------------------------------------------------------
# 2. Active User Predictor
# ---------------------------------------------------------------------------

def train_active_user_predictor(df: pd.DataFrame):
    """
    Predict which user is most likely to send a message given the hour of day.
    Features: hour, day_of_week (encoded)
    Target: author
    Returns: model, metrics dict, label_encoder
    """
    if df["author"].nunique() < 2:
        return None, {"error": "Need at least 2 users"}, None

    day_map = {
        "Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
        "Friday": 4, "Saturday": 5, "Sunday": 6
    }
    feat_df = df.copy()
    feat_df["day_num"] = feat_df["day_of_week"].map(day_map)
    feat_df = feat_df.dropna(subset=["day_num"])

    X = feat_df[["hour", "day_num"]].values
    le = LabelEncoder()
    y = le.fit_transform(feat_df["author"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "feature_importances": {
            "hour": round(model.feature_importances_[0], 4),
            "day_of_week": round(model.feature_importances_[1], 4),
        },
        "classes": le.classes_.tolist(),
    }
    return model, metrics, le


def predict_active_user(model, le, hour: int, day_name: str) -> str:
    day_map = {
        "Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
        "Friday": 4, "Saturday": 5, "Sunday": 6
    }
    day_num = day_map.get(day_name, 0)
    pred = model.predict([[hour, day_num]])
    return le.inverse_transform(pred)[0]
