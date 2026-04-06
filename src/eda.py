"""
eda.py
Exploratory Data Analysis helpers – returns data structures ready for plotting.
"""
import re
import pandas as pd
from collections import Counter
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
import io
import base64

# Common stopwords (English + Hindi transliteration)
STOPWORDS = {
    "the","a","an","and","or","but","in","on","at","to","for","of","is","are",
    "it","this","that","was","be","with","i","you","he","she","we","they","my",
    "your","our","me","him","her","us","them","what","how","when","where","which",
    "who","do","did","have","had","will","would","could","should","not","no","yes",
    "ok","okay","yeah","yep","nope","hi","hey","hello","bye","haha","lol","ha",
    "hai","nahi","bhi","kya","kar","ke","se","ko","ki","ne","mein","hoon","tha",
    "media","omitted","message","deleted","null"
}


def overview_stats(df: pd.DataFrame) -> dict:
    total_messages = len(df)
    total_words = df["word_count"].sum()
    total_media = df["media_flag"].sum()
    total_emojis = df["emoji_count"].sum()
    total_links = df["url_flag"].sum()
    unique_users = df["author"].nunique()
    date_range = f"{df['date'].min().strftime('%d %b %Y')} → {df['date'].max().strftime('%d %b %Y')}"
    return {
        "Total Messages": int(total_messages),
        "Total Words": int(total_words),
        "Media Shared": int(total_media),
        "Emojis Used": int(total_emojis),
        "Links Shared": int(total_links),
        "Unique Users": int(unique_users),
        "Date Range": date_range,
    }


def per_user_stats(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby("author").agg(
        Messages=("message", "count"),
        Words=("word_count", "sum"),
        Media=("media_flag", "sum"),
        Emojis=("emoji_count", "sum"),
        Avg_Words_per_Msg=("word_count", "mean"),
    ).reset_index()
    grouped["Avg_Words_per_Msg"] = grouped["Avg_Words_per_Msg"].round(1)
    return grouped.sort_values("Messages", ascending=False)


def daily_timeline(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("date")["message"].count().reset_index().rename(columns={"message": "count"})


def monthly_timeline(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("month_year")["message"].count().reset_index().rename(columns={"message": "count"})


def activity_heatmap_data(df: pd.DataFrame) -> pd.DataFrame:
    day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    pivot = df.groupby(["day_of_week", "hour"])["message"].count().unstack(fill_value=0)
    pivot = pivot.reindex([d for d in day_order if d in pivot.index])
    return pivot


def top_words(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    text_messages = df[df["media_flag"] == 0]["message"]
    words = []
    for msg in text_messages:
        tokens = re.findall(r"\b[a-zA-Z]{3,}\b", msg.lower())
        words.extend([w for w in tokens if w not in STOPWORDS])
    counter = Counter(words)
    return pd.DataFrame(counter.most_common(n), columns=["Word", "Count"])


def generate_wordcloud(df: pd.DataFrame) -> WordCloud:
    text_messages = df[df["media_flag"] == 0]["message"]
    text = " ".join(text_messages)
    tokens = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    clean_text = " ".join([w for w in tokens if w not in STOPWORDS])
    wc = WordCloud(
        width=900,
        height=450,
        background_color="black",
        colormap="plasma",
        max_words=200,
        collocations=False,
    ).generate(clean_text if clean_text else "no data")
    return wc


def top_emojis(df: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    all_emojis = []
    for lst in df["emoji_list"]:
        all_emojis.extend(lst)
    counter = Counter(all_emojis)
    return pd.DataFrame(counter.most_common(n), columns=["Emoji", "Count"])


def hourly_activity(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("hour")["message"].count().reset_index().rename(columns={"message": "count"})
