"""
preprocessor.py
Parses WhatsApp exported chat .txt files into a clean pandas DataFrame.
Supports both 12-hour and 24-hour time formats.
"""
import re
import pandas as pd
from datetime import datetime
import emoji


def preprocess(filepath: str) -> pd.DataFrame:
    """
    Read a WhatsApp chat export .txt file and return a cleaned DataFrame.

    Columns returned:
        date, time, datetime, author, message,
        word_count, char_count, media_flag, emoji_list, emoji_count, url_flag
    """
    with open(filepath, "r", encoding="utf-8") as f:
        raw = f.read()

    # Patterns to match WhatsApp message headers
    # 12-hour: 13/03/2024, 4:05 pm - Author: message
    pattern_12hr = r"(\d{1,2}/\d{1,2}/\d{2,4}),\s(\d{1,2}:\d{2}\s?[ap]m)\s-\s(.*?):\s(.*)"
    # 24-hour: 13/03/2024, 16:05 - Author: message
    pattern_24hr = r"(\d{1,2}/\d{1,2}/\d{2,4}),\s(\d{2}:\d{2})\s-\s(.*?):\s(.*)"

    records = []

    # Try 12-hour first
    matches_12 = re.findall(pattern_12hr, raw, re.IGNORECASE)
    matches_24 = re.findall(pattern_24hr, raw)

    matches = matches_12 if len(matches_12) >= len(matches_24) else matches_24
    time_format = "%I:%M %p" if len(matches_12) >= len(matches_24) else "%H:%M"
    date_format = "%d/%m/%Y"

    for date_str, time_str, author, message in matches:
        # Normalise year to 4 digits
        parts = date_str.split("/")
        if len(parts[2]) == 2:
            parts[2] = "20" + parts[2]
        date_str = "/".join(parts)

        try:
            dt = datetime.strptime(f"{date_str} {time_str.strip()}", f"{date_format} {time_format}")
        except ValueError:
            continue

        media_flag = 1 if "<Media omitted>" in message else 0
        url_flag = 1 if re.search(r"https?://\S+", message) else 0

        # Extract emojis
        emoji_list = [c for c in message if c in emoji.EMOJI_DATA]

        word_count = len(message.split()) if not media_flag else 0
        char_count = len(message) if not media_flag else 0

        records.append({
            "date": dt.date(),
            "time": dt.time(),
            "datetime": dt,
            "author": author.strip(),
            "message": message.strip(),
            "word_count": word_count,
            "char_count": char_count,
            "media_flag": media_flag,
            "emoji_list": emoji_list,
            "emoji_count": len(emoji_list),
            "url_flag": url_flag,
        })

    df = pd.DataFrame(records)
    if df.empty:
        return df

    df["date"] = pd.to_datetime(df["date"])
    df["month_year"] = df["datetime"].dt.to_period("M").astype(str)
    df["day_of_week"] = df["datetime"].dt.day_name()
    df["hour"] = df["datetime"].dt.hour

    return df
