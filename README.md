# 💬 WhatsApp Chat Analysis – Machine Learning Project

An end-to-end **Data Science & Machine Learning** project that analyses WhatsApp chat exports through a beautiful interactive dashboard.

---

## 🚀 Features

| Category | Features |
|---|---|
| **EDA** | Message stats, user breakdown, hourly/daily/monthly timelines |
| **Visualization** | Heatmaps, word clouds, emoji frequency, pie & bar charts |
| **NLP** | VADER Sentiment Analysis, Language Detection |
| **ML Models** | Spam Detection (TF-IDF + Naive Bayes/Logistic Regression), Active User Predictor (Random Forest) |
| **Topic Modelling** | LDA-based topic discovery |

---

## 📁 Project Structure

```
whatsapp-chat-analysis/
├── app.py                  # Streamlit dashboard
├── requirements.txt
├── data/
│   └── sample_chat.txt     # Sample WhatsApp chat
├── src/
│   ├── preprocessor.py     # Chat .txt parser
│   ├── eda.py              # EDA helpers
│   ├── nlp_analysis.py     # Sentiment + LDA
│   └── ml_models.py        # Spam & Activity ML
└── notebooks/
    ├── 01_eda.ipynb
    └── 02_ml_analysis.ipynb
```

---

## ⚙️ Setup & Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Dashboard
```bash
streamlit run app.py
```

### 3. Open in Browser
Navigate to `http://localhost:8501`

---

## 📊 Dashboard Tabs

1. **📊 Overview** – Key stats: total messages, words, media, emojis
2. **👥 Users** – Per-user breakdown & emoji stats
3. **📅 Timeline** – Daily/monthly message trends
4. **🗓️ Heatmap** – Day × Hour activity matrix
5. **☁️ Word Cloud** – Word cloud & top-20 frequency
6. **😊 Sentiment** – VADER sentiment analysis & trends
7. **🤖 ML Models** – Spam detection + active user predictor
8. **🔍 Topics** – LDA topic modelling

---

## 🗂️ How to Export WhatsApp Chat

1. Open a WhatsApp chat
2. Tap `⋮` → **More** → **Export Chat**
3. Choose **Without Media**
4. Upload the `.txt` file in the dashboard

---

## 🛠️ Tech Stack

`Python` · `Streamlit` · `Pandas` · `Scikit-learn` · `NLTK` · `Gensim` · `Plotly` · `WordCloud`

---

## 📚 Algorithms Used

- **TF-IDF** – Text feature extraction for spam detection
- **Naive Bayes / Logistic Regression** – Spam classifier
- **Random Forest** – Active user prediction
- **VADER** – Rule-based sentiment analysis
- **LDA** – Latent Dirichlet Allocation for topic modelling
