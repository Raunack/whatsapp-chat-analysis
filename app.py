"""
app.py – WhatsApp Chat Analysis Dashboard
An interactive Streamlit application for analysing WhatsApp chat exports
using EDA, NLP, and Machine Learning techniques.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import warnings
warnings.filterwarnings("ignore")

# ── local modules ──────────────────────────────────────────────────────────────
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from src import preprocessor, eda, nlp_analysis, ml_models

# ══════════════════════════════════════════════════════════════════════════════
# Page config
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="WhatsApp Chat Analyser",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# Custom CSS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif; }

/* Main background */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    color: #f0f0f0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.05) !important;
    border-right: 1px solid rgba(255,255,255,0.1);
}

/* Metric cards */
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, rgba(255,255,255,0.1), rgba(255,255,255,0.05));
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 16px;
    padding: 1.2rem 1rem !important;
    backdrop-filter: blur(10px);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
div[data-testid="metric-container"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 25px rgba(99,102,241,0.3);
}

/* Tabs */
button[data-baseweb="tab"] {
    background: transparent !important;
    color: rgba(255,255,255,0.7) !important;
    border-radius: 8px 8px 0 0 !important;
    font-weight: 500 !important;
    transition: all 0.2s ease !important;
}
button[data-baseweb="tab"]:hover {
    color: #a78bfa !important;
    background: rgba(167,139,250,0.1) !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #a78bfa !important;
    border-bottom: 2px solid #a78bfa !important;
}

/* Card containers */
.card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 16px;
    padding: 1.5rem;
    margin: 0.5rem 0;
    backdrop-filter: blur(8px);
}

/* Section headers */
h2, h3 { color: #a78bfa !important; }

/* Plotly charts transparent bg */
.js-plotly-plot .plotly .modebar { background: transparent !important; }

/* DataFrames */
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

/* File uploader */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.05);
    border: 2px dashed rgba(167,139,250,0.5);
    border-radius: 16px;
    padding: 1rem;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #a78bfa) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.5rem !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(124,58,237,0.4) !important;
}

/* Selectbox */
[data-baseweb="select"] > div {
    background: rgba(255,255,255,0.08) !important;
    border: 1px solid rgba(255,255,255,0.2) !important;
    border-radius: 10px !important;
    color: white !important;
}

.highlight-box {
    background: linear-gradient(135deg, rgba(124,58,237,0.2), rgba(167,139,250,0.1));
    border: 1px solid rgba(167,139,250,0.3);
    border-radius: 12px;
    padding: 1rem 1.5rem;
    margin: 0.5rem 0;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Plotly chart theme helper
# ══════════════════════════════════════════════════════════════════════════════
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(255,255,255,0.03)",
    font=dict(color="#e2e8f0", family="Inter"),
    title_font=dict(color="#a78bfa", size=16),
    legend=dict(
        bgcolor="rgba(255,255,255,0.05)",
        bordercolor="rgba(255,255,255,0.1)",
        borderwidth=1,
    ),
    margin=dict(l=20, r=20, t=50, b=20),
)

AXIS_STYLE = dict(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.1)")


def apply_axis_style(fig, reverse_y=False):
    """Apply consistent axis styling to a Plotly figure."""
    fig.update_xaxes(**AXIS_STYLE)
    yargs = dict(**AXIS_STYLE)
    if reverse_y:
        yargs["autorange"] = "reversed"
    fig.update_yaxes(**yargs)
    return fig

COLOR_SEQ = px.colors.qualitative.Vivid
PURPLE_SEQ = ["#3b0764","#4c1d95","#5b21b6","#6d28d9","#7c3aed","#8b5cf6","#a78bfa","#c4b5fd","#ddd6fe"]


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0;'>
        <div style='font-size:3rem;'>💬</div>
        <h2 style='color:#a78bfa; margin:0; font-size:1.4rem;'>Chat Analyser</h2>
        <p style='color:rgba(255,255,255,0.5); font-size:0.8rem; margin:0;'>
            WhatsApp · ML · NLP
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("**📂 Upload Chat File**")
    uploaded_file = st.file_uploader(
        "Export your WhatsApp chat (.txt)",
        type=["txt"],
        help="Go to WhatsApp > Chat > ⋮ > More > Export Chat > Without Media",
    )

    use_sample = st.button("🔍 Use Sample Chat", use_container_width=True)

    st.divider()

    st.markdown("""
    <div class='highlight-box'>
    <b style='color:#a78bfa;'>How to export:</b><br>
    <small>
    1. Open any WhatsApp chat<br>
    2. Tap ⋮ → More → Export Chat<br>
    3. Choose <i>Without Media</i><br>
    4. Upload the .txt file here
    </small>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.markdown("<small style='color:rgba(255,255,255,0.4);'>WhatsApp Chat Analyser v1.0<br>Built with Streamlit + ML</small>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Load data
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_data(path: str) -> pd.DataFrame:
    return preprocessor.preprocess(path)

@st.cache_data(show_spinner=False)
def load_from_bytes(content: bytes) -> pd.DataFrame:
    import tempfile
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt", mode="wb") as f:
        f.write(content)
        tmp_path = f.name
    df = preprocessor.preprocess(tmp_path)
    os.unlink(tmp_path)
    return df


df = None
SAMPLE_PATH = os.path.join(os.path.dirname(__file__), "data", "sample_chat.txt")

if uploaded_file is not None:
    with st.spinner("Parsing chat..."):
        df = load_from_bytes(uploaded_file.read())
elif use_sample or st.session_state.get("use_sample_loaded"):
    st.session_state["use_sample_loaded"] = True
    with st.spinner("Loading sample chat..."):
        df = load_data(SAMPLE_PATH)


# ══════════════════════════════════════════════════════════════════════════════
# Landing / empty state
# ══════════════════════════════════════════════════════════════════════════════
if df is None or df.empty:
    st.markdown("""
    <div style='text-align:center; padding: 5rem 2rem;'>
        <div style='font-size:5rem; margin-bottom:1rem;'>💬</div>
        <h1 style='color:#a78bfa; font-size:2.5rem; font-weight:700;'>
            WhatsApp Chat Analyser
        </h1>
        <p style='color:rgba(255,255,255,0.6); font-size:1.1rem; max-width:600px; margin:1rem auto;'>
            Upload your WhatsApp chat export or try the sample to explore
            deep insights powered by <b>EDA</b>, <b>NLP</b>, and <b>Machine Learning</b>.
        </p>
        <div style='display:flex; justify-content:center; gap:2rem; margin-top:3rem; flex-wrap:wrap;'>
            <div class='card' style='width:180px; text-align:center;'>
                <div style='font-size:2rem;'>📊</div>
                <b>EDA</b><br><small>Statistics & Trends</small>
            </div>
            <div class='card' style='width:180px; text-align:center;'>
                <div style='font-size:2rem;'>😊</div>
                <b>Sentiment</b><br><small>VADER Analysis</small>
            </div>
            <div class='card' style='width:180px; text-align:center;'>
                <div style='font-size:2rem;'>🤖</div>
                <b>ML Models</b><br><small>Spam & Prediction</small>
            </div>
            <div class='card' style='width:180px; text-align:center;'>
                <div style='font-size:2rem;'>🔍</div>
                <b>Topics</b><br><small>LDA Modelling</small>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ══════════════════════════════════════════════════════════════════════════════
# Header
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<h1 style='text-align:center; color:#a78bfa; font-size:2rem; font-weight:700; margin-bottom:0.2rem;'>
    💬 WhatsApp Chat Analysis Dashboard
</h1>
<p style='text-align:center; color:rgba(255,255,255,0.5); margin-bottom:1.5rem; font-size:0.95rem;'>
    Powered by Machine Learning & Natural Language Processing
</p>
""", unsafe_allow_html=True)

# ── user filter ────────────────────────────────────────────────────────────────
all_users = ["All Users"] + sorted(df["author"].unique().tolist())
col_f1, col_f2 = st.columns([3, 1])
with col_f2:
    selected_user = st.selectbox("Filter by user", all_users, label_visibility="collapsed")

filtered_df = df if selected_user == "All Users" else df[df["author"] == selected_user]

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tabs = st.tabs([
    "📊 Overview",
    "👥 Users",
    "📅 Timeline",
    "🗓️ Heatmap",
    "☁️ Word Cloud",
    "😊 Sentiment",
    "🤖 ML Models",
    "🔍 Topics",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 – Overview
# ══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.markdown("## 📊 Chat Overview")
    stats = eda.overview_stats(filtered_df)

    # Metric cards
    cols = st.columns(4)
    icons = ["💬","✍️","🖼️","😄"]
    keys = ["Total Messages","Total Words","Media Shared","Emojis Used"]
    for i, (icon, key) in enumerate(zip(icons, keys)):
        with cols[i]:
            st.metric(f"{icon} {key}", f"{stats[key]:,}")

    cols2 = st.columns(3)
    with cols2[0]: st.metric("🔗 Links Shared", f"{stats['Links Shared']:,}")
    with cols2[1]: st.metric("👥 Unique Users", stats["Unique Users"])
    with cols2[2]: st.metric("📆 Date Range", stats["Date Range"])

    st.divider()

    # Message distribution pie
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### Messages per User")
        user_stats = eda.per_user_stats(filtered_df)
        fig = px.pie(
            user_stats, names="author", values="Messages",
            color_discrete_sequence=COLOR_SEQ,
            hole=0.45,
        )
        fig.update_traces(
            textposition="inside", textinfo="percent+label",
            marker=dict(line=dict(color="#302b63", width=2)),
        )
        fig.update_layout(**PLOTLY_LAYOUT, title="Message Share by User")
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown("### Words per Message (avg)")
        fig2 = px.bar(
            user_stats, x="author", y="Avg_Words_per_Msg",
            color="author", color_discrete_sequence=COLOR_SEQ,
            labels={"Avg_Words_per_Msg": "Avg Words", "author": "User"},
        )
        fig2.update_layout(**PLOTLY_LAYOUT, title="Avg Words per Message")
        fig2.update_traces(marker_line_width=0)
        st.plotly_chart(fig2, use_container_width=True)

    # Hourly activity
    st.markdown("### 🕐 Hourly Activity Distribution")
    hourly = eda.hourly_activity(filtered_df)
    fig3 = px.area(
        hourly, x="hour", y="count",
        color_discrete_sequence=["#8b5cf6"],
        labels={"hour": "Hour of Day", "count": "Messages"},
    )
    fig3.update_traces(fill="tozeroy", line_color="#a78bfa", fillcolor="rgba(139,92,246,0.2)")
    fig3.update_layout(**PLOTLY_LAYOUT, title="Messages by Hour of Day")
    fig3.update_xaxes(tickvals=list(range(0, 24)), ticktext=[f"{h:02d}:00" for h in range(24)])
    st.plotly_chart(fig3, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 – Users
# ══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.markdown("## 👥 User Analysis")
    user_stats = eda.per_user_stats(filtered_df)

    # Most active
    top_user = user_stats.iloc[0]["author"]
    st.markdown(f"""
    <div class='highlight-box'>
    🏆 <b>Most Active User:</b> <span style='color:#a78bfa; font-size:1.2rem;'>{top_user}</span>
    &nbsp; with <b>{int(user_stats.iloc[0]["Messages"]):,}</b> messages
    </div>
    """, unsafe_allow_html=True)

    st.dataframe(
        user_stats.set_index("author").style
            .background_gradient(cmap="Purples", subset=["Messages","Words"])
            .format({"Avg_Words_per_Msg": "{:.1f}"}),
        use_container_width=True,
    )

    st.markdown("### Top User Comparison")
    col_u1, col_u2 = st.columns(2)

    with col_u1:
        fig = px.bar(
            user_stats, x="author", y=["Messages","Words","Emojis"],
            barmode="group", color_discrete_sequence=COLOR_SEQ,
            labels={"value": "Count", "author": "User", "variable": "Metric"},
        )
        fig.update_layout(**PLOTLY_LAYOUT, title="Messages vs Words vs Emojis")
        st.plotly_chart(fig, use_container_width=True)

    with col_u2:
        fig2 = px.bar(
            user_stats, x="author", y="Media",
            color="author", color_discrete_sequence=COLOR_SEQ,
            labels={"Media": "Media Files", "author": "User"},
        )
        fig2.update_layout(**PLOTLY_LAYOUT, title="Media Shared per User")
        st.plotly_chart(fig2, use_container_width=True)

    # Emoji analysis
    st.markdown("### 😄 Top Emojis Used")
    top_emojis = eda.top_emojis(filtered_df)
    if not top_emojis.empty:
        fig3 = px.bar(
            top_emojis, x="Count", y="Emoji", orientation="h",
            color="Count", color_continuous_scale="Purples",
            labels={"Count": "Frequency"},
        )
        fig3.update_layout(**PLOTLY_LAYOUT, title="Most Used Emojis")
        apply_axis_style(fig3, reverse_y=True)
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("No emojis found in this chat.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 – Timeline
# ══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown("## 📅 Message Timeline")

    timeline_type = st.radio("View", ["Daily", "Monthly"], horizontal=True)

    if timeline_type == "Daily":
        timeline_df = eda.daily_timeline(filtered_df)
        x_col, title = "date", "Daily Messages"
    else:
        timeline_df = eda.monthly_timeline(filtered_df)
        x_col, title = "month_year", "Monthly Messages"

    fig = px.line(
        timeline_df, x=x_col, y="count",
        color_discrete_sequence=["#8b5cf6"],
        labels={"count": "Messages", x_col: "Date"},
        markers=True,
    )
    fig.update_traces(
        line=dict(width=2.5, color="#a78bfa"),
        marker=dict(size=5, color="#c4b5fd"),
    )
    fig.update_layout(**PLOTLY_LAYOUT, title=title)
    # Add rolling average
    timeline_df["rolling"] = timeline_df["count"].rolling(window=3, min_periods=1).mean()
    fig.add_scatter(
        x=timeline_df[x_col], y=timeline_df["rolling"],
        mode="lines", name="3-period avg",
        line=dict(color="#f472b6", width=2, dash="dot"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Per-user daily messages
    st.markdown("### Messages per User over Time")
    daily_user = (
        filtered_df.groupby(["date", "author"])["message"]
        .count().reset_index().rename(columns={"message": "count"})
    )
    fig2 = px.line(
        daily_user, x="date", y="count", color="author",
        color_discrete_sequence=COLOR_SEQ,
        labels={"count": "Messages", "date": "Date", "author": "User"},
        markers=False,
    )
    fig2.update_layout(**PLOTLY_LAYOUT, title="User-wise Daily Messages")
    st.plotly_chart(fig2, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 – Heatmap
# ══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown("## 🗓️ Activity Heatmap")
    st.markdown("*Each cell shows how many messages were sent on a given day and hour.*")

    heatmap_data = eda.activity_heatmap_data(filtered_df)
    if not heatmap_data.empty:
        fig = go.Figure(data=go.Heatmap(
            z=heatmap_data.values,
            x=[f"{h:02d}:00" for h in heatmap_data.columns],
            y=heatmap_data.index.tolist(),
            colorscale="Purples",
            showscale=True,
            hoverongaps=False,
            colorbar=dict(
                title=dict(text="Messages", font=dict(color="#e2e8f0")),
                tickfont=dict(color="#e2e8f0"),
            ),
        ))
        fig.update_layout(
            **PLOTLY_LAYOUT,
            title="Message Activity: Day × Hour",
            xaxis_title="Hour of Day",
            yaxis_title="Day of Week",
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Busiest day + hour
        col_h1, col_h2 = st.columns(2)
        day_totals = heatmap_data.sum(axis=1)
        hour_totals = heatmap_data.sum(axis=0)
        with col_h1:
            st.metric("🔥 Most Active Day", day_totals.idxmax())
        with col_h2:
            st.metric("⏰ Most Active Hour", f"{hour_totals.idxmax():02d}:00")
    else:
        st.warning("Not enough data to generate heatmap.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 – Word Cloud
# ══════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.markdown("## ☁️ Word Cloud & Frequency")

    col_w1, col_w2 = st.columns([3, 2])

    with col_w1:
        wc = eda.generate_wordcloud(filtered_df)
        fig, ax = plt.subplots(figsize=(10, 5), facecolor="none")
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig)
        plt.close(fig)

    with col_w2:
        st.markdown("### Top 20 Words")
        top_w = eda.top_words(filtered_df, n=20)
        if not top_w.empty:
            fig2 = px.bar(
                top_w, x="Count", y="Word", orientation="h",
                color="Count", color_continuous_scale="Purples",
            )
            fig2.update_layout(**PLOTLY_LAYOUT, height=420, title="Most Frequent Words")
            apply_axis_style(fig2, reverse_y=True)
            st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### 📋 Word Frequency Table")
    st.dataframe(top_w.set_index("Word"), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 – Sentiment
# ══════════════════════════════════════════════════════════════════════════════
with tabs[5]:
    st.markdown("## 😊 Sentiment Analysis")
    st.markdown("*Using **VADER** (Valence Aware Dictionary and sEntiment Reasoner) — optimised for social media text.*")

    with st.spinner("Running sentiment analysis..."):
        sentiment_df = nlp_analysis.run_sentiment_analysis(filtered_df)

    if sentiment_df.empty:
        st.warning("Not enough text messages for sentiment analysis.")
    else:
        dist = nlp_analysis.sentiment_distribution(sentiment_df)

        col_s1, col_s2 = st.columns(2)

        with col_s1:
            # Pie chart
            colors = {"Positive": "#22c55e", "Neutral": "#eab308", "Negative": "#ef4444"}
            fig = px.pie(
                values=dist.values, names=dist.index,
                color=dist.index,
                color_discrete_map=colors,
                hole=0.5,
            )
            fig.update_traces(
                textposition="inside", textinfo="percent+label",
                marker=dict(line=dict(color="#302b63", width=2)),
            )
            fig.update_layout(**PLOTLY_LAYOUT, title="Overall Sentiment Distribution")
            st.plotly_chart(fig, use_container_width=True)

        with col_s2:
            # Sentiment by user
            user_sent = nlp_analysis.sentiment_by_user(sentiment_df)
            fig2 = px.bar(
                user_sent, x="author", y="avg_sentiment",
                color="avg_sentiment",
                color_continuous_scale=["#ef4444","#eab308","#22c55e"],
                labels={"avg_sentiment": "Avg Sentiment Score", "author": "User"},
            )
            fig2.update_layout(**PLOTLY_LAYOUT, title="Average Sentiment by User")
            st.plotly_chart(fig2, use_container_width=True)

        # Sentiment over time
        st.markdown("### 📈 Sentiment Trend Over Time")
        sent_time = (
            sentiment_df.groupby("date")["compound"]
            .mean().reset_index().rename(columns={"compound": "avg_sentiment"})
        )
        fig3 = px.line(
            sent_time, x="date", y="avg_sentiment",
            color_discrete_sequence=["#a78bfa"],
            labels={"avg_sentiment": "Sentiment Score", "date": "Date"},
        )
        fig3.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.3)")
        fig3.update_traces(line=dict(width=2))
        fig3.update_layout(**PLOTLY_LAYOUT, title="Daily Average Sentiment Score")
        st.plotly_chart(fig3, use_container_width=True)

        # Sample messages by sentiment
        st.markdown("### 🔎 Sample Messages by Sentiment")
        sent_filter = st.selectbox("Select sentiment", ["Positive","Negative","Neutral"])
        sample = sentiment_df[sentiment_df["sentiment_label"] == sent_filter][["author","message","compound"]].head(8)
        st.dataframe(sample, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 7 – ML Models
# ══════════════════════════════════════════════════════════════════════════════
with tabs[6]:
    st.markdown("## 🤖 Machine Learning Models")

    ml_tab1, ml_tab2 = st.tabs(["🔍 Spam Detection", "⏰ Active User Predictor"])

    # ── Spam Detector ──────────────────────────────────────────────────────
    with ml_tab1:
        st.markdown("### 📨 Spam vs Ham Classifier")
        st.markdown("*TF-IDF vectorizer + Naive Bayes / Logistic Regression pipeline trained on the chat data.*")

        col_sp1, col_sp2 = st.columns([2, 1])
        with col_sp2:
            model_choice = st.radio("Classifier", ["Naive Bayes", "Logistic Regression"])

        model_key = "nb" if model_choice == "Naive Bayes" else "lr"

        with st.spinner("Training spam classifier..."):
            spam_pipeline, spam_metrics = ml_models.train_spam_classifier(filtered_df, model_type=model_key)

        if spam_pipeline is None:
            st.error(f"Training failed: {spam_metrics.get('error','Unknown error')}")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("✅ Accuracy", f"{spam_metrics['accuracy']*100:.1f}%")
            c2.metric("📩 Ham Messages", spam_metrics["ham_count"])
            c3.metric("🚨 Spam Messages", spam_metrics["spam_count"])

            # Confusion matrix
            st.markdown("#### Confusion Matrix")
            cm = np.array(spam_metrics["confusion_matrix"])
            labels = spam_metrics["classes"]
            fig = go.Figure(data=go.Heatmap(
                z=cm, x=labels, y=labels,
                colorscale="Purples", showscale=False,
                text=cm, texttemplate="%{text}",
                textfont=dict(size=18, color="white"),
            ))
            fig.update_layout(
                **PLOTLY_LAYOUT,
                title="Confusion Matrix",
                xaxis_title="Predicted", yaxis_title="Actual",
                height=350, width=400,
            )
            col_sp_cm, _ = st.columns([1, 1])
            with col_sp_cm:
                st.plotly_chart(fig, use_container_width=True)

            # Live predictor
            st.markdown("#### 🧪 Test the Classifier")
            test_msg = st.text_input("Enter a message to classify:", placeholder="Win a free iPhone! Click here now...")
            if test_msg:
                pred = ml_models.predict_spam(spam_pipeline, [test_msg])[0]
                color = "#ef4444" if pred == "spam" else "#22c55e"
                emoji_icon = "🚨" if pred == "spam" else "✅"
                st.markdown(f"""
                <div class='highlight-box' style='border-color:{color}; background:rgba({"239,68,68" if pred=="spam" else "34,197,94"},0.1);'>
                    <b style='font-size:1.3rem;'>{emoji_icon} Prediction: <span style='color:{color};'>{pred.upper()}</span></b>
                </div>
                """, unsafe_allow_html=True)

    # ── Active User Predictor ───────────────────────────────────────────────
    with ml_tab2:
        st.markdown("### ⏰ Active User Predictor")
        st.markdown("*Random Forest classifier that predicts which user is most likely to message at a given time.*")

        with st.spinner("Training active user model..."):
            rf_model, rf_metrics, rf_le = ml_models.train_active_user_predictor(filtered_df)

        if rf_model is None:
            st.error(f"Training failed: {rf_metrics.get('error','Unknown error')}")
        else:
            c1, c2 = st.columns(2)
            c1.metric("✅ Accuracy", f"{rf_metrics['accuracy']*100:.1f}%")
            c2.metric("👥 Users Modelled", len(rf_metrics["classes"]))

            # Feature importance
            fi = rf_metrics["feature_importances"]
            fig = px.bar(
                x=list(fi.keys()), y=list(fi.values()),
                color=list(fi.values()), color_continuous_scale="Purples",
                labels={"x": "Feature", "y": "Importance"},
            )
            fig.update_layout(**PLOTLY_LAYOUT, title="Feature Importance")
            st.plotly_chart(fig, use_container_width=True)

            # Predictor widget
            st.markdown("#### 🕐 Predict Active User")
            col_r1, col_r2 = st.columns(2)
            with col_r1:
                pred_hour = st.slider("Hour of Day", 0, 23, 12)
            with col_r2:
                pred_day = st.selectbox("Day of Week", [
                    "Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"
                ])
            if st.button("🔮 Predict", key="predict_user"):
                pred_user = ml_models.predict_active_user(rf_model, rf_le, pred_hour, pred_day)
                st.markdown(f"""
                <div class='highlight-box'>
                    <b>🔮 Most likely to message at {pred_hour:02d}:00 on {pred_day}:</b>
                    <span style='color:#a78bfa; font-size:1.3rem;'> {pred_user}</span>
                </div>
                """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 8 – Topics
# ══════════════════════════════════════════════════════════════════════════════
with tabs[7]:
    st.markdown("## 🔍 Topic Modelling (LDA)")
    st.markdown("*Latent Dirichlet Allocation discovers hidden topics in the conversations.*")

    col_lda1, col_lda2 = st.columns([1, 2])
    with col_lda1:
        num_topics = st.slider("Number of Topics", 2, 8, 4)

    with st.spinner("Running LDA topic modelling..."):
        topics = nlp_analysis.run_lda(filtered_df, num_topics=num_topics)

    if not topics:
        st.warning("Not enough text data for topic modeling. Try uploading a larger chat file.")
    else:
        st.success(f"Discovered **{len(topics)}** topics from your chat 🎉")

        # Show topics as cards
        topic_cols = st.columns(min(len(topics), 2))
        topic_colors = ["#7c3aed","#db2777","#059669","#d97706","#dc2626","#0284c7","#7c3aed","#16a34a"]

        for i, (topic_id, words) in enumerate(topics):
            col = topic_cols[i % 2]
            with col:
                word_str = " · ".join([f"**{w}** ({s:.3f})" for w, s in words])
                color = topic_colors[i % len(topic_colors)]
                st.markdown(f"""
                <div style='
                    background: rgba(255,255,255,0.06);
                    border: 1px solid {color}55;
                    border-left: 4px solid {color};
                    border-radius: 12px;
                    padding: 1rem 1.2rem;
                    margin: 0.5rem 0;
                '>
                    <b style='color:{color}; font-size:1rem;'>🏷️ Topic {topic_id + 1}</b>
                    <br><small style='color:rgba(255,255,255,0.7);'>{" · ".join([w for w, _ in words])}</small>
                    <br><br>
                    <div style='display:flex; flex-wrap:wrap; gap:0.4rem;'>
                """ + "".join([
                    f"<span style='background:{color}22; border:1px solid {color}66; border-radius:20px; padding:2px 10px; font-size:0.8rem; color:#e2e8f0;'>{w}</span>"
                    for w, _ in words
                ]) + """
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # Word weight chart for first topic
        st.markdown("### 📊 Word Weights – Topic 1")
        first_topic_words = pd.DataFrame(topics[0][1], columns=["Word", "Weight"])
        fig = px.bar(
            first_topic_words, x="Weight", y="Word", orientation="h",
            color="Weight", color_continuous_scale="Purples",
        )
        fig.update_layout(**PLOTLY_LAYOUT, title="Top Words in Topic 1")
        apply_axis_style(fig, reverse_y=True)
        st.plotly_chart(fig, use_container_width=True)
