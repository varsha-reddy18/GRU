
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import streamlit as st

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="AG News Classification",
    page_icon="📰",
    layout="wide"
)

# ==================================================
# PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR /
    "data" /
    "ag_news_processed.csv"
)

MODELS_DIR = (
    BASE_DIR /
    "models"
)

# ==================================================
# LOAD CSS
# ==================================================

with open(
    BASE_DIR / "style.css"
) as f:

    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )

# ==================================================
# LOAD FILES
# ==================================================

model = load_model(
    MODELS_DIR /
    "gru_model.keras"
)

tokenizer = pickle.load(
    open(
        MODELS_DIR /
        "tokenizer.pkl",
        "rb"
    )
)

encoder = pickle.load(
    open(
        MODELS_DIR /
        "label_encoder.pkl",
        "rb"
    )
)

df = pd.read_csv(
    DATA_PATH
)

# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("📰 AG News Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Dataset Overview",
        "Dataset Preview",
        "Category Analysis",
        "News Classification"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    """
    GRU Based News Classification

    Categories:
    • World
    • Sports
    • Business
    • Sci/Tech
    """
)

# ==================================================
# HEADER
# ==================================================

st.markdown(
"""
<div class='main-header'>
<h1>📰 AG News Classification Dashboard</h1>
<p>GRU Based Deep Learning News Categorization System</p>
</div>
""",
unsafe_allow_html=True
)

# ==================================================
# HOME
# ==================================================

if page == "Home":

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Articles",
            len(df)
        )

    with col2:
        st.metric(
            "Categories",
            df["category"].nunique()
        )

    with col3:
        st.metric(
            "Average Length",
            round(
                df["article_length"].mean()
            )
        )

    with col4:
        st.metric(
            "Vocabulary Size",
            len(tokenizer.word_index)
        )

    st.markdown("## 📌 Project Overview")

    st.write(
        """
        This application uses a GRU
        (Gated Recurrent Unit) neural
        network to classify news
        articles into:

        • World

        • Sports

        • Business

        • Sci/Tech
        """
    )

# ==================================================
# DATASET OVERVIEW
# ==================================================

elif page == "Dataset Overview":

    st.subheader(
        "📊 Dataset Overview"
    )

    st.write(
        f"Total Articles: {len(df)}"
    )

    st.write(
        f"Categories: {df['category'].nunique()}"
    )

    st.write(
        f"Average Length: {round(df['article_length'].mean())}"
    )

    st.write(
        f"Maximum Length: {df['article_length'].max()}"
    )

# ==================================================
# DATASET PREVIEW
# ==================================================

elif page == "Dataset Preview":

    st.subheader(
        "🔍 Dataset Preview"
    )

    st.dataframe(
        df.head(20),
        use_container_width=True
    )

# ==================================================
# CATEGORY ANALYSIS
# ==================================================

elif page == "Category Analysis":

    st.subheader(
        "📈 Category Distribution"
    )

    st.bar_chart(
        df["category"]
        .value_counts()
    )

    st.subheader(
        "📏 Article Length Analysis"
    )

    st.line_chart(
        df["article_length"]
    )

# ==================================================
# CLASSIFICATION
# ==================================================

elif page == "News Classification":

    st.markdown(
    """
    <div class='prediction-card'>
    <h2>🔮 News Classification</h2>
    </div>
    """,
    unsafe_allow_html=True
    )

    news = st.text_area(
        "Enter News Article",
        height=250,
        placeholder="""
Example:

Apple launched a new AI-powered
iPhone with advanced machine
learning capabilities...
"""
    )

    if st.button(
        "🚀 Classify News"
    ):

        if news.strip() == "":

            st.warning(
                "Please enter a news article."
            )

        else:

            sequence = (
                tokenizer
                .texts_to_sequences(
                    [news]
                )
            )

            padded = pad_sequences(
                sequence,
                maxlen=200,
                padding="post"
            )

            prediction = model.predict(
                padded,
                verbose=0
            )

            class_id = np.argmax(
                prediction
            )

            category = (
                encoder
                .inverse_transform(
                    [class_id]
                )[0]
            )

            confidence = np.max(
                prediction
            )

            st.markdown(
                "## 🎯 Prediction Result"
            )

            st.success(
                f"📰 Category: {category}"
            )

            st.metric(
                "Confidence",
                f"{confidence:.2%}"
            )

            st.progress(
                float(confidence)
            )

            st.subheader(
                "Class Probabilities"
            )

            probabilities = pd.DataFrame(
                {
                    "Category":
                    encoder.classes_,
                    "Probability":
                    prediction[0]
                }
            )

            st.dataframe(
                probabilities,
                use_container_width=True
            )
