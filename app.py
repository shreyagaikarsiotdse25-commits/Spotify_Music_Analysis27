
import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Spotify Music Analysis",
    page_icon="🎵",
    layout="wide"
)

st.title("🎵 Spotify Music Analysis")
st.write("Predict Spotify song popularity using Regression Models")

# -----------------------------
# Load Models
# -----------------------------
with open("linear_model.pkl", "rb") as file:
    linear_model = pickle.load(file)

with open("polynomial_model.pkl", "rb") as file:
    polynomial_model = pickle.load(file)

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.header("Song Features")

danceability = st.sidebar.slider(
    "Danceability",
    min_value=0.0,
    max_value=1.0,
    value=0.5
)

# -----------------------------
# Prediction
# -----------------------------
if st.sidebar.button("Predict Popularity"):

    input_data = pd.DataFrame({
        "Danceability": [danceability]
    })

    # Linear Regression Prediction
    linear_prediction = linear_model.predict(input_data)[0]

    # Polynomial Regression Prediction
    polynomial_prediction = polynomial_model.predict(input_data)[0]

    st.subheader("🎯 Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Linear Regression",
            f"{linear_prediction:.2f}"
        )

    with col2:
        st.metric(
            "Polynomial Regression",
            f"{polynomial_prediction:.2f}"
        )

# -----------------------------
# Dataset Analysis
# -----------------------------
st.subheader("📊 Spotify Dataset")

# Automatically load CSV
df = pd.read_csv("spotify.csv")

# Dataset Preview
st.write("Dataset Preview")
st.dataframe(df.head(10))

# Dataset Shape
st.write("Dataset Shape:", df.shape)

# -----------------------------
# Top 10 Popular Songs
# -----------------------------
if "Stream" in df.columns and "Track" in df.columns:

    st.subheader("🔥 Top 10 Popular Songs")

    top_songs = df.sort_values(
        "Stream",
        ascending=False
    ).head(10)

    st.dataframe(
        top_songs[["Track", "Stream"]]
    )

    # Graph
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.barh(
        top_songs["Track"],
        top_songs["Stream"]
    )

    ax.set_xlabel("Stream Count")
    ax.set_ylabel("Song")
    ax.set_title("Top 10 Songs by Stream Count")

    ax.invert_yaxis()

    st.pyplot(fig)

# -----------------------------
# Top 10 Artists
# -----------------------------
if "Artist" in df.columns:

    st.subheader("🎤 Top 10 Artists")

    top_artists = (
        df["Artist"]
        .value_counts()
        .head(10)
    )

    st.bar_chart(top_artists)

# -----------------------------
# Dataset Statistics
# -----------------------------
st.subheader("📈 Dataset Statistics")

st.dataframe(df.describe())
st.success("NEW APP.PY IS RUNNING")

