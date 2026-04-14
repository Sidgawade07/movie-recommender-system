import streamlit as st
import pandas as pd
import pickle
from src.data_loader import load_data

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="🎬 Movie Recommender", layout="wide")

# -----------------------------
# Styling
# -----------------------------
st.markdown("""
<style>
body {
    background-color: #111;
}
.card {
    padding:15px;
    border-radius:15px;
    background-color:#1f2937;
    color:white;
    text-align:center;
    margin-bottom:10px;
}
</style>
""", unsafe_allow_html=True)

st.title("🎬 Movie Recommendation System")
st.markdown("### ⚡ Fast Recommendation will get Here")

# -----------------------------
# Load Data
# -----------------------------
@st.cache_data
def get_data():
    return load_data()

data, movies = get_data()

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# Fast lookup
movie_dict = dict(zip(movies['movieId'], movies['title']))

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.header("⚙️ Controls")
user_id = st.sidebar.number_input("Enter User ID", min_value=1, step=1)

# -----------------------------
# Dashboard Stats
# -----------------------------
col1, col2, col3 = st.columns(3)

col1.metric("👥 Users", data['userId'].nunique())
col2.metric("🎬 Movies", data['movieId'].nunique())
col3.metric("⭐ Ratings", len(data))

# -----------------------------
# User Data
# -----------------------------
user_data = data[data['userId'] == user_id]

# -----------------------------
# User Dashboard
# -----------------------------
st.subheader("👤 User Dashboard")
st.write(f"User {user_id} rated **{len(user_data)} movies**")

# -----------------------------
# Rating Distribution
# -----------------------------
st.subheader("📊 User Rating Distribution")

if not user_data.empty:
    st.bar_chart(user_data['rating'].value_counts().sort_index())
else:
    st.warning("No data for this user")

# -----------------------------
# Watched Movies
# -----------------------------
st.subheader("📜 Recently Watched Movies")

if not user_data.empty:
    merged = pd.merge(user_data, movies, on="movieId")

    # auto-detect title column
    title_col = [col for col in merged.columns if "title" in col.lower()]

    if len(title_col) > 0:
        title_col = title_col[0]
    else:
        title_col = merged.columns[1]  # fallback

    watched = merged[[title_col, 'rating']]
    watched.columns = ['title', 'rating']
    for i, row in watched.head(6).iterrows():
        st.write(f"🎬 {row['title']} | ⭐ {row['rating']}")
# -----------------------------
# Search Feature
# -----------------------------
st.subheader("🔍 Search Movies")

search = st.text_input("Search movie...")

if search:
    results = movies[movies['title'].str.contains(search, case=False)]

    for title in results.head(5)['title']:
        st.write(f"🎬 {title}")

# -----------------------------
# Cached Recommendation Function
# -----------------------------
@st.cache_data
def get_recommendations(user_id, data, _model):
    user_data = data[data['userId'] == user_id]
    seen = user_data['movieId'].tolist()

    all_movies = data['movieId'].unique()
    unseen = list(set(all_movies) - set(seen))

    preds = []

    for movie in unseen[:50]:
        rating = _model.predict([[user_id, movie]])[0]
        preds.append((movie, rating))

    preds.sort(key=lambda x: x[1], reverse=True)
    return preds[:6]
# -----------------------------
# Recommendation Section
# -----------------------------
st.subheader(f"🎯 Recommended Movies for User {user_id}")

if st.button("Get Recommendations"):

    with st.spinner("Generating recommendations... 🎬"):

        # Cold Start
        if user_data.empty:
            st.warning("New user! Showing popular movies.")

            top_movies = data.groupby('title')['rating'].mean().sort_values(ascending=False).head(6)

            cols = st.columns(3)

            for i, (movie, rating) in enumerate(top_movies.items()):
                with cols[i % 3]:
                    st.markdown(f"""
                    <div class="card">
                        <h4>🎬 {movie}</h4>
                        <p>⭐ {round(rating,2)}</p>
                    </div>
                    """, unsafe_allow_html=True)

        else:
            preds = get_recommendations(user_id, data, model)

            cols = st.columns(3)

            for i, (m, r) in enumerate(preds):
                with cols[i % 3]:
                    st.markdown(f"""
                    <div class="card">
                        <h4>🎬 {movie_dict[m]}</h4>
                        <p>⭐ {round(r,2)}</p>
                    </div>
                    """, unsafe_allow_html=True)

# -----------------------------
# Top Movies
# -----------------------------
st.subheader("🔥 Top Rated Movies")

top_movies = data.groupby('title')['rating'].mean().sort_values(ascending=False).head(5)

for movie, rating in top_movies.items():
    st.write(f"🎥 {movie} ⭐ {round(rating,2)}")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.markdown("👨‍💻 Developed for DSBDA Mini Project")