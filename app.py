import streamlit as st
import pandas as pd
import ast
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import time

# ---- Page Config ----
st.set_page_config(page_title="CineAI", page_icon="🎬", layout="wide")

# ---- Custom CSS ----
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        color: #ffffff;
    }
    .main-title {
        text-align: center;
        font-size: 3.5rem;
        font-weight: 900;
        background: linear-gradient(90deg, #a78bfa, #60a5fa, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
        padding-top: 1rem;
    }
    .subtitle {
        text-align: center;
        color: #94a3b8;
        font-size: 1.05rem;
        margin-bottom: 2rem;
    }
    .movie-card {
        background: linear-gradient(135deg, rgba(255,255,255,0.07), rgba(255,255,255,0.02));
        border: 1px solid rgba(167, 139, 250, 0.25);
        border-radius: 20px;
        padding: 1.2rem;
        margin-bottom: 1rem;
        backdrop-filter: blur(10px);
    }
    .poster-box {
        background: linear-gradient(135deg, #1e1b4b, #312e81);
        border-radius: 12px;
        width: 100%;
        height: 160px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 10px;
        border: 1px solid rgba(167,139,250,0.2);
    }
    .poster-emoji {
        font-size: 2.5rem;
        margin-bottom: 0.3rem;
    }
    .poster-title {
        color: #e2e8f0;
        font-size: 0.78rem;
        font-weight: 600;
        line-height: 1.3;
    }
    .movie-rank {
        font-size: 0.7rem;
        color: #a78bfa;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 0.3rem;
    }
    .movie-name {
        font-size: 1.05rem;
        font-weight: 700;
        color: #f1f5f9;
        margin-bottom: 0.5rem;
        line-height: 1.3;
    }
    .badge {
        background: rgba(167, 139, 250, 0.15);
        border: 1px solid rgba(167, 139, 250, 0.3);
        color: #c4b5fd;
        padding: 2px 8px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 500;
        margin-right: 4px;
        display: inline-block;
        margin-bottom: 4px;
    }
    .rating-badge {
        background: rgba(250, 204, 21, 0.15);
        border: 1px solid rgba(250, 204, 21, 0.3);
        color: #fde68a;
        padding: 2px 8px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 4px;
    }
    .similarity-label {
        color: #94a3b8;
        font-size: 0.72rem;
        margin-top: 0.5rem;
        margin-bottom: 0.2rem;
    }
    .stButton > button {
        background: linear-gradient(90deg, #7c3aed, #2563eb);
        color: white;
        border: none;
        padding: 0.6rem 2rem;
        border-radius: 12px;
        font-weight: 700;
        font-size: 1rem;
        width: 100%;
        margin-top: 0.5rem;
    }
    .divider {
        border: none;
        border-top: 1px solid rgba(255,255,255,0.08);
        margin: 1.5rem 0;
    }
    .results-header {
        color: #94a3b8;
        font-size: 0.85rem;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 1.2rem;
        text-align: center;
    }
    .search-hint {
        color: #64748b;
        font-size: 0.8rem;
        text-align: center;
        margin-top: -1rem;
        margin-bottom: 1rem;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ---- Load and Process Data ----
@st.cache_data
def load_data():
    df = pd.read_csv('archive (4)/tmdb_5000_movies.csv')
    df = df[['title', 'overview', 'genres', 'keywords', 'vote_average']].copy()
    df.dropna(subset=['overview'], inplace=True)

    def extract_names(text):
        try:
            items = ast.literal_eval(text)
            return [i['name'] for i in items]
        except:
            return []

    def extract_for_model(text):
        try:
            items = ast.literal_eval(text)
            return ' '.join([i['name'].replace(' ', '') for i in items])
        except:
            return ''

    df['genres_list'] = df['genres'].apply(extract_names)
    df['genres_clean'] = df['genres'].apply(extract_for_model)
    df['keywords_clean'] = df['keywords'].apply(extract_for_model)
    df['combined'] = (df['overview'] + ' ' + df['genres_clean'] + ' ' + df['keywords_clean'])

    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['combined'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    df = df.reset_index(drop=True)
    indices = pd.Series(df.index, index=df['title'])

    return df, cosine_sim, indices


df, cosine_sim, indices = load_data()


# ---- Recommend Function ----
def recommend(title, n=5):
    if title not in indices:
        return [], []
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:n+1]
    movie_indices = [i[0] for i in sim_scores]
    scores = [round(i[1] * 100, 1) for i in sim_scores]
    results = df.iloc[movie_indices][['title', 'vote_average', 'genres_list']].copy()
    return results, scores


# ---- UI ----
st.markdown('<div class="main-title">🎬 CineAI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered movie recommendations using content similarity</div>', unsafe_allow_html=True)
st.markdown('<hr class="divider">', unsafe_allow_html=True)

# Search bar
search_query = st.text_input("🔍  Search for a movie:", placeholder="e.g. Inception, Avatar, The Dark Knight...")
st.markdown('<div class="search-hint">Type at least 2 characters to filter results</div>', unsafe_allow_html=True)

# Filter movie list based on search
movie_list = sorted(df['title'].tolist())
if search_query and len(search_query) >= 2:
    filtered = [m for m in movie_list if search_query.lower() in m.lower()]
else:
    filtered = movie_list

if filtered:
    selected_movie = st.selectbox("🎥  Select a movie:", filtered)
else:
    st.warning("No movies found. Try a different search.")
    selected_movie = None

if selected_movie and st.button("✨  Get Recommendations"):
    with st.spinner("🤖 AI is finding the best matches for you..."):
        time.sleep(1.2)
        results, scores = recommend(selected_movie)

    if len(results) == 0:
        st.error("Movie not found. Try another title.")
    else:
        st.markdown('<hr class="divider">', unsafe_allow_html=True)
        st.markdown(f'<div class="results-header">✦ Top 5 picks similar to "{selected_movie}" ✦</div>', unsafe_allow_html=True)

        cols = st.columns(5)
        emojis = ["🎬", "🍿", "🎭", "🌟", "🎥"]

        for rank, ((_, row), score, col, emoji) in enumerate(zip(results.iterrows(), scores, cols, emojis), 1):
            genres = row['genres_list']
            genre_badges = ''.join([f'<span class="badge">{g}</span>' for g in genres[:3]]) if genres else '<span class="badge">N/A</span>'
            rating = row['vote_average']

            with col:
                st.markdown(f"""
                <div class="movie-card">
                    <div class="poster-box">
                        <div class="poster-emoji">{emoji}</div>
                        <div class="poster-title">{row['title']}</div>
                    </div>
                    <br>
                    <div class="movie-rank">#{rank} Match</div>
                    <div class="movie-name">{row['title']}</div>
                    <span class="rating-badge">⭐ {rating}/10</span><br>
                    {genre_badges}
                    <div class="similarity-label">AI Similarity Score</div>
                </div>
                """, unsafe_allow_html=True)
                st.progress(int(score))