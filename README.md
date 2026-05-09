# 🎬 CineAI - Movie Recommendation System

An AI-powered movie recommendation web app built with Python and Streamlit.

## How it works
- Uses **TF-IDF Vectorization** on movie overviews, genres, and keywords
- Computes **Cosine Similarity** between 4800+ movies
- Returns top 5 most similar movies with similarity scores

## Tech Stack
- Python, Pandas, NumPy
- Scikit-Learn (TF-IDF, Cosine Similarity)
- Streamlit (Web UI)

## Dataset
TMDB 5000 Movies Dataset from Kaggle

## Run Locally
pip install -r requirements.txt
streamlit run app.py