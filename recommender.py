import pandas as pd
import ast
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load data
df = pd.read_csv('archive (4)/tmdb_5000_movies.csv')

# Keep only useful columns
df = df[['title', 'overview', 'genres', 'keywords', 'vote_average']].copy()

# Drop rows where overview is missing
df.dropna(subset=['overview'], inplace=True)

# Extract genre names from JSON-like string
def extract_names(text):
    try:
        items = ast.literal_eval(text)
        return ' '.join([i['name'].replace(' ', '') for i in items])
    except:
        return ''

df['genres_clean'] = df['genres'].apply(extract_names)
df['keywords_clean'] = df['keywords'].apply(extract_names)

# Combine overview + genres + keywords into one text column
df['combined'] = df['overview'] + ' ' + df['genres_clean'] + ' ' + df['keywords_clean']

# Build TF-IDF matrix
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['combined'])

# Compute cosine similarity
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Reset index
df = df.reset_index(drop=True)
indices = pd.Series(df.index, index=df['title'])

# Recommendation function
def recommend(title, n=5):
    if title not in indices:
        return f"Movie '{title}' not found in dataset."
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:n+1]
    movie_indices = [i[0] for i in sim_scores]
    return df['title'].iloc[movie_indices].tolist()

# Test it
print(recommend('The Dark Knight'))
print(recommend('Avatar'))
print(recommend('The Avengers'))