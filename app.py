import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import gradio as gr

# Load movie data
df = pd.read_csv("movies.csv")
df.dropna(subset=['overview'], inplace=True)

# Preload model
model = SentenceTransformer("all-MiniLM-L6-v2")
movie_embeddings = model.encode(df['overview'].tolist(), show_progress_bar=True)

# Fetch dummy poster
def fetch_poster(title):
    return f"https://dummyimage.com/200x300/000/fff&text={title[:15].replace(' ', '+')}"

# Recommendation logic
def recommend_movies(user_input):
    input_embedding = model.encode([user_input])
    similarities = cosine_similarity(input_embedding, movie_embeddings)[0]
    top_indices = similarities.argsort()[::-1][:5]
    recommendations = []
    for i in top_indices:
        title = df.iloc[i]["title"]
        overview = df.iloc[i]["overview"]
        poster_url = fetch_poster(title)
        recommendations.append((title, overview, poster_url))
    return recommendations

# Format for Gradio
def format_results(user_input):
    results = recommend_movies(user_input)
    output = ""
    for title, overview, poster in results:
        output += f"**{title}**\n\n{overview}\n\n![{title}]({poster})\n\n"
    return output

iface = gr.Interface(fn=format_results, inputs="text", outputs="markdown", title="Movie Recommender")
iface.launch()
