import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import requests
import joblib

def create_embeddings(text_list): # Using Ollama's "bge-m3" model to convert the text chunks into Vectors
    r = requests.post("http://localhost:11434/api/embed", json={
        "model" : "bge-m3",
        "input" : text_list
    })
    embedding = r.json()['embeddings']
    return embedding

df = joblib.load("embeddings.joblib")

incoming_query = input("Ask the Question: ")
question_embedding = create_embeddings([incoming_query])[0]


''' Finding similarities of question_embedding with other embeddings '''
# print(np.vstack(df["embedding"].values))
# print(np.vstack(df["embedding"]).shape)
similarities = cosine_similarity(np.vstack(df["embedding"]), [question_embedding]).flatten()

top_results = 5
max_indx = similarities.argsort()[::-1][0:top_results]
# print(max_indx)
new_df = df.loc[max_indx]

# print(new_df[["number", "title", "text"]])

for index, item in new_df.iterrows():
    print(index, item["title"], item["number"], item["text"], item["start"], item["end"])