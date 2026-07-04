import requests
import os 
import json
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import joblib

def create_embeddings(text_list): # Using Ollama's "bge-m3" model to convert the text chunks into Vectors
    r = requests.post("http://localhost:11434/api/embed", json={
        "model" : "bge-m3",
        "input" : text_list
    })
    embedding = r.json()['embeddings']
    return embedding


jsons = os.listdir("newjsons") # List all the jsons
my_dicts = []
chunk_id = 0

for json_file in jsons:
    with open(f"newjsons/{json_file}") as f:
        content = json.load(f)
    print(f"Creating embeddings for {json_file}")
    embeddings = create_embeddings([c["text"] for c in content["chunks"]])

    for i, chunk in enumerate(content["chunks"]):
        chunk["chunk_id"] = chunk_id
        chunk["embedding"] = embeddings[i]
        chunk_id += 1
        my_dicts.append(chunk)
    #     if (i==5): # Reading only First 6 chunks for making the process fast while building the project.
    #         break
    # break

df = pd.DataFrame.from_records(my_dicts)
# Save the DataFrame 
joblib.dump(df, "embeddings.joblib")
