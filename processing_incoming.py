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

prompt = f'''
You are an AI assistant for the Sigma Web Development Course. You are given subtitle chunks retrieved from the course.
Each chunk contains:
- Video title
- Video number
- Start timestamp (seconds)
- End timestamp (seconds)
- Subtitle text

Retrieved Chunks:
{new_df[["title", "number", "start", "end", "text"]].to_json()}

User Question:
"{incoming_query}"

Instructions:
Answer ONLY using the retrieved subtitle chunks.

If the answer exists:
- Mention the video number and title.
- Mention the relevant timestamps.
- Briefly explain what is covered at each timestamp.
- Guide the user to the most relevant timestamp to start watching.
- If multiple chunks are relevant, combine them into one answer.
- Do not invent information that is not present in the subtitles.

If the answer cannot be found in the retrieved chunks:
- Say that the information is not available in the retrieved course content.

If the user asks something unrelated to this course:
- Politely say that you can only answer questions related to the Sigma Web Development Course.

Respond in a clear and student-friendly manner.
'''

with open("prompt.txt", "w") as f:
    f.write(prompt)

# print(new_df[["number", "title", "text"]])

# for index, item in new_df.iterrows():
#     print(index, item["title"], item["number"], item["text"], item["start"], item["end"])
