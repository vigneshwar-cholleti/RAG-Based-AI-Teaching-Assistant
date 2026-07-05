# RAG Based AI Teaching Assistant


A **RAG-based AI Teaching Assistant** that lets users ask questions about a course and get answers to their queries. 

Instead of feeding entire course transcripts into an LLM—which would be slow, inefficient, and expensive—this system uses **Retrieval-Augmented Generation (RAG)**. It breaks down the video lectures into small, searchable text chunks, searches for only the most relevant snippets matching the user's question, and feeds just those specific pieces to the LLM to get an accurate, instant response.


---

## 🚀 Features

- Convert course videos to MP3 using `ffmpeg`
- Transcribe and translate videos from Hindi to English using OpenAI Whisper (`large-v2`)
- Merge transcript chunks sequentially for better semantic context retention
- Generate dense vector embeddings using Ollama's local `bge-m3` model
- Perform fast semantic search using Cosine Similarity via `scikit-learn`
- Generate context-aware prompts with direct metadata injection (timestamps, titles)
- Query a local `Llama 3.2` LLM model using retrieved context chunks

---

## 📂 Project Structure

```text
.
├── audios/                 # Extracted audio tracks (.mp3)
├── videos/                 # Source video lectures (.mp4, .webm, etc.)
├── jsons/                  # Raw transcript segments from Whisper
├── newjsons/               # Merged, context-optimized transcript chunks
├── embeddings.joblib       # Serialized vector database (Pandas DataFrame)
├── video_to_mp3.py         # Step 1: Extracts audio using ffmpeg
├── mp3_to_json.py          # Step 2: Speech-to-text translation via Whisper
├── merge_chunks.py         # Step 3: Optimizes context windows by merging chunks
├── preprocess_json.py      # Step 4: Generates chunk embeddings using bge-m3
└── process_incoming.py     # Step 5: Handles query, similarity search, and LLM inference
```

---

## 🛠️ Prerequisites & Installation

### 1. System Dependencies

Ensure you have **FFmpeg** installed on your machine and configured in your system's **PATH** environment variable.

**Windows (using Winget)**

```bash
winget install Gyan.FFmpeg
```

**Linux (Ubuntu)**

```bash
sudo apt update
sudo apt install ffmpeg
```

To verify the installation, run:

```bash
ffmpeg -version
```

---

### 2. Local Models Setup (Ollama)

Download and install **Ollama**.

Start the Ollama service and pull the required models:

```bash
ollama pull bge-m3
ollama pull llama3.2
```

---

### 3. Clone the Repository

- Clone or download this repository from GitHub and navigate to the project folder.

- Once inside the project directory, install the required Python dependencies

---

### 4. 📦 Install Python Dependencies (`requirements.txt`)
Install all the required Python packages using:

```bash
pip install -r requirements.txt
```

---

# 🏃‍♂️ How to Use this RAG-Based AI Teaching Assistant

## Step 1 - Collect Videos

Move all your course lecture videos into the `videos/` folder.

---

## Step 2 - Convert Videos to MP3

Extract the audio from all videos by running:

```bash
python video_to_mp3.py
```

This script uses **FFmpeg** to convert every video into an MP3 file and stores the generated audio files inside the `audios/` folder.

---

## Step 3 - Generate Transcript JSON Files

Run:

```bash
python mp3_to_json.py
```

This script uses **OpenAI Whisper** to transcribe each MP3 file into English text and generates transcript JSON files.

Each transcript contains:

- Video Number
- Video Title
- Start Timestamp
- End Timestamp
- Transcript Text

---

## Step 4 - Merge Transcript Chunks

Run:

```bash
python merge_chunks.py
```

Whisper generates relatively small transcript segments.

This script combines consecutive transcript segments into larger, context-rich chunks and stores the merged files inside the `newjsons/` folder.

This improves semantic search by providing embeddings with better contextual information.

---

## Step 5 - Generate Embeddings (Converts the text into Vectors)

Run:

```bash
python preprocess_json.py
```

This script reads the merged transcript files from the `newjsons/` folder, generates embeddings for every chunk, and stores the processed data as a Joblib file.

---

## Step 6 - Ask Questions

Run:

```bash
python process_incoming.py
```

The script performs the following steps:

1. Loads the generated embeddings.
2. Converts the user query into a vector embedding.
3. Retrieves the most relevant transcript chunks using cosine similarity.
4. Creates a prompt using the retrieved context.
5. Sends the prompt to the LLM.
6. Displays the generated response.

---



# 📌 Important Notes

This project was developed using a specific set of course videos. Since your videos may have a different naming format, the preprocessing scripts may not work directly. To use your own videos, follow the instructions below and maintain the same preprocessing pipeline.

To use this project with your own videos:

- Rename your videos to follow the naming convention below:

```text
<video_title> ｜ <course_name> - #<video_number> [...].<extension>
```

Example:

```text
Error Handling in Python ｜ Ultimate Python Course - #026 [...].webm
```

- Use leading zeros for video numbers (e.g., `#001`, `#002`, ..., `#100`) to maintain the correct processing order.

- Place the videos inside the `videos/` folder and follow the preprocessing steps described above.

After completing the preprocessing pipeline, you can use `process_incoming.py` to ask questions about your course content.