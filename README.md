# YouTube Video Summarizer

A complete transcript-based YouTube summarizer built with Streamlit, FastAPI, LangChain, Hugging Face, FAISS, and `youtube-transcript-api`.

Users paste a YouTube link and get a clean summary. After the summary is created, they can ask follow-up questions from the same video transcript using RAG.

## Features

- Paste a YouTube URL or 11-character video ID
- Fetch captions/transcript automatically
- Generate short, medium, or detailed summaries
- Watch the video inside the app
- Ask questions from the transcript using FAISS retrieval
- Hugging Face text-generation model for summaries and answers
- Hugging Face embedding model for vector search
- Optional FastAPI backend with `/summarize` and `/chat` endpoints
- In-memory transcript and vector index cache

## Project Structure

```text
.
|-- api.py                  # FastAPI API
|-- streamlit_app.py        # Streamlit UI
|-- youtube_rag.py          # Transcript, summary, and RAG logic
|-- requirements.txt        # Python dependencies
|-- .env.example            # Environment variable template
`-- rag_using_langchain.ipynb
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and add your Hugging Face token:

```text
HUGGINGFACEHUB_API_TOKEN="your_huggingface_token_here"
HF_TEXT_MODEL="HuggingFaceH4/zephyr-7b-beta"
HF_EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"
YOUTUBE_LANGUAGES="en,en-US,en-GB,hi"
```

You can create a token from your Hugging Face account settings. The token must have permission to call hosted inference providers.

## Run The Streamlit App

```powershell
python -m streamlit run streamlit_app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## Run The FastAPI Backend

```powershell
python -m uvicorn api:app --reload
```

API docs:

```text
http://127.0.0.1:8000/docs
```

## API Examples

Summarize a video:

```http
POST /summarize
```

```json
{
  "youtube_link": "https://www.youtube.com/watch?v=Gfr50f6ZBvo",
  "summary_length": "medium",
  "refresh": false
}
```

Ask a question:

```http
POST /chat
```

```json
{
  "youtube_link": "https://www.youtube.com/watch?v=Gfr50f6ZBvo",
  "question": "What are the main ideas in this video?"
}
```

## Notes

- The video must have captions or an available transcript.
- Summary generation uses a Hugging Face text-generation model.
- Follow-up chat uses Hugging Face embeddings and FAISS.
- Cached transcripts and vector indexes are stored in memory while the app is running.


## Output Screenshot

<img width="1440" height="1050" alt="actual_youtube_output" src="https://github.com/user-attachments/assets/5f363137-8c98-4267-9592-d2eaa1d26a52" />






