from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from youtube_rag import YouTubeRAGChatbot, YouTubeRAGError


app = FastAPI(title="YouTube RAG Chatbot", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

chatbot: YouTubeRAGChatbot | None = None


class VideoRequest(BaseModel):
    youtube_link: str = Field(..., examples=["https://www.youtube.com/watch?v=Gfr50f6ZBvo"])
    refresh: bool = False
    summary_length: Literal["short", "medium", "detailed"] = "medium"


class ChatRequest(BaseModel):
    youtube_link: str
    question: str = Field(..., examples=["What are the main points in this video?"])


def get_chatbot() -> YouTubeRAGChatbot:
    global chatbot
    if chatbot is None:
        chatbot = YouTubeRAGChatbot()
    return chatbot


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "YouTube RAG Chatbot API is running."}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/summarize")
def summarize_video(request: VideoRequest) -> dict[str, str]:
    try:
        assistant = get_chatbot()
        return assistant.summarize(
            request.youtube_link,
            refresh=request.refresh,
            summary_length=request.summary_length,
        )
    except YouTubeRAGError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {exc}") from exc


@app.post("/chat")
def chat_with_video(request: ChatRequest) -> dict[str, str]:
    try:
        assistant = get_chatbot()
        return assistant.ask(request.youtube_link, request.question)
    except YouTubeRAGError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {exc}") from exc
