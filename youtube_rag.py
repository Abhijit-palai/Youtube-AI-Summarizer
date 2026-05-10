import os
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Literal, Optional
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv
from youtube_transcript_api import NoTranscriptFound, TranscriptsDisabled, YouTubeTranscriptApi

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # Older LangChain installs
    from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


load_dotenv()


YOUTUBE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")


@dataclass
class VideoIndex:
    video_id: str
    transcript: str
    documents: List[Document]
    vector_store: FAISS


@dataclass
class VideoTranscript:
    video_id: str
    transcript: str
    documents: List[Document]


class YouTubeRAGError(Exception):
    """Raised when a YouTube video cannot be processed."""


def extract_video_id(youtube_link: str) -> str:
    """Extract a YouTube video ID from normal, shortened, embed, live, or shorts URLs."""
    value = youtube_link.strip()

    if YOUTUBE_ID_PATTERN.match(value):
        return value

    parsed = urlparse(value)
    host = parsed.netloc.lower().replace("www.", "")

    if host in {"youtube.com", "m.youtube.com"}:
        query_id = parse_qs(parsed.query).get("v", [None])[0]
        if query_id and YOUTUBE_ID_PATTERN.match(query_id):
            return query_id

        path_parts = [part for part in parsed.path.split("/") if part]
        if len(path_parts) >= 2 and path_parts[0] in {"embed", "shorts", "live"}:
            candidate = path_parts[1]
            if YOUTUBE_ID_PATTERN.match(candidate):
                return candidate

    if host == "youtu.be":
        candidate = parsed.path.strip("/").split("/")[0]
        if YOUTUBE_ID_PATTERN.match(candidate):
            return candidate

    raise YouTubeRAGError("Please provide a valid YouTube video link or 11-character video ID.")


def _clean_transcript_text(text: str) -> str:
    return " ".join(text.replace("\n", " ").split())


def _snippet_text(snippet: object) -> str:
    if isinstance(snippet, dict):
        return str(snippet.get("text", ""))
    return str(getattr(snippet, "text", ""))


def fetch_transcript(video_id: str, languages: Optional[Iterable[str]] = None) -> str:
    """Fetch captions for a YouTube video and flatten them into plain text."""
    selected_languages = list(languages or os.getenv("YOUTUBE_LANGUAGES", "en,en-US,en-GB,hi").split(","))
    ytt_api = YouTubeTranscriptApi()

    try:
        if hasattr(YouTubeTranscriptApi, "get_transcript"):
            transcript_items = YouTubeTranscriptApi.get_transcript(
                video_id,
                languages=selected_languages,
            )
        else:
            transcript_items = ytt_api.fetch(video_id, languages=selected_languages)
    except NoTranscriptFound:
        if hasattr(YouTubeTranscriptApi, "list_transcripts"):
            transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
        else:
            transcript_list = ytt_api.list(video_id)

        try:
            transcript = transcript_list.find_generated_transcript(selected_languages)
        except NoTranscriptFound:
            transcript = next(iter(transcript_list))
        transcript_items = transcript.fetch()
    except TranscriptsDisabled as exc:
        raise YouTubeRAGError("No captions/transcript are available for this video.") from exc
    except Exception as exc:
        raise YouTubeRAGError(f"Could not fetch the transcript: {exc}") from exc

    transcript_text = _clean_transcript_text(" ".join(_snippet_text(chunk) for chunk in transcript_items))
    if not transcript_text:
        raise YouTubeRAGError("The transcript was empty.")
    return transcript_text


class YouTubeRAGChatbot:
    def __init__(self) -> None:
        self.chat_model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
        self.embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

        if not os.getenv("OPENAI_API_KEY"):
            raise YouTubeRAGError("OPENAI_API_KEY is missing. Add it to a .env file first.")

        self.llm = ChatOpenAI(model=self.chat_model, temperature=0.2)
        self.embeddings = OpenAIEmbeddings(model=self.embedding_model)
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        self.transcripts: Dict[str, VideoTranscript] = {}
        self.indexes: Dict[str, VideoIndex] = {}

        self.qa_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful YouTube video assistant. Answer only from the transcript "
                    "context. If the answer is not in the transcript, say you do not know.",
                ),
                (
                    "human",
                    "Transcript context:\n{context}\n\nQuestion: {question}",
                ),
            ]
        )

        self.summary_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You summarize YouTube videos from their transcript. Be accurate, clear, "
                    "and do not invent details that are not present.",
                ),
                (
                    "human",
                    "Create a useful summary of this transcript section:\n\n{transcript}",
                ),
            ]
        )

        self.final_summary_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Combine section notes into one final YouTube video summary. Write in a "
                    "clear, practical style. Include the main idea, important points, and a "
                    "short takeaway. Use markdown headings and bullets where helpful.",
                ),
                ("human", "Summary length: {summary_length}\n\nSection notes:\n\n{notes}"),
            ]
        )

    def load_transcript(self, youtube_link: str, refresh: bool = False) -> VideoTranscript:
        video_id = extract_video_id(youtube_link)

        if video_id in self.transcripts and not refresh:
            return self.transcripts[video_id]

        transcript = fetch_transcript(video_id)
        documents = self.splitter.create_documents(
            [transcript],
            metadatas=[{"video_id": video_id, "source": f"https://www.youtube.com/watch?v={video_id}"}],
        )

        video_transcript = VideoTranscript(
            video_id=video_id,
            transcript=transcript,
            documents=documents,
        )
        self.transcripts[video_id] = video_transcript
        return video_transcript

    def build_index(self, youtube_link: str, refresh: bool = False) -> VideoIndex:
        video_transcript = self.load_transcript(youtube_link, refresh=refresh)

        if video_transcript.video_id in self.indexes and not refresh:
            return self.indexes[video_transcript.video_id]

        vector_store = FAISS.from_documents(video_transcript.documents, self.embeddings)

        index = VideoIndex(
            video_id=video_transcript.video_id,
            transcript=video_transcript.transcript,
            documents=video_transcript.documents,
            vector_store=vector_store,
        )
        self.indexes[video_transcript.video_id] = index
        return index

    def summarize(
        self,
        youtube_link: str,
        refresh: bool = False,
        summary_length: Literal["short", "medium", "detailed"] = "medium",
    ) -> Dict[str, str]:
        video_transcript = self.load_transcript(youtube_link, refresh=refresh)
        parser = StrOutputParser()

        section_chain = self.summary_prompt | self.llm | parser
        final_chain = self.final_summary_prompt | self.llm | parser

        section_notes = [
            section_chain.invoke({"transcript": document.page_content})
            for document in video_transcript.documents
        ]
        final_summary = final_chain.invoke(
            {"notes": "\n\n".join(section_notes), "summary_length": summary_length}
        )

        return {
            "video_id": video_transcript.video_id,
            "summary": final_summary,
            "transcript_characters": str(len(video_transcript.transcript)),
            "chunks": str(len(video_transcript.documents)),
        }

    def ask(self, youtube_link: str, question: str) -> Dict[str, str]:
        index = self.build_index(youtube_link)
        retriever = index.vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
        docs = retriever.invoke(question)
        context = "\n\n".join(doc.page_content for doc in docs)

        chain = self.qa_prompt | self.llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": question})

        return {
            "video_id": index.video_id,
            "answer": answer,
            "sources": "\n\n".join(doc.page_content for doc in docs),
        }
