import streamlit as st

from youtube_rag import YouTubeRAGChatbot, YouTubeRAGError, extract_video_id


st.set_page_config(
    page_title="YouTube Summarizer",
    layout="wide",
)


st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }
    .app-title {
        font-size: 2.25rem;
        line-height: 1.15;
        font-weight: 760;
        margin-bottom: 0.2rem;
    }
    .muted {
        color: #667085;
        font-size: 1rem;
    }
    .metric-row {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.75rem;
        margin: 1rem 0;
    }
    .metric-card {
        border: 1px solid #e4e7ec;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        background: #ffffff;
    }
    .metric-label {
        color: #667085;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0;
    }
    .metric-value {
        color: #101828;
        font-size: 1.2rem;
        font-weight: 700;
        margin-top: 0.25rem;
    }
    div[data-testid="stChatMessage"] {
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_chatbot() -> YouTubeRAGChatbot:
    return YouTubeRAGChatbot()


def reset_for_new_video(youtube_link: str) -> None:
    if youtube_link != st.session_state.get("active_video", ""):
        st.session_state.active_video = youtube_link
        st.session_state.summary = None
        st.session_state.messages = []


if "active_video" not in st.session_state:
    st.session_state.active_video = ""

if "summary" not in st.session_state:
    st.session_state.summary = None

if "messages" not in st.session_state:
    st.session_state.messages = []


st.markdown('<div class="app-title">YouTube Video Summarizer</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="muted">Paste a YouTube link, get a clean transcript-based summary, then chat with the video.</div>',
    unsafe_allow_html=True,
)

try:
    chatbot = get_chatbot()
except YouTubeRAGError as exc:
    st.error(str(exc))
    st.info("Create a .env file from .env.example and add your HUGGINGFACEHUB_API_TOKEN.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    summary_length = st.radio(
        "Summary depth",
        ["short", "medium", "detailed"],
        index=1,
        horizontal=False,
    )
    refresh = st.toggle("Refresh transcript cache", value=False)
    st.divider()
    st.caption("Videos must have captions or an available transcript.")

youtube_link = st.text_input(
    "YouTube link",
    placeholder="https://www.youtube.com/watch?v=...",
)
reset_for_new_video(youtube_link)

left, right = st.columns([0.72, 0.28])
summarize_clicked = left.button("Generate summary", type="primary", use_container_width=True)
clear_clicked = right.button("Clear", use_container_width=True)

if clear_clicked:
    st.session_state.summary = None
    st.session_state.messages = []

if youtube_link:
    try:
        video_id = extract_video_id(youtube_link)
        st.video(f"https://www.youtube.com/watch?v={video_id}")
    except YouTubeRAGError:
        video_id = ""
else:
    video_id = ""

if summarize_clicked:
    if not youtube_link:
        st.warning("Paste a YouTube link first.")
    else:
        with st.spinner("Fetching transcript and writing summary..."):
            try:
                result = chatbot.summarize(
                    youtube_link,
                    refresh=refresh,
                    summary_length=summary_length,
                )
                st.session_state.summary = result
                st.session_state.messages = [
                    {"role": "assistant", "content": result["summary"]}
                ]
            except YouTubeRAGError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Unexpected error: {exc}")

if st.session_state.summary:
    result = st.session_state.summary
    st.markdown(
        f"""
        <div class="metric-row">
            <div class="metric-card">
                <div class="metric-label">Video ID</div>
                <div class="metric-value">{result["video_id"]}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Transcript chars</div>
                <div class="metric-value">{int(result["transcript_characters"]):,}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Chunks analyzed</div>
                <div class="metric-value">{result["chunks"]}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Summary")
    st.markdown(result["summary"])

st.divider()
st.subheader("Ask follow-up questions")

for message in st.session_state.messages[1:]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about the video's transcript")

if question:
    if not youtube_link:
        st.warning("Paste a YouTube link first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching the transcript..."):
                try:
                    answer = chatbot.ask(youtube_link, question)["answer"]
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except YouTubeRAGError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Unexpected error: {exc}")
