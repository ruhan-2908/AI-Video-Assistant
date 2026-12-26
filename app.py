import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()  # load keys before the project modules are imported

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarize import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question


st.set_page_config(page_title="AI Video Assistant", page_icon="🎬", layout="wide")

st.session_state.setdefault("result", None)
st.session_state.setdefault("messages", [])


def as_markdown(value) -> str:
    """Accept either a string or a list from the extractor functions."""
    if not value:
        return "_Nothing found._"
    if isinstance(value, (list, tuple)):
        return "\n".join(f"- {item}" for item in value)
    return str(value)


def run_pipeline(source: str, language: str) -> dict:
    """Same steps as the CLI version, with live progress."""
    with st.status("Analysing your video...", expanded=True) as status:
        progress = st.progress(0)

        def step(number, label, func, *args, **kwargs):
            progress.progress((number - 1) / 7, text=label)
            output = func(*args, **kwargs)
            st.write(f"✅ {label}")
            progress.progress(number / 7, text=label)
            return output

        try:
            chunks = step(1, "Processing audio", process_input, source)
            transcript = step(2, "Transcribing", transcribe_all, chunks, language=language)
            result = {
                "transcript": transcript,
                "title": step(3, "Generating title", generate_title, transcript),
                "summary": step(4, "Summarising", summarize, transcript),
                "action_items": step(5, "Extracting action items", extract_action_items, transcript),
                "key_decisions": step(6, "Extracting decisions and questions", extract_key_decisions, transcript),
                "open_questions": extract_questions(transcript),
            }
            result["rag_chain"] = step(7, "Preparing chat", build_rag_chain, transcript)
        except Exception:
            status.update(label="Analysis failed", state="error")
            raise

        status.update(label="Analysis complete", state="complete", expanded=False)
    return result


def build_report(result: dict) -> str:
    return "\n\n".join([
        f"# {result['title']}",
        f"## Summary\n{as_markdown(result['summary'])}",
        f"## Action Items\n{as_markdown(result['action_items'])}",
        f"## Key Decisions\n{as_markdown(result['key_decisions'])}",
        f"## Open Questions\n{as_markdown(result['open_questions'])}",
    ])


# ---------------- Sidebar: input ----------------
with st.sidebar:
    st.header("🎬 New analysis")
    mode = st.radio("Source", ["YouTube URL", "Upload file", "Local path"])

    url = path = ""
    uploaded = None
    if mode == "YouTube URL":
        url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
    elif mode == "Upload file":
        uploaded = st.file_uploader(
            "Audio or video file",
            type=["mp3", "mp4", "wav", "m4a", "mkv", "mov", "webm"],
        )
    else:
        path = st.text_input("File path", placeholder="/path/to/meeting.mp4")

    language = st.selectbox("Language", ["english", "hinglish"], format_func=str.title)
    analyse = st.button("Analyse", type="primary", width="stretch")

    if st.session_state.result and st.button("Clear results", width="stretch"):
        st.session_state.result = None
        st.session_state.messages = []
        st.rerun()


# ---------------- Main area ----------------
st.title("AI Video Assistant")
st.caption("Turn a video or meeting recording into a summary, action items and a chat.")

if analyse:
    source = (url or path).strip().strip('"')
    temp_path = None

    if uploaded is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
            tmp.write(uploaded.getbuffer())
            temp_path = source = tmp.name

    if not source:
        st.warning("Add a URL, file or path first.")
    else:
        st.session_state.result = None
        st.session_state.messages = []
        try:
            st.session_state.result = run_pipeline(source, language)
        except Exception as error:
            st.error(f"Something went wrong: {error}")
            with st.expander("Technical details"):
                st.exception(error)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

result = st.session_state.result

if result is None:
    st.info("Choose a source in the sidebar and click **Analyse** to begin.")
    col1, col2, col3 = st.columns(3)
    col1.container(border=True).markdown("#### 📝 Summary\nThe main points at a glance.")
    col2.container(border=True).markdown("#### ✅ Actions\nTasks, decisions and open questions.")
    col3.container(border=True).markdown("#### 💬 Chat\nAsk anything about the recording.")
    st.stop()

st.subheader(result["title"])

tab_summary, tab_insights, tab_transcript, tab_chat = st.tabs(
    ["📝 Summary", "✅ Insights", "📄 Transcript", "💬 Chat"]
)

with tab_summary:
    st.markdown(as_markdown(result["summary"]))
    st.download_button(
        "Download report",
        build_report(result),
        file_name="meeting_report.md",
        mime="text/markdown",
    )

with tab_insights:
    for heading, key in [
        ("✅ Action items", "action_items"),
        ("📌 Key decisions", "key_decisions"),
        ("❓ Open questions", "open_questions"),
    ]:
        with st.container(border=True):
            st.markdown(f"#### {heading}")
            st.markdown(as_markdown(result[key]))

with tab_transcript:
    st.caption(f"{len(result['transcript'].split()):,} words")
    st.text_area("Transcript", result["transcript"], height=450, label_visibility="collapsed")
    st.download_button("Download transcript", result["transcript"], file_name="transcript.txt")

with tab_chat:
    history = st.container(height=450)
    question = st.chat_input("Ask about your meeting...")

    with history:
        if not st.session_state.messages:
            st.caption("Try: “What were the main decisions?”")
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        if question:
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                try:
                    with st.spinner("Thinking..."):
                        answer = ask_question(result["rag_chain"], question)
                    st.markdown(answer)
                    st.session_state.messages += [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ]
                except Exception as error:
                    st.error(f"Could not answer: {error}")
