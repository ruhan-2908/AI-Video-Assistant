# 🎬 AI Video Assistant

Turn a YouTube video or meeting recording into a summary, action items and a chat you can question.

## Features
- YouTube URL, file upload or local path
- English and Hinglish transcription
- Title, summary, action items, key decisions and open questions
- Chat with the transcript (RAG)
- Download the report and transcript

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install "streamlit>=1.50" python-dotenv
```

Add your API keys to a `.env` file in the project root. FFmpeg may also be needed for audio processing.

## Run

```bash
streamlit run app.py   # web UI
python main.py         # command line
```

## Structure

```
├── app.py                  # Streamlit UI
├── main.py                 # CLI
├── core/
│   ├── transcriber.py      # speech to text
│   ├── summarize.py        # title and summary
│   ├── extractor.py        # actions, decisions, questions
│   └── rag_engine.py       # chat over the transcript
└── utils/
    └── audio_processor.py  # input handling and chunking
```
