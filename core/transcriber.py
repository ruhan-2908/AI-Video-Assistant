import whisper
import os
import requests
from pydub import AudioSegment

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

_model = None

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v4")
SARVAM_PIECE_SECONDS = 29  # the real-time API accepts at most 30 seconds

def load_model():
    global _model 
    if _model is None:
        print(f"loading model ...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("whisper model loaded successfully")
    return _model

def transcribe_chunk_whisper(chunk_path: str) -> str:
    model = load_model()

    result = model.transcribe(chunk_path, task = "transcribe")
    return result["text"]

def _send_to_sarvam(piece_path: str) -> str:
    with open(piece_path, "rb") as audio_file:
        response = requests.post(
            SARVAM_STT_URL,
            headers = {"api-subscription-key": SARVAM_API_KEY},
            files = {"file": (os.path.basename(piece_path), audio_file, "audio/wav")},
            data = {"model": SARVAM_MODEL, "mode": "translate"},
            timeout = 120,
        )
    if not response.ok:
        raise RuntimeError(f"Sarvam error {response.status_code}: {response.text}")
    return response.json().get("transcript", "")

def transcribe_chunk_sarvam(chunk_path: str) -> str:
    if not SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is not set in environment / .env")
    audio = AudioSegment.from_wav(chunk_path).set_channels(1).set_frame_rate(16000)
    piece_ms = SARVAM_PIECE_SECONDS * 1000

    full_text = ""
    total_pieces = (len(audio) + piece_ms - 1) // piece_ms

    for i, start in enumerate(range(0, len(audio), piece_ms)):
        piece = audio[start: start + piece_ms]
        piece_path = f"{chunk_path}_sv_{i}.wav"
        piece.export(piece_path, format = "wav")

        try:
            print(f"  -> Sarvam piece {i+1}/{total_pieces} ...")
            full_text += _send_to_sarvam(piece_path) + " "
        finally:
            if os.path.exists(piece_path):
                os.remove(piece_path)
    return full_text.strip()

def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    if language.lower() == "hinglish":
        return transcribe_chunk_sarvam(chunk_path)
    return transcribe_chunk_whisper(chunk_path)

def transcribe_all(chunks: list, language: str = "english") -> str:
    full_transcript = ""

    engine = "Sarvam AI" if language.lower() == "hinglish" else "Whisper"
    print(f"Using {engine} for transcription.")

    for i, chunk in enumerate(chunks):
        print(f"Transcribing chunk {i+1}/{len(chunks)}...")

        text = transcribe_chunk(chunk, language = language)

        full_transcript += text + " "

    print("Transcription complete.")
    return full_transcript.strip()


 

