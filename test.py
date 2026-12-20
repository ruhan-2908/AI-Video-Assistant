from utils.audio_processor import process_input
from core.transcriber import transcribe_all


source = "https://www.youtube.com/watch?v=SWj4o8QadPM"
language = "english"
chunks = process_input(source)
print(transcribe_all(chunks, language = language))