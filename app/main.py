from pathlib import Path

from transcriber import Transcriber
from downloader import download_video
from audio import extract_audio

# URL = "https://youtu.be/sZ60bY2pJfo?si=5X8FZpyhyWjvj3Jz"
URL = "https://www.instagram.com/reel/DaqTGVpqHOx"

media = download_video(
    url=URL,
    output_dir=Path("downloads"),
    quality="360p",
)

audio = extract_audio(media.media_path)

transcriber = Transcriber(
    model_name="small",
    device="cpu",
    compute_type="int8",
)

result = transcriber.transcribe(audio)

print(result.language)
print(result.transcript_path)
print(result.text)