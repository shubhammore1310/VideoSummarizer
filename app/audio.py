from __future__ import annotations

import subprocess
from pathlib import Path


def extract_audio(
    video_path: Path,
    output_dir: Path = Path("downloads"),
) -> Path:
    """
    Extract audio from video and convert to:
        - mono
        - 16 kHz
        - PCM WAV
    """

    if not video_path.exists():
        raise FileNotFoundError(video_path)

    output_dir.mkdir(parents=True, exist_ok=True)

    audio_path = output_dir / f"{video_path.stem}.wav"

    if audio_path.exists() and audio_path.stat().st_size > 0:
        return audio_path

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(audio_path),
    ]

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    if not audio_path.exists():
        raise RuntimeError("Audio extraction failed.")

    return audio_path


if __name__ == "__main__":

    audio = extract_audio(
        Path("downloads/81731fc4e339f643.mp4")
    )

    print(audio)