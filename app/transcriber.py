from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from faster_whisper import WhisperModel


@dataclass
class TranscriptResult:
    text: str
    language: str
    language_probability: float
    transcript_path: Path


class Transcriber:
    def __init__(
        self,
        model_name: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
    ):
        self.model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
        )

    def transcribe(
        self,
        audio_path: Path,
        output_dir: Path = Path("outputs"),
    ) -> TranscriptResult:

        if not audio_path.exists():
            raise FileNotFoundError(f"{audio_path} does not exist.")

        output_dir.mkdir(parents=True, exist_ok=True)

        transcript_path = output_dir / f"{audio_path.stem}.txt"

        segments, info = self.model.transcribe(
            str(audio_path),
            beam_size=5,
            vad_filter=True,
            word_timestamps=False,
        )

        transcript = []

        with transcript_path.open("w", encoding="utf-8") as f:

            for segment in segments:

                line = segment.text.strip()

                transcript.append(line)

                f.write(
                    f"[{segment.start:.2f} --> {segment.end:.2f}] "
                    f"{line}\n"
                )

        return TranscriptResult(
            text=" ".join(transcript),
            language=info.language,
            language_probability=info.language_probability,
            transcript_path=transcript_path,
        )


if __name__ == "__main__":

    audio = Path("downloads/81731fc4e339f643.wav")

    transcriber = Transcriber(
        model_name="small",
        device="cpu",
        compute_type="int8",
    )

    result = transcriber.transcribe(audio)

    print("\nLanguage :", result.language)
    print("Confidence:", f"{result.language_probability:.2f}")
    print("Transcript:", result.transcript_path)
    print()
    print(result.text)