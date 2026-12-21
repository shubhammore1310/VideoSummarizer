# VideoSummarizer — Pipeline Overview

Turns a video URL into a structured Markdown knowledge document using speech
transcription plus optional OCR text and metadata.

## Flow

```text
URL
 └─> downloader.py        yt-dlp download (cached by sha256(url)[:16])
      └─> media file + .json metadata
           └─> audio.py          ffmpeg → 16 kHz mono PCM WAV (cached by stem)
                └─> transcriber.py   faster-whisper → outputs/<stem>.txt
                     └─> summarizer.py  chunk → extract → consolidate → final Markdown
                          └─> outputs/<stem>.md
```

Entry point: `app/main.py <url>` calls `pipeline.process_video()`.

### Stages

1. **Download** (`app/downloader.py`)
   - `yt-dlp` with quality presets `360p / 480p / 720p / best / worst`
     (default `360p`), `noplaylist=True`, MP4 merge, automatic fallback to
     `bestvideo+bestaudio/best`.
   - Output filename is `sha256(url)[:16]`; existing video + `.json` metadata are
     reused. Deno is detected as the JS runtime for YouTube extraction.
2. **Audio extraction** (`app/audio.py`)
   - `ffmpeg -vn -acodec pcm_s16le -ar 16000 -ac 1` → `downloads/<stem>.wav`.
   - Reused if the WAV already exists.
3. **Transcription** (`app/transcriber.py`)
   - `faster-whisper` on the WAV; transcript written with timestamps to
     `outputs/<stem>.txt`.
   - Existing non-empty transcript is reused and parsed back from
     `[start --> end] text` lines (language metadata then reported as unknown).
4. **Summarization** (`app/summarizer.py`)
   - `split_text`: chunks transcript at ~9,000 chars with ~400-char overlap,
     preferring paragraph/sentence boundaries.
   - Multi-chunk path: per-chunk structured extraction (`CHUNK_PROMPT`), then
     iterative consolidation (`CONSOLIDATE_PROMPT`) until one notes block remains.
   - Single-chunk path skips chunk extraction/consolidation.
   - Final pass uses `prompts/summary_prompt.txt` with consolidated notes/transcript,
     optional OCR text, and video metadata (title, uploader, duration, URL).
   - `markdown.py` strips code fences, normalizes trailing newline, writes
     `outputs/<stem>.md`.
5. **Cleanup** (default)
   - Removes all `downloads/<stem>.*` files (video, WAV, metadata) unless
     `--keep-media` is passed. Transcripts and Markdown outputs remain.

## Models

| Stage | Default model | Runtime / settings | Cache |
|---|---|---|---|
| Transcription | `Systran/faster-whisper-small` (`--whisper-model small`) | CTranslate2, CPU, `int8`, beam 5, VAD filter, no word timestamps | `models/` |
| Summarization (online) | `Qwen/Qwen2.5-1.5B-Instruct` (`HF_MODEL`) | HF `InferenceClient` chat completion, `HF_PROVIDER` default `auto`, temp 0.2, max 1536 tokens, 120s timeout | remote |
| Summarization (local fallback) | `HF_LOCAL_MODEL` (defaults to main model) | `transformers` + `torch`; CUDA bf16/fp16 if available, else CPU fp32; greedy decoding (`do_sample=False`) | `models/huggingface` |
| Summarization (optional class) | Ollama default `llama3.1:8b` (`OLLAMA_MODEL`) | `OllamaSummarizer` exists but `Summarizer` aliases `HuggingFaceSummarizer` | Ollama-managed |

- Online HF is used when `prefer_online=True` (default), a token is available
  (`HF_TOKEN` in `.env` or `HF_LOCAL_TOKEN` / hub token for local), and the
  client initializes; any online request failure falls back to the local model.
- `--local-only` disables the online endpoint. Local Hugging Face loads the full
  model on first call (weights downloaded to `models/huggingface`).

## CLI / Configuration

`python app/main.py <url> [-q quality] [-m model] [--local-model ...]
[--local-only] [--whisper-model small] [-d downloads] [-o outputs]
[--prompt prompts/summary_prompt.txt] [--keep-media]`

- Progress logs go to stderr via `logging`; `main.py` prints title, language,
  transcript path, model/provider, and notes path.
- Environment: `HF_TOKEN` (and optional `HF_MODEL`, `HF_LOCAL_MODEL`,
  `HF_PROVIDER`, `HF_LOCAL_TOKEN`, `OLLAMA_MODEL`).
- OCR support is wired through `process_video(ocr_text=...)` and the prompt, but
  `main.py` does not currently extract frames/OCR, so OCR text is empty in the CLI
  flow.

## Known caveats

- `--local-only` with `Qwen2.5-1.5B-Instruct` on CPU is slow for long videos
  (multi-pass chunk extraction + consolidation + final generation).
- Transcript reuse trusts any non-empty `<stem>.txt` and loses language/confidence
  metadata; cached media is keyed only by URL, not quality.
- Cleanup deletes `<stem>.json` metadata along with media and WAV; a subsequent
  run re-downloads the video.
