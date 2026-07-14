#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import yt_dlp


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


@dataclass
class MediaInfo:
    title: str
    uploader: str
    duration: int
    source_url: str
    media_path: Path


QUALITY_MAP = {
    "360p": "best[ext=mp4][height<=360]/best[height<=360]/best",
    "480p": "best[ext=mp4][height<=480]/best[height<=480]/best",
    "720p": "best[ext=mp4][height<=720]/best[height<=720]/best",
    "best": "best",
    "worst": "worst",
}


def _filename(url: str) -> str:
    """
    Stable filename from URL.
    """
    return hashlib.sha256(url.encode()).hexdigest()[:16]


def download_video(
    url: str,
    output_dir: Path,
    quality: str = "360p",
) -> MediaInfo:

    output_dir.mkdir(parents=True, exist_ok=True)

    filename = _filename(url)

    ydl_opts = {
        "format": QUALITY_MAP[quality],
        "outtmpl": str(output_dir / f"{filename}.%(ext)s"),
        "restrictfilenames": True,
        "noplaylist": True,
        "quiet": False,
        "merge_output_format": "mp4",
    }

    try:

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:

            info = ydl.extract_info(url, download=True)

            downloaded = Path(
                ydl.prepare_filename(info)
            )

        if not downloaded.exists():
            raise FileNotFoundError(downloaded)

        logger.info("Downloaded: %s", downloaded.name)

        return MediaInfo(
            title=info.get("title", ""),
            uploader=info.get("uploader", ""),
            duration=info.get("duration", 0),
            source_url=url,
            media_path=downloaded,
        )

    except yt_dlp.utils.DownloadError as e:
        raise RuntimeError(f"Download failed:\n{e}") from e

    except Exception as e:
        raise RuntimeError(f"Unexpected error:\n{e}") from e


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "url",
        nargs="?",
        default="https://youtu.be/sZ60bY2pJfo?si=5X8FZpyhyWjvj3Jz",
    )

    parser.add_argument(
        "-o",
        "--output",
        default="downloads",
    )

    parser.add_argument(
        "-q",
        "--quality",
        default="360p",
        choices=QUALITY_MAP.keys(),
    )

    args = parser.parse_args()

    media = download_video(
        url=args.url,
        output_dir=Path(args.output),
        quality=args.quality,
    )

    print()
    print(media)


if __name__ == "__main__":
    main()