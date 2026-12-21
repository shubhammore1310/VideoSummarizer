#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    "360p": "bestvideo[ext=mp4][height<=360]+bestaudio[ext=m4a]/bestvideo[height<=360]+bestaudio/best[height<=360]/best",
    "480p": "bestvideo[ext=mp4][height<=480]+bestaudio[ext=m4a]/bestvideo[height<=480]+bestaudio/best[height<=480]/best",
    "720p": "bestvideo[ext=mp4][height<=720]+bestaudio[ext=m4a]/bestvideo[height<=720]+bestaudio/best[height<=720]/best",
    "best": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/bestvideo+bestaudio/best",
    "worst": "worstvideo+worstaudio/worst",
}

VIDEO_EXTENSIONS = (".mp4", ".mkv", ".webm", ".mov", ".m4v")


def _filename(url: str) -> str:
    """
    Stable filename from URL.
    """
    return hashlib.sha256(url.encode()).hexdigest()[:16]


def _metadata_path(media_path: Path) -> Path:
    return media_path.with_suffix(".json")


def _find_existing_video(output_dir: Path, filename: str) -> Path | None:
    for ext in VIDEO_EXTENSIONS:
        candidate = output_dir / f"{filename}{ext}"
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    return None


def _load_cached_media(
    output_dir: Path,
    filename: str,
    url: str,
) -> MediaInfo | None:
    existing = _find_existing_video(output_dir, filename)

    if existing is None:
        return None

    metadata: dict[str, Any] = {}
    metadata_file = _metadata_path(existing)

    if metadata_file.exists():
        try:
            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = {}

    logger.info("Reusing existing video: %s", existing.name)

    return MediaInfo(
        title=metadata.get("title", ""),
        uploader=metadata.get("uploader", ""),
        duration=int(metadata.get("duration", 0) or 0),
        source_url=metadata.get("source_url", url),
        media_path=existing,
    )


def _save_media_metadata(media: MediaInfo) -> None:
    metadata_file = _metadata_path(media.media_path)
    payload = {
        "title": media.title,
        "uploader": media.uploader,
        "duration": media.duration,
        "source_url": media.source_url,
        "media_path": str(media.media_path),
    }
    metadata_file.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def _find_js_runtimes() -> dict[str, dict[str, str]]:
    candidates = [
        os.environ.get("DENO_PATH"),
        shutil.which("deno"),
        str(Path.home() / ".deno" / "bin" / "deno"),
        str(Path.home() / ".local" / "bin" / "deno"),
    ]

    for candidate in candidates:
        if not candidate:
            continue

        path = Path(candidate)

        if path.is_file() and os.access(path, os.X_OK):
            return {"deno": {"path": str(path)}}

    return {}


def _parse_cookies_from_browser(value: str | None) -> tuple[str, str | None, str | None, str | None] | None:
    if not value:
        return None

    stripped = value.strip()
    if stripped.lower().startswith(("http://", "https://")):
        raise ValueError(
            "--cookies-from-browser expects a browser name, not a URL. "
            "Did you forget to pass the video URL? Example: "
            'python app/main.py --cookies-from-browser chrome "https://youtu.be/..."'
        )

    match = re.fullmatch(
        r"""(?x)
        (?P<name>[^+:]+)
        (?:\s*\+\s*(?P<keyring>[^:]+))?
        (?:\s*:\s*(?!:)(?P<profile>.+?))?
        (?:\s*::\s*(?P<container>.+))?
        """,
        stripped,
    )
    if match is None:
        raise ValueError(f"Invalid --cookies-from-browser value: {value}")

    try:
        from yt_dlp.cookies import SUPPORTED_BROWSERS, SUPPORTED_KEYRINGS
    except ImportError:
        SUPPORTED_BROWSERS = {
            "chrome", "chromium", "firefox", "edge", "opera", "safari", "vivaldi",
            "brave", "whale", "chromium-browser",
        }
        SUPPORTED_KEYRINGS = {"gnomekeyring", "kwallet", "basictext"}

    browser_name = match.group("name").strip().lower()
    keyring = match.group("keyring")
    profile = match.group("profile")
    container = match.group("container")

    if browser_name not in {item.lower() for item in SUPPORTED_BROWSERS}:
        raise ValueError(
            f"Unsupported browser for cookies: {browser_name}. "
            f"Supported: {', '.join(sorted(SUPPORTED_BROWSERS))}"
        )
    if keyring is not None:
        keyring = keyring.strip().upper()
        if keyring not in {item.upper() for item in SUPPORTED_KEYRINGS}:
            raise ValueError(
                f"Unsupported keyring for cookies: {keyring}. "
                f"Supported: {', '.join(sorted(SUPPORTED_KEYRINGS))}"
            )

    return browser_name, profile, keyring, container


def _resolve_downloaded_path(
    ydl: yt_dlp.YoutubeDL,
    info: dict[str, Any],
    output_dir: Path,
    filename: str,
) -> Path:
    candidates = [
        info.get("filepath"),
        ydl.prepare_filename(info),
    ]

    for candidate in candidates:
        if candidate:
            path = Path(candidate)
            if path.exists():
                return path

    existing = _find_existing_video(output_dir, filename)
    if existing is not None:
        return existing

    return Path(candidates[-1])


def _build_ydl_opts(
    url: str,
    output_dir: Path,
    filename: str,
    quality: str,
    *,
    cookies_from_browser: str | None = None,
    cookies: str | None = None,
) -> dict[str, Any]:
    ydl_opts = {
        "format": QUALITY_MAP[quality],
        "outtmpl": str(output_dir / f"{filename}.%(ext)s"),
        "restrictfilenames": True,
        "noplaylist": True,
        "quiet": False,
        "merge_output_format": "mp4",
        "compat_opts": ["no-certifi"],
    }

    js_runtimes = _find_js_runtimes()

    if js_runtimes:
        ydl_opts["js_runtimes"] = js_runtimes
        ydl_opts["remote_components"] = ["ejs:github"]

    cookies_from_browser = (
        cookies_from_browser
        or os.getenv("YTDLP_COOKIES_FROM_BROWSER")
    )
    cookies = cookies or os.getenv("YTDLP_COOKIES")

    if cookies_from_browser:
        ydl_opts["cookiesfrombrowser"] = _parse_cookies_from_browser(
            cookies_from_browser
        )

    if cookies:
        cookie_path = Path(cookies).expanduser()
        if not cookie_path.exists():
            raise FileNotFoundError(f"Cookie file not found: {cookie_path}")
        ydl_opts["cookiefile"] = str(cookie_path)

    return ydl_opts


def download_video(
    url: str,
    output_dir: Path,
    quality: str = "360p",
    *,
    cookies_from_browser: str | None = None,
    cookies: str | None = None,
) -> MediaInfo:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = _filename(url)

    browser_value = cookies_from_browser or os.getenv("YTDLP_COOKIES_FROM_BROWSER")
    if browser_value:
        _parse_cookies_from_browser(browser_value)
    cookie_value = cookies or os.getenv("YTDLP_COOKIES")
    if cookie_value:
        cookie_path = Path(cookie_value).expanduser()
        if not cookie_path.exists():
            raise FileNotFoundError(f"Cookie file not found: {cookie_path}")

    cached = _load_cached_media(output_dir, filename, url)
    if cached is not None:
        return cached

    formats = [QUALITY_MAP[quality]]
    fallback = "bestvideo+bestaudio/best"
    if formats[0] != fallback:
        formats.append(fallback)

    last_error: Exception | None = None

    for fmt in formats:
        ydl_opts = _build_ydl_opts(
            url,
            output_dir,
            filename,
            quality,
            cookies_from_browser=cookies_from_browser,
            cookies=cookies,
        )
        ydl_opts["format"] = fmt

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                downloaded = _resolve_downloaded_path(
                    ydl,
                    info,
                    output_dir,
                    filename,
                )

            if not downloaded.exists():
                raise FileNotFoundError(downloaded)

            media = MediaInfo(
                title=info.get("title", ""),
                uploader=info.get("uploader", ""),
                duration=info.get("duration", 0),
                source_url=url,
                media_path=downloaded,
            )

            _save_media_metadata(media)
            logger.info("Downloaded: %s", downloaded.name)

            return media

        except yt_dlp.utils.DownloadError as e:
            last_error = e
            if "Requested format is not available" in str(e) and fmt != formats[-1]:
                logger.warning(
                    "Requested format unavailable; retrying with fallback format."
                )
                continue
            raise RuntimeError(f"Download failed:\n{e}") from e

        except Exception as e:
            raise RuntimeError(f"Unexpected error:\n{e}") from e

    raise RuntimeError(f"Download failed:\n{last_error}")


def cleanup_downloaded_media(media_path: Path) -> None:
    media_path = Path(media_path)
    directory = media_path.parent
    stem = media_path.stem

    for path in directory.glob(f"{stem}.*"):
        try:
            if path.is_file():
                path.unlink()
                logger.info("Deleted: %s", path.name)
        except OSError as e:
            logger.warning("Could not delete %s: %s", path, e)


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

    parser.add_argument(
        "--cookies-from-browser",
        default=None,
        metavar="BROWSER[+KEYRING][:PROFILE][::CONTAINER]",
        help="Load cookies from a browser for authenticated downloads.",
    )

    parser.add_argument(
        "--cookies",
        default=None,
        metavar="FILE",
        help="Netscape cookie file for authenticated downloads.",
    )

    args = parser.parse_args()

    media = download_video(
        url=args.url,
        output_dir=Path(args.output),
        quality=args.quality,
        cookies_from_browser=args.cookies_from_browser,
        cookies=args.cookies,
    )

    print()
    print(media)


if __name__ == "__main__":
    main()
