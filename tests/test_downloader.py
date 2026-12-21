from __future__ import annotations

from pathlib import Path

import pytest

import downloader


def test_parse_cookies_from_browser_variants():
    assert downloader._parse_cookies_from_browser("chrome") == (
        "chrome",
        None,
        None,
        None,
    )
    assert downloader._parse_cookies_from_browser("Firefox+gnomekeyring") == (
        "firefox",
        None,
        "GNOMEKEYRING",
        None,
    )
    assert downloader._parse_cookies_from_browser(
        "chrome:Profile 1"
    ) == ("chrome", "Profile 1", None, None)
    assert downloader._parse_cookies_from_browser(
        "firefox::none"
    ) == ("firefox", None, None, "none")


def test_parse_cookies_from_browser_rejects_invalid_values():
    with pytest.raises(ValueError):
        downloader._parse_cookies_from_browser("not-a-browser")
    with pytest.raises(ValueError):
        downloader._parse_cookies_from_browser("chrome+")


def test_build_ydl_opts_includes_cookie_configuration(tmp_path, monkeypatch):
    cookie_file = tmp_path / "cookies.txt"
    cookie_file.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")

    opts = downloader._build_ydl_opts(
        "https://example.com/video",
        tmp_path,
        "abc123",
        "360p",
        cookies_from_browser="chrome",
        cookies=str(cookie_file),
    )
    assert opts["cookiesfrombrowser"] == ("chrome", None, None, None)
    assert opts["cookiefile"] == str(cookie_file)

    monkeypatch.setenv("YTDLP_COOKIES_FROM_BROWSER", "firefox")
    opts_env = downloader._build_ydl_opts(
        "https://example.com/video",
        tmp_path,
        "abc123",
        "360p",
    )
    assert opts_env["cookiesfrombrowser"] == ("firefox", None, None, None)


def test_missing_cookie_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        downloader._build_ydl_opts(
            "https://example.com/video",
            tmp_path,
            "abc123",
            "360p",
            cookies=str(tmp_path / "missing.txt"),
        )


def test_cookies_from_browser_rejects_url_with_helpful_error():
    with pytest.raises(ValueError) as exc:
        downloader._parse_cookies_from_browser(
            "https://www.youtube.com/watch?v=EZrPQUlQWz4"
        )
    assert "browser name" in str(exc.value)


def test_cli_rejects_url_passed_as_cookies_from_browser():
    import subprocess
    import sys
    from conftest import ROOT

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "app" / "main.py"),
            "--cookies-from-browser",
            "https://www.youtube.com/watch?v=EZrPQUlQWz4",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "browser name" in result.stderr
