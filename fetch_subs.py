"""
fetch_subs.py
Downloads subtitles (auto or manual) for every video in each channel
using yt-dlp. No audio downloaded here -- subtitles only.
"""

import os
import subprocess
import glob


def fetch_all_subtitles(channel_urls: list, out_dir: str):
    """
    For each channel URL, download all subtitles to out_dir/<channel_id>/.
    Outputs .vtt files (one per video).
    """
    os.makedirs(out_dir, exist_ok=True)

    for url in channel_urls:
        channel_slug = url.rstrip("/").split("/")[-1].replace("@", "")
        channel_dir  = os.path.join(out_dir, channel_slug)
        os.makedirs(channel_dir, exist_ok=True)

        print(f"  Fetching subtitles for: {url}")
        cmd = [
            "yt-dlp",
            "--write-auto-sub",        # auto-generated subtitles
            "--write-sub",             # manual subtitles (preferred)
            "--sub-lang", "en",
            "--sub-format", "vtt",
            "--skip-download",         # NO audio/video download
            "--ignore-errors",
            "--output", os.path.join(channel_dir, "%(id)s.%(ext)s"),
            url + "/videos",           # all videos page
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode not in (0, 1):
            print(f"  WARNING: yt-dlp exited {result.returncode} for {url}")

        vtt_files = glob.glob(os.path.join(channel_dir, "*.vtt"))
        print(f"  Got {len(vtt_files)} subtitle files for {channel_slug}")
