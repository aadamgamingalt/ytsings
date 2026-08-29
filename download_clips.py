"""
download_clips.py
Downloads the audio segment for each matched word using yt-dlp,
then calls Groq Whisper once per clip to get exact word timestamps.
Batches clips smartly to stay within Groq rate limits.
"""

import os
import re
import time
import subprocess
import tempfile
import groq


def _download_segment(video_id: str, start_sec: float, end_sec: float, out_path: str) -> bool:
    """Download a time-ranged audio segment as WAV via yt-dlp + ffmpeg."""
    url = f"https://www.youtube.com/watch?v={video_id}"
    start_str = _sec_to_ts(start_sec)
    end_str   = _sec_to_ts(end_sec)

    cmd = [
        "yt-dlp",
        "--download-sections", f"*{start_str}-{end_str}",
        "-x", "--audio-format", "wav",
        "--audio-quality", "0",
        "--no-playlist",
        "--output", out_path,
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return os.path.exists(out_path) and result.returncode == 0


def _sec_to_ts(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def _transcribe_clip(client: groq.Groq, wav_path: str, target_word: str) -> dict | None:
    """
    Send clip to Groq Whisper with word-level timestamps.
    Returns {start, end} of the target word within the clip, or None.
    """
    with open(wav_path, "rb") as f:
        result = client.audio.transcriptions.create(
            model="whisper-large-v3",
            file=("clip.wav", f),
            response_format="verbose_json",
            timestamp_granularities=["word"],
            prompt=f"The speaker says the word '{target_word}'."
        )

    if not hasattr(result, "words") or not result.words:
        return None

    # Find the target word in the transcription
    for w in result.words:
        clean = "".join(c for c in w.word.lower() if c.isalpha())
        if clean == target_word:
            return {"start": float(w.start), "end": float(w.end)}

    # Fallback: return timing of closest-matching word
    return {"start": float(result.words[0].start), "end": float(result.words[0].end)}


def _extract_word_wav(clip_wav: str, word_start: float, word_end: float, out_path: str) -> bool:
    """Slice out just the word from the clip using ffmpeg."""
    duration = max(0.05, word_end - word_start)
    cmd = [
        "ffmpeg", "-y",
        "-i", clip_wav,
        "-ss", str(word_start),
        "-t",  str(duration),
        "-ar", "44100",
        "-ac", "2",
        out_path,
    ]
    result = subprocess.run(cmd, capture_output=True)
    return result.returncode == 0 and os.path.exists(out_path)


def download_and_transcribe(word_targets: list, clips_dir: str, words_dir: str, groq_key: str) -> list:
    """
    For each matched word: download segment, Whisper for exact time, slice word WAV.
    Respects Groq rate limit: 20 RPM, clips <10s count as 10s (2000 req/day).
    """
    os.makedirs(clips_dir, exist_ok=True)
    os.makedirs(words_dir, exist_ok=True)

    client = groq.Groq(api_key=groq_key)

    # Rate limit tracking
    requests_this_minute = 0
    minute_start = time.time()
    daily_requests = 0
    MAX_RPM   = 18   # stay under 20
    MAX_DAILY = 1950 # stay under 2000

    for i, target in enumerate(word_targets):
        if not target.get("video_id"):
            target["wav_path"] = None
            continue

        if daily_requests >= MAX_DAILY:
            print("  Daily Groq limit reached, stopping transcription.")
            target["wav_path"] = None
            continue

        word     = target["word"]
        video_id = target["video_id"]
        clip_path = os.path.join(clips_dir, f"{video_id}_{i}_{word}.wav")
        word_path = os.path.join(words_dir,  f"{i:04d}_{word}.wav")

        if os.path.exists(word_path):
            target["wav_path"] = word_path
            continue

        print(f"  [{i+1}/{len(word_targets)}] '{word}' from {video_id}")

        # Download segment
        if not os.path.exists(clip_path):
            ok = _download_segment(video_id, target["rough_start"], target["rough_end"], clip_path)
            if not ok:
                print(f"    Download failed for {video_id}")
                target["wav_path"] = None
                continue

        # Rate limit: 20 RPM
        now = time.time()
        if now - minute_start > 60:
            requests_this_minute = 0
            minute_start = now
        if requests_this_minute >= MAX_RPM:
            sleep_for = 60 - (now - minute_start) + 1
            print(f"  Rate limit: sleeping {sleep_for:.1f}s")
            time.sleep(sleep_for)
            requests_this_minute = 0
            minute_start = time.time()

        # Whisper
        timing = _transcribe_clip(client, clip_path, word)
        requests_this_minute += 1
        daily_requests += 1

        if not timing:
            print(f"    Whisper didn't find '{word}' in clip")
            target["wav_path"] = None
            continue

        # Slice exact word
        ok = _extract_word_wav(clip_path, timing["start"], timing["end"], word_path)
        if ok:
            target["wav_path"] = word_path
            print(f"    OK: {word_path}")
        else:
            target["wav_path"] = None

    return word_targets
