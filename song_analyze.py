"""
song_analyze.py
Whisper on the song audio to get word timestamps,
then librosa to extract the melody note at each word's time.
"""

import os
import subprocess
import json
import groq
import librosa
import numpy as np
import soundfile as sf


def _to_wav(src: str, dst: str):
    """Convert any audio to 16kHz mono WAV for Whisper."""
    subprocess.run(
        ["ffmpeg", "-y", "-i", src, "-ar", "16000", "-ac", "1", dst],
        check=True, capture_output=True
    )


def _separate_vocals(song_path: str, out_dir: str) -> str:
    """
    Run Demucs to isolate vocals for cleaner melody extraction.
    Falls back to original if demucs not installed.
    """
    try:
        subprocess.run(
            ["python", "-m", "demucs", "--two-stems=vocals", "-o", out_dir, song_path],
            check=True, capture_output=True
        )
        # Demucs puts output in out_dir/htdemucs/<stem_name>/vocals.wav
        name = os.path.splitext(os.path.basename(song_path))[0]
        vocals_path = os.path.join(out_dir, "htdemucs", name, "vocals.wav")
        if os.path.exists(vocals_path):
            return vocals_path
    except Exception:
        pass
    print("  (Demucs not available, using full mix for melody extraction)")
    return song_path


def analyze_song(song_path: str, lyrics_path: str, groq_key: str) -> list:
    """
    Returns list of dicts:
      { word, time_in_song, target_hz, target_duration }
    """
    os.makedirs("workspace/song_tmp", exist_ok=True)

    # --- Whisper on song for word timestamps ---
    print("  Converting song to WAV for Whisper...")
    wav_path = "workspace/song_tmp/song_16k.wav"
    _to_wav(song_path, wav_path)

    print("  Calling Groq Whisper on song...")
    client = groq.Groq(api_key=groq_key)
    with open(wav_path, "rb") as f:
        result = client.audio.transcriptions.create(
            model="whisper-large-v3",
            file=("song.wav", f),
            response_format="verbose_json",
            timestamp_granularities=["word"]
        )

    whisper_words = []
    if hasattr(result, "words") and result.words:
        for w in result.words:
            whisper_words.append({
                "word": w.word.strip().lower(),
                "start": float(w.start),
                "end":   float(w.end),
            })

    # --- Load lyrics file ---
    with open(lyrics_path) as f:
        raw_lyrics = [l.strip().lower() for l in f if l.strip()]
    # Flatten to word list (in order)
    lyric_words = []
    for line in raw_lyrics:
        for w in line.split():
            w_clean = "".join(c for c in w if c.isalpha())
            if w_clean:
                lyric_words.append(w_clean)

    # --- Align lyrics to Whisper output (simple sequential match) ---
    # Build a lookup: word -> list of whisper entries
    from collections import defaultdict
    whisper_by_word = defaultdict(list)
    for entry in whisper_words:
        key = "".join(c for c in entry["word"] if c.isalpha())
        whisper_by_word[key].append(entry)

    used_indices = set()
    aligned = []
    wh_idx = 0
    for lw in lyric_words:
        # Find next occurrence in whisper_words (in order)
        found = None
        for i in range(wh_idx, len(whisper_words)):
            if i in used_indices:
                continue
            key = "".join(c for c in whisper_words[i]["word"] if c.isalpha())
            if key == lw:
                found = i
                break
        if found is not None:
            used_indices.add(found)
            wh_idx = found + 1
            entry = whisper_words[found]
            aligned.append({
                "word":            lw,
                "time_in_song":    entry["start"],
                "target_duration": entry["end"] - entry["start"],
            })
        else:
            # Word not found in whisper -- add with estimated timing
            last_t = aligned[-1]["time_in_song"] + aligned[-1]["target_duration"] if aligned else 0.0
            aligned.append({
                "word":            lw,
                "time_in_song":    last_t + 0.3,
                "target_duration": 0.25,
            })

    # --- Melody extraction: get target Hz for each word ---
    print("  Separating vocals for melody extraction...")
    vocals_path = _separate_vocals(song_path, "workspace/song_tmp")

    print("  Extracting melody with librosa...")
    y, sr = librosa.load(vocals_path, sr=None, mono=True)

    # Frame-level pitch via YIN
    f0 = librosa.yin(y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"),
                     sr=sr, frame_length=2048, hop_length=512)
    times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=512)

    def hz_at_time(t: float) -> float:
        idx = np.searchsorted(times, t)
        idx = min(idx, len(f0) - 1)
        # Average over a small window
        window = f0[max(0, idx-3):idx+3]
        valid  = window[window > 0]
        return float(valid.mean()) if len(valid) else 0.0

    for entry in aligned:
        entry["target_hz"] = hz_at_time(entry["time_in_song"])

    print(f"  Aligned {len(aligned)} words from lyrics.")
    return aligned
