#!/usr/bin/env python3
"""
ytsings - main orchestrator
Usage: python main.py --song song.mp3 --lyrics lyrics.txt --channels channels.txt --output out.mp3
"""

import argparse
import os
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser(description="ytsings orchestrator")
    parser.add_argument("--song",     required=True, help="Path to the original song MP3/WAV")
    parser.add_argument("--lyrics",   required=True, help="Plain text lyrics file")
    parser.add_argument("--channels", required=True, help="File with YouTube channel URLs, one per line")
    parser.add_argument("--output",   default="output.mp3", help="Output MP3 path")
    parser.add_argument("--groq-key", default=os.environ.get("GROQ_API_KEY",""), help="Groq API key")
    parser.add_argument("--engine",   default="engine/audio_engine.exe", help="Path to compiled audio_engine binary")
    args = parser.parse_args()

    if not args.groq_key:
        print("ERROR: No Groq API key. Set GROQ_API_KEY env var or pass --groq-key")
        sys.exit(1)

    os.makedirs("workspace/subs",   exist_ok=True)
    os.makedirs("workspace/clips",  exist_ok=True)
    os.makedirs("workspace/words",  exist_ok=True)

    # Step 1: analyse the song
    print("
=== Analysing song ===")
    from song_analyze import analyze_song
    word_targets = analyze_song(args.song, args.lyrics, args.groq_key)
    # word_targets: list of {word, time_in_song, target_hz, target_duration}

    # Step 2: fetch subtitles for all channels
    print("
=== Fetching subtitles ===")
    from fetch_subs import fetch_all_subtitles
    with open(args.channels) as f:
        channels = [l.strip() for l in f if l.strip()]
    fetch_all_subtitles(channels, "workspace/subs")

    # Step 3: find each word in subtitles
    print("
=== Searching subtitles ===")
    from find_words import find_words
    word_matches = find_words(word_targets, "workspace/subs")
    # word_matches: same list but each entry gets {video_id, rough_start, rough_end}

    # Step 4: download clips + get exact word timing via Groq
    print("
=== Downloading clips + transcribing ===")
    from download_clips import download_and_transcribe
    word_clips = download_and_transcribe(word_matches, "workspace/clips", "workspace/words", args.groq_key)
    # word_clips: each entry gets {wav_path, exact_start, exact_end}

    # Step 5: build job file for C++ engine
    print("
=== Building job file ===")
    import librosa
    job_lines = []
    for w in word_clips:
        if not w.get("wav_path"):
            continue
        # Current pitch of this clip (fundamental frequency)
        y, sr = librosa.load(w["wav_path"], sr=None, mono=True)
        f0 = librosa.yin(y, fmin=60, fmax=400)
        current_hz = float(librosa.note_to_hz("C3"))
        valid = f0[f0 > 0]
        if len(valid):
            current_hz = float(valid.mean())

        target_hz = w.get("target_hz", current_hz)
        if current_hz > 0 and target_hz > 0:
            semitones = 12.0 * (librosa.hz_to_midi(target_hz) - librosa.hz_to_midi(current_hz))
        else:
            semitones = 0.0

        target_duration = w.get("target_duration", 0.3)
        placement_sec   = w.get("time_in_song", 0.0)

        job_lines.append(f"{w['wav_path']} {semitones:.4f} {target_duration:.4f} {placement_sec:.4f}")

    job_path = "workspace/job.txt"
    with open(job_path, "w") as f:
        f.write("
".join(job_lines))

    # Step 6: run C++ engine
    print("
=== Running audio engine ===")
    result = subprocess.run([args.engine, job_path, args.output], capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print("Engine error:", result.stderr)
        sys.exit(1)

    print(f"
Done! Output: {args.output}")

if __name__ == "__main__":
    main()
