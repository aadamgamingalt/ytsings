"""
find_words.py
Searches .vtt subtitle files for each target word.
Returns video ID + rough timestamp for each match.
"""

import os
import re
import glob
from collections import defaultdict


def _parse_vtt(vtt_path: str) -> list:
    """
    Parse a .vtt file into list of {word, start_sec, end_sec, video_id}.
    """
    entries = []
    video_id = os.path.splitext(os.path.basename(vtt_path))[0]
    # Strip language suffix like .en from video_id
    if "." in video_id:
        video_id = video_id.rsplit(".", 1)[0]

    time_re = re.compile(
        r"(\d{2}):(\d{2}):(\d{2})\.(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})\.(\d{3})"
    )

    def to_sec(h, m, s, ms):
        return int(h)*3600 + int(m)*60 + int(s) + int(ms)/1000.0

    with open(vtt_path, encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        m = time_re.match(lines[i].strip())
        if m:
            start = to_sec(*m.groups()[:4])
            end   = to_sec(*m.groups()[4:])
            i += 1
            # Collect text lines until blank
            text_lines = []
            while i < len(lines) and lines[i].strip():
                # Strip VTT tags like <00:00:00.000><c>word</c>
                raw = re.sub(r"<[^>]+>", " ", lines[i])
                text_lines.append(raw.strip())
                i += 1
            text = " ".join(text_lines)
            words = text.split()
            for w in words:
                clean = "".join(c for c in w.lower() if c.isalpha())
                if clean:
                    entries.append({
                        "word":     clean,
                        "start":    start,
                        "end":      end,
                        "video_id": video_id,
                        "vtt_path": vtt_path,
                    })
        else:
            i += 1

    return entries


def find_words(word_targets: list, subs_dir: str) -> list:
    """
    For each word in word_targets, find a video+timestamp where it appears.
    Modifies word_targets in place (adds video_id, rough_start, rough_end).
    Returns the modified list.
    """
    # Build index: word -> list of occurrences
    print("  Indexing subtitle files...")
    index = defaultdict(list)

    vtt_files = glob.glob(os.path.join(subs_dir, "**", "*.vtt"), recursive=True)
    print(f"  Found {len(vtt_files)} VTT files total")

    for vtt in vtt_files:
        for entry in _parse_vtt(vtt):
            index[entry["word"]].append(entry)

    # Match each target word
    used = defaultdict(int)  # word -> how many times used (round-robin across occurrences)
    found = 0

    for target in word_targets:
        w = target["word"]
        occurrences = index.get(w, [])
        if not occurrences:
            print(f"  WARNING: '{w}' not found in any subtitle")
            target["video_id"]    = None
            target["rough_start"] = None
            target["rough_end"]   = None
        else:
            idx  = used[w] % len(occurrences)
            used[w] += 1
            occ = occurrences[idx]
            target["video_id"]    = occ["video_id"]
            target["rough_start"] = max(0.0, occ["start"] - 1.0)  # 1s buffer before
            target["rough_end"]   = occ["end"] + 1.5              # 1.5s buffer after
            target["vtt_path"]    = occ["vtt_path"]
            found += 1

    print(f"  Matched {found}/{len(word_targets)} words")
    return word_targets
