"""ASS caption generation from word-level timestamps."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from providers.base import WordTimestamp


@dataclass
class CaptionStyle:
    font_name: str = "Arial"
    font_size: int = 64
    primary_colour: str = "&H00FFFFFF"   # white
    outline_colour: str = "&H00000000"   # black
    back_colour: str = "&H80000000"      # semi-transparent black box
    bold: int = 1
    outline: float = 3.0
    shadow: float = 0.0
    border_style: int = 3                # opaque box
    alignment: int = 2                   # bottom center
    margin_v: int = 140
    margin_l: int = 60
    margin_r: int = 60
    max_words: int = 5
    max_duration: float = 3.2
    min_duration: float = 0.6

    @classmethod
    def from_dict(cls, d: dict) -> "CaptionStyle":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore
        return cls(**{k: v for k, v in d.items() if k in known})

    def to_dict(self) -> dict:
        return {
            "font_name": self.font_name,
            "font_size": self.font_size,
            "primary_colour": self.primary_colour,
            "outline_colour": self.outline_colour,
            "back_colour": self.back_colour,
            "bold": self.bold,
            "outline": self.outline,
            "shadow": self.shadow,
            "border_style": self.border_style,
            "alignment": self.alignment,
            "margin_v": self.margin_v,
            "margin_l": self.margin_l,
            "margin_r": self.margin_r,
            "max_words": self.max_words,
            "max_duration": self.max_duration,
            "min_duration": self.min_duration,
        }


DEFAULT_STYLE = CaptionStyle()


def group_words(
    words: List[WordTimestamp],
    clip_start: float,
    clip_end: float,
    style: CaptionStyle,
) -> List[dict]:
    """Group words into short readable caption cues relative to clip start."""
    in_range = [w for w in words if w.end > clip_start + 0.05 and w.start < clip_end - 0.05]
    if not in_range:
        return []

    cues = []
    i = 0
    while i < len(in_range):
        chunk = [in_range[i]]
        j = i + 1
        while j < len(in_range):
            dur = in_range[j].end - chunk[0].start
            if len(chunk) >= style.max_words or dur >= style.max_duration:
                break
            # Prefer not to break mid-phrase on strong connectors
            chunk.append(in_range[j])
            j += 1

        s = max(0.0, chunk[0].start - clip_start)
        e = max(s + style.min_duration, min(chunk[-1].end - clip_start, clip_end - clip_start))
        # Clamp to clip
        e = min(e, clip_end - clip_start)
        text = " ".join(w.word.strip() for w in chunk).strip()
        # Light cleanup
        text = " ".join(text.split())
        if text:
            cues.append({"start": s, "end": e, "text": text})
        i = j
    return cues


def write_ass(
    words: List[WordTimestamp],
    clip_start: float,
    clip_end: float,
    path: str,
    style: CaptionStyle = DEFAULT_STYLE,
    play_res_x: int = 1080,
    play_res_y: int = 1920,
) -> str:
    """Write an ASS subtitle file for the clip. Returns path."""
    cues = group_words(words, clip_start, clip_end, style)
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    # ASS header
    lines = [
        "[Script Info]",
        "Title: Clip Captions",
        "ScriptType: v4.00+",
        f"PlayResX: {play_res_x}",
        f"PlayResY: {play_res_y}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        (
            f"Style: Default,{style.font_name},{style.font_size},"
            f"{style.primary_colour},&H000000FF,{style.outline_colour},{style.back_colour},"
            f"{style.bold},0,0,0,100,100,0,0,{style.border_style},"
            f"{style.outline},{style.shadow},{style.alignment},"
            f"{style.margin_l},{style.margin_r},{style.margin_v},1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    for c in cues:
        start_ts = _ass_time(c["start"])
        end_ts = _ass_time(c["end"])
        # Escape ASS special chars
        text = c["text"].replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
        lines.append(f"Dialogue: 0,{start_ts},{end_ts},Default,,0,0,0,,{text}")

    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _ass_time(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int(round((seconds - int(seconds)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"
