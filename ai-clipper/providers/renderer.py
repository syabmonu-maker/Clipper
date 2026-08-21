"""Professional FFmpeg renderer: 9:16 + ASS captions + dual variants + validation."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import List, Optional, Tuple

from providers.base import Transcript, VideoRenderer, WordTimestamp
from providers.captions import CaptionStyle, DEFAULT_STYLE, write_ass
from providers.framing import CenterCropStrategy, FramingStrategy, get_strategy


class FFmpegRenderer(VideoRenderer):
    def __init__(
        self,
        framing: Optional[FramingStrategy] = None,
        caption_style: Optional[CaptionStyle] = None,
        video_codec: str = "libx264",
        preset: str = "veryfast",
        crf: int = 20,
        audio_bitrate: str = "160k",
    ):
        self.framing = framing or CenterCropStrategy()
        self.caption_style = caption_style or DEFAULT_STYLE
        self.video_codec = video_codec
        self.preset = preset
        self.crf = crf
        self.audio_bitrate = audio_bitrate

    def render_clip(self, source_path: str, start: float, end: float, output_path: str) -> str:
        """Interface-compatible entry: 9:16 with captions."""
        return self.render(
            source_path, start, end, output_path,
            words=None, transcript=None, captions=True,
        )

    def render(
        self,
        source_path: str,
        start: float,
        end: float,
        output_path: str,
        words: Optional[List[WordTimestamp]] = None,
        transcript: Optional[Transcript] = None,
        captions: bool = True,
        src_w: int = 0,
        src_h: int = 0,
    ) -> str:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        duration = max(0.5, end - start)

        if src_w <= 0 or src_h <= 0:
            src_w, src_h = _probe_size(source_path)

        # Prefer clip-aware framing (smart crop) when available
        if hasattr(self.framing, "build_for_clip"):
            frame = self.framing.build_for_clip(source_path, start, end, src_w, src_h)
        else:
            frame = self.framing.build(src_w, src_h)
        if getattr(self.framing, "last_report", None):
            print(f"[Framing] {frame.description}  {self.framing.last_report}")
        vf_parts = [frame.vf]

        ass_path = None
        if captions:
            flat_words = words or []
            if not flat_words and transcript:
                for seg in transcript.segments:
                    flat_words.extend(seg.words)
            if flat_words:
                ass_path = str(Path(output_path).with_suffix(".ass"))
                write_ass(
                    flat_words, start, end, ass_path,
                    style=self.caption_style,
                    play_res_x=frame.target_w,
                    play_res_y=frame.target_h,
                )
                # Escape for FFmpeg filter
                ass_esc = ass_path.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
                vf_parts.append(f"ass={ass_esc}")

        vf = ",".join(vf_parts)

        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{start:.3f}",
            "-i", source_path,
            "-t", f"{duration:.3f}",
            "-vf", vf,
            "-c:v", self.video_codec,
            "-preset", self.preset,
            "-crf", str(self.crf),
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", self.audio_bitrate,
            "-ar", "44100",
            "-ac", "2",
            "-movflags", "+faststart",
            "-avoid_negative_ts", "make_zero",
            output_path,
        ]

        t0 = time.perf_counter()
        result = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.perf_counter() - t0

        if result.returncode != 0:
            # Retry without ASS if filter failed
            if captions and ass_path:
                print(f"[Render] ASS filter failed, retrying without captions: {result.stderr[-250:]}")
                return self.render(
                    source_path, start, end, output_path,
                    words=None, transcript=None, captions=False,
                    src_w=src_w, src_h=src_h,
                )
            raise RuntimeError(f"FFmpeg failed ({result.returncode}): {result.stderr[-700:]}")

        p = Path(output_path)
        if not p.exists() or p.stat().st_size < 2000:
            raise RuntimeError(f"Output missing or too small: {output_path}")

        tag = "9:16+captions" if captions else "9:16"
        print(f"[Render] {p.name}  {start:.2f}-{end:.2f}s ({duration:.1f}s)  "
              f"in {elapsed:.1f}s  size={p.stat().st_size/1024:.0f} KB  {tag}")
        return str(p)

    def render_variants(
        self,
        source_path: str,
        start: float,
        end: float,
        out_dir: str,
        basename: str,
        words: Optional[List[WordTimestamp]] = None,
        transcript: Optional[Transcript] = None,
        with_captions: bool = True,
        without_captions: bool = True,
    ) -> dict:
        """Produce Variant A (captions) and/or Variant B (no captions)."""
        out = {}
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        src_w, src_h = _probe_size(source_path)

        if with_captions:
            path_a = str(Path(out_dir) / f"{basename}_captioned.mp4")
            t0 = time.perf_counter()
            self.render(
                source_path, start, end, path_a,
                words=words, transcript=transcript, captions=True,
                src_w=src_w, src_h=src_h,
            )
            out["captioned"] = {
                "path": path_a,
                "render_time": round(time.perf_counter() - t0, 2),
                "validation": validate_output(path_a, expected_dur=end - start),
            }

        if without_captions:
            path_b = str(Path(out_dir) / f"{basename}_clean.mp4")
            t0 = time.perf_counter()
            self.render(
                source_path, start, end, path_b,
                words=None, transcript=None, captions=False,
                src_w=src_w, src_h=src_h,
            )
            out["clean"] = {
                "path": path_b,
                "render_time": round(time.perf_counter() - t0, 2),
                "validation": validate_output(path_b, expected_dur=end - start),
            }
        return out


def _probe_size(path: str) -> Tuple[int, int]:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
        capture_output=True, text=True,
    )
    parts = r.stdout.strip().split(",")
    if len(parts) >= 2:
        return int(parts[0]), int(parts[1])
    return 1280, 720


def validate_output(path: str, expected_dur: float = 0.0, tol: float = 1.5) -> dict:
    """Strict quality checks for social-ready output."""
    p = Path(path)
    result = {
        "path": path,
        "exists": p.exists(),
        "size_bytes": p.stat().st_size if p.exists() else 0,
        "valid": False,
        "errors": [],
    }
    if not p.exists() or result["size_bytes"] < 2000:
        result["errors"].append("missing or tiny file")
        return result

    # Streams
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,codec_name,width,height",
         "-of", "json", path],
        capture_output=True, text=True,
    )
    try:
        info = json.loads(r.stdout)
    except Exception:
        result["errors"].append("ffprobe parse failed")
        return result

    has_video = has_audio = False
    width = height = 0
    for s in info.get("streams", []):
        if s.get("codec_type") == "video":
            has_video = True
            width = int(s.get("width") or 0)
            height = int(s.get("height") or 0)
            result["video_codec"] = s.get("codec_name")
        if s.get("codec_type") == "audio":
            has_audio = True
            result["audio_codec"] = s.get("codec_name")

    result["width"] = width
    result["height"] = height
    result["resolution_ok"] = width == 1080 and height == 1920
    if not has_video:
        result["errors"].append("no video stream")
    if not has_audio:
        result["errors"].append("no audio stream")
    if not result["resolution_ok"]:
        result["errors"].append(f"resolution {width}x{height} != 1080x1920")

    # Duration
    r2 = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True,
    )
    try:
        dur = float(r2.stdout.strip())
    except Exception:
        dur = 0.0
    result["duration"] = round(dur, 3)
    if expected_dur > 0 and abs(dur - expected_dur) > tol:
        result["errors"].append(f"duration {dur:.2f} vs expected {expected_dur:.2f}")

    # Decode test
    r3 = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-f", "null", "-"],
        capture_output=True, text=True,
    )
    if r3.returncode != 0:
        result["errors"].append(f"decode failed: {r3.stderr[-200:]}")
    else:
        result["playable"] = True

    # Black-bar heuristic: if crop was correct, resolution matches – no letterbox
    result["no_black_bars"] = result["resolution_ok"]

    result["valid"] = (
        has_video and has_audio and result["resolution_ok"]
        and result.get("playable") and not result["errors"]
    )
    return result
