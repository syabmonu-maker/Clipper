#!/usr/bin/env python3
"""
Local AI Clipping Engine

Usage:
  python3 run_clipper.py input.mp4 [--top N] [--out DIR]

Fully local: Faster-Whisper + heuristic Engagement Potential scoring + FFmpeg.
Claude ranking is optional (ANTHROPIC_API_KEY).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline.candidates import detect_candidates, refine_boundaries, select_diverse_top
from providers.base import RankedClip
from providers.ranking import ClaudeRankingProvider, LocalHeuristicRankingProvider
from providers.renderer import FFmpegRenderer, validate_output
from providers.transcription import FasterWhisperProvider
from providers.captions import CaptionStyle, DEFAULT_STYLE
from providers.framing import get_strategy


def get_duration(path: str) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True,
    )
    return float(r.stdout.strip())


def extract_audio(source: str, out_wav: str) -> float:
    t0 = time.perf_counter()
    cmd = ["ffmpeg", "-y", "-i", source, "-vn", "-acodec", "pcm_s16le",
           "-ar", "16000", "-ac", "1", out_wav]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Audio extract failed: {r.stderr[-500:]}")
    return time.perf_counter() - t0


def validate_clip(path: str) -> dict:
    dur = get_duration(path)
    size = Path(path).stat().st_size
    # Decode test
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-f", "null", "-"],
        capture_output=True, text=True,
    )
    if r.returncode != 0 or size < 2000 or dur < 0.5:
        raise RuntimeError(f"Invalid clip {path}: size={size} dur={dur} err={r.stderr[-200:]}")
    # Check roughly 9:16
    r2 = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
        capture_output=True, text=True,
    )
    wh = r2.stdout.strip()
    return {"duration": dur, "size_bytes": size, "resolution": wh, "playable": True}


def main():
    ap = argparse.ArgumentParser(description="Local AI video clipper")
    ap.add_argument("input", help="Source video path")
    ap.add_argument("--top", type=int, default=5, help="Number of top clips to render")
    ap.add_argument("--out", default=None, help="Output directory (default: output/<job_id>)")
    ap.add_argument("--model", default="base", help="Whisper model size (tiny/base/small)")
    ap.add_argument("--aspect", default="9:16", help="Output aspect (only 9:16 supported)")
    ap.add_argument("--captions", default="on", choices=["on", "off", "both"],
                    help="Captions: on (captioned only), off (clean only), both (variants)")
    ap.add_argument("--caption-style", default="default", help="Caption style name")
    ap.add_argument("--framing", default="center", help="Framing strategy: center|smart|face|speaker")
    args = ap.parse_args()

    source = Path(args.input).resolve()
    if not source.exists():
        print(f"Not found: {source}")
        sys.exit(1)

    job_id = uuid.uuid4().hex[:10]
    out_root = Path(args.out) if args.out else Path("output") / job_id
    out_root.mkdir(parents=True, exist_ok=True)
    work = out_root / "_work"
    for sub in ["audio", "transcript", "candidates"]:
        (work / sub).mkdir(parents=True, exist_ok=True)

    report = {
        "job_id": job_id,
        "source": str(source),
        "timings": {},
        "errors": [],
        "warnings": [],
        "clips": [],
    }

    print("=" * 64)
    print(f"LOCAL AI CLIPPER  job={job_id}")
    print("=" * 64)

    video_duration = get_duration(str(source))
    report["source_duration"] = video_duration
    print(f"Source duration: {video_duration:.1f}s ({video_duration/60:.1f} min)")

    # Audio
    audio_path = str(work / "audio" / "audio.wav")
    t_audio = extract_audio(str(source), audio_path)
    report["timings"]["audio_extraction"] = round(t_audio, 2)
    print(f"Audio extraction: {t_audio:.1f}s")

    # Transcribe
    stt = FasterWhisperProvider(model_size=args.model, device="cpu", compute_type="int8")
    t0 = time.perf_counter()
    transcript = stt.transcribe(audio_path)
    t_stt = time.perf_counter() - t0
    report["timings"]["transcription"] = round(t_stt, 2)
    report["transcript_duration"] = transcript.duration
    report["num_segments"] = len(transcript.segments)
    with open(work / "transcript" / "transcript.json", "w") as f:
        json.dump({
            "text": transcript.text,
            "duration": transcript.duration,
            "language": transcript.language,
            "segments": [
                {"start": s.start, "end": s.end, "text": s.text,
                 "words": [{"w": w.word, "s": w.start, "e": w.end} for w in s.words]}
                for s in transcript.segments
            ],
        }, f, indent=2)
    print(f"Transcription: {t_stt:.1f}s | segments={len(transcript.segments)} | lang={transcript.language}")

    if not transcript.segments:
        report["errors"].append("Empty transcript")
        _finish(out_root, report)
        sys.exit(1)

    # Candidates
    t0 = time.perf_counter()
    candidates = detect_candidates(transcript, min_dur=12.0, max_dur=55.0, max_candidates=40)
    t_cand = time.perf_counter() - t0
    report["timings"]["candidate_detection"] = round(t_cand, 2)
    report["num_candidates"] = len(candidates)
    with open(work / "candidates" / "raw.json", "w") as f:
        json.dump([{"start": c.start, "end": c.end, "score_hint": c.score_hint,
                    "text": c.text[:200], "reason": c.reason_hint} for c in candidates], f, indent=2)
    print(f"Candidates: {len(candidates)} in {t_cand:.2f}s")

    if not candidates:
        report["errors"].append("No candidates")
        _finish(out_root, report)
        sys.exit(1)

    # Rank
    t0 = time.perf_counter()
    try:
        ranker = ClaudeRankingProvider()
        report["ranking_provider"] = "claude"
    except RuntimeError:
        ranker = LocalHeuristicRankingProvider()
        report["ranking_provider"] = "local_heuristic"
        report["warnings"].append("No ANTHROPIC_API_KEY – using local Engagement Potential scoring")
    ranked = ranker.rank(candidates, video_duration)
    t_rank = time.perf_counter() - t0
    report["timings"]["ranking"] = round(t_rank, 2)
    report["num_ranked"] = len(ranked)

    # Refine boundaries
    refined = []
    for r in ranked:
        s, e = refine_boundaries(r.start, r.end, transcript)
        r.start, r.end = s, e
        if e - s >= 8.0:
            refined.append(r)
    ranked = refined
    with open(work / "candidates" / "ranked.json", "w") as f:
        json.dump([{
            "start": r.start, "end": r.end, "score": r.score,
            "reason": r.reason, "hook": r.hook, "standalone": r.standalone,
            "title": r.suggested_title,
        } for r in ranked], f, indent=2)
    print(f"Ranking ({report['ranking_provider']}): {t_rank:.2f}s → {len(ranked)} ranked")

    top = select_diverse_top(ranked, k=args.top, min_gap=20.0)
    if not top:
        report["errors"].append("No valid ranked clips after boundary refine")
        _finish(out_root, report)
        sys.exit(1)

    # Render top clips – professional 9:16 + optional caption variants
    framing = get_strategy(args.framing)
    cap_style = DEFAULT_STYLE  # future: load named styles
    renderer = FFmpegRenderer(framing=framing, caption_style=cap_style)
    report["timings"]["clip_rendering"] = {}
    report["source_meta"] = {}
    all_words = []
    for seg in transcript.segments:
        all_words.extend(seg.words)

    want_cap = args.captions in ("on", "both")
    want_clean = args.captions in ("off", "both")
    # Default: captioned is primary output name clip_XX.mp4
    if args.captions == "off":
        want_cap, want_clean = False, True

    for i, clip in enumerate(top, 1):
        basename = f"clip_{i:02d}"
        t0 = time.perf_counter()
        try:
            variants = renderer.render_variants(
                str(source), clip.start, clip.end,
                out_dir=str(out_root),
                basename=basename,
                words=all_words,
                transcript=transcript,
                with_captions=want_cap,
                without_captions=want_clean,
            )
            t_r = time.perf_counter() - t0
            report["timings"]["clip_rendering"][f"clip_{i}"] = round(t_r, 2)

            entry = {
                "index": i,
                "start": round(clip.start, 2),
                "end": round(clip.end, 2),
                "score": clip.score,
                "title": clip.suggested_title,
                "reason": clip.reason,
                "hook": clip.hook,
                "standalone": clip.standalone,
                "render_time_s": round(t_r, 2),
                "variants": {},
            }
            for vname, vdata in variants.items():
                val = vdata["validation"]
                entry["variants"][vname] = {
                    "file": Path(vdata["path"]).name,
                    "duration": val.get("duration"),
                    "resolution": f"{val.get('width')}x{val.get('height')}",
                    "size_bytes": val.get("size_bytes"),
                    "valid": val.get("valid"),
                    "playable": val.get("playable"),
                    "errors": val.get("errors", []),
                    "render_time": vdata["render_time"],
                }
                status = "✓" if val.get("valid") else "✗"
                print(f"  {status} {Path(vdata['path']).name}  {clip.start:.1f}-{clip.end:.1f}s  "
                      f"score={clip.score:.0f}  {val.get('width')}x{val.get('height')}  "
                      f"\"{clip.suggested_title[:40]}\"")
            # Convenience: also copy primary to clip_XX.mp4
            primary = variants.get("captioned") or variants.get("clean")
            if primary:
                primary_path = Path(primary["path"])
                convenience = out_root / f"{basename}.mp4"
                if not convenience.exists() or convenience.resolve() != primary_path.resolve():
                    import shutil
                    shutil.copy2(primary_path, convenience)
                entry["file"] = f"{basename}.mp4"
                entry["duration"] = primary["validation"].get("duration")
                entry["size_bytes"] = primary["validation"].get("size_bytes")
                entry["resolution"] = f"{primary['validation'].get('width')}x{primary['validation'].get('height')}"
                entry["playable"] = primary["validation"].get("playable")
                entry["valid"] = primary["validation"].get("valid")
            report["clips"].append(entry)
        except Exception as e:
            report["errors"].append(f"clip {i}: {e}")
            print(f"  ✗ clip {i} failed: {e}")

    # Totals
    total = (
        report["timings"].get("audio_extraction", 0)
        + report["timings"].get("transcription", 0)
        + report["timings"].get("candidate_detection", 0)
        + report["timings"].get("ranking", 0)
        + sum(report["timings"].get("clip_rendering", {}).values())
    )
    report["timings"]["total"] = round(total, 2)
    _finish(out_root, report)
    _print_summary(report, out_root)
    return 0 if report["clips"] and not report["errors"] else 1


def _finish(out_root: Path, report: dict):
    with open(out_root / "report.json", "w") as f:
        json.dump(report, f, indent=2)


def _print_summary(report: dict, out_root: Path):
    print("\n" + "=" * 64)
    print("REPORT")
    print("=" * 64)
    print(f"Source duration:     {report.get('source_duration', 0):.1f}s")
    t = report["timings"]
    print(f"Audio extraction:    {t.get('audio_extraction', 0):.1f}s")
    print(f"Transcription:       {t.get('transcription', 0):.1f}s")
    print(f"Candidate detection: {t.get('candidate_detection', 0):.1f}s")
    print(f"Ranking:             {t.get('ranking', 0):.1f}s  ({report.get('ranking_provider')})")
    print(f"Rendering:")
    for k, v in t.get("clip_rendering", {}).items():
        print(f"  {k}:             {v:.1f}s")
    print(f"TOTAL:               {t.get('total', 0):.1f}s")
    print(f"\nCandidates: {report.get('num_candidates', 0)} → ranked {report.get('num_ranked', 0)}")
    print(f"Clips written to: {out_root}")
    for c in report.get("clips", []):
        print(f"  {c['file']}  {c['start']:.1f}-{c['end']:.1f}s ({c['duration']:.1f}s)  "
              f"score={c['score']:.0f}  {c['resolution']}  playable={c['playable']}")
        print(f"    title: {c['title']}")
        print(f"    why:   {c['reason']}")
    if report.get("warnings"):
        print("\nWarnings:")
        for w in report["warnings"]:
            print(f"  - {w}")
    if report.get("errors"):
        print("\nErrors:")
        for e in report["errors"]:
            print(f"  - {e}")
    print("=" * 64)


if __name__ == "__main__":
    sys.exit(main())
