#!/usr/bin/env python3
"""
POC: Long video → audio → transcript → candidates → rank → render top-3 clips.

Usage:
  python run_poc.py /path/to/video.mp4

Env (optional):
  ANTHROPIC_API_KEY  – enables real Claude ranking
  GROQ_API_KEY       – reserved for future Groq STT
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

# Local imports
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline.candidates import detect_candidates
from providers.base import RankedClip
from providers.ranking import ClaudeRankingProvider, HeuristicRankingProvider
from providers.renderer import FFmpegRenderer
from providers.transcription import FasterWhisperProvider


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "jobs"


def get_duration(path: str) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True,
    )
    return float(r.stdout.strip())


def extract_audio(source: str, out_wav: str) -> float:
    t0 = time.perf_counter()
    cmd = [
        "ffmpeg", "-y", "-i", source,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        out_wav,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Audio extract failed: {r.stderr[-500:]}")
    return time.perf_counter() - t0


def validate_clip(path: str) -> dict:
    """Return duration + size; raise if unreadable."""
    dur = get_duration(path)
    size = Path(path).stat().st_size
    if size < 2000 or dur < 0.5:
        raise RuntimeError(f"Invalid clip {path}: size={size} dur={dur}")
    return {"duration": dur, "size_bytes": size}


def main():
    if len(sys.argv) < 2:
        print("Usage: python run_poc.py <video.mp4>")
        sys.exit(1)

    source = Path(sys.argv[1]).resolve()
    if not source.exists():
        print(f"Source not found: {source}")
        sys.exit(1)

    job_id = uuid.uuid4().hex[:12]
    job_dir = DATA / job_id
    for sub in ["source", "audio", "transcript", "candidates", "clips", "metadata"]:
        (job_dir / sub).mkdir(parents=True, exist_ok=True)

    # Copy source reference
    src_copy = job_dir / "source" / source.name
    if not src_copy.exists():
        shutil.copy2(source, src_copy)

    report = {
        "job_id": job_id,
        "source": str(source),
        "timings": {},
        "errors": [],
        "warnings": [],
    }

    print("=" * 60)
    print(f"POC JOB {job_id}")
    print("=" * 60)

    # 1. Duration
    t0 = time.perf_counter()
    video_duration = get_duration(str(source))
    report["source_duration"] = video_duration
    report["timings"]["probe"] = time.perf_counter() - t0
    print(f"SOURCE VIDEO  Duration: {video_duration:.1f}s ({video_duration/60:.1f} min)")

    # 2. Audio extraction
    audio_path = str(job_dir / "audio" / "audio.wav")
    t_audio = extract_audio(str(source), audio_path)
    report["timings"]["audio_extraction"] = t_audio
    print(f"Audio extraction: {t_audio:.1f}s")

    # 3. Transcription
    stt = FasterWhisperProvider(model_size="base", device="cpu", compute_type="int8")
    t0 = time.perf_counter()
    transcript = stt.transcribe(audio_path)
    t_stt = time.perf_counter() - t0
    report["timings"]["transcription"] = t_stt
    report["transcript_duration"] = transcript.duration
    report["num_segments"] = len(transcript.segments)
    # Save transcript
    with open(job_dir / "transcript" / "transcript.json", "w") as f:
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

    # 4. Candidate detection
    t0 = time.perf_counter()
    candidates = detect_candidates(transcript, min_dur=12.0, max_dur=55.0, max_candidates=25)
    t_cand = time.perf_counter() - t0
    report["timings"]["candidate_detection"] = t_cand
    report["num_candidates"] = len(candidates)
    with open(job_dir / "candidates" / "raw_candidates.json", "w") as f:
        json.dump([{"start": c.start, "end": c.end, "text": c.text, "score_hint": c.score_hint} for c in candidates], f, indent=2)
    print(f"Candidate detection: {t_cand:.1f}s | candidates={len(candidates)}")

    if not candidates:
        report["errors"].append("No candidates found")
        print("ERROR: No candidates – cannot continue")
        _write_report(job_dir, report)
        sys.exit(1)

    # 5. Ranking
    t0 = time.perf_counter()
    try:
        ranker = ClaudeRankingProvider()
        report["ranking_provider"] = "claude"
    except RuntimeError:
        ranker = HeuristicRankingProvider()
        report["ranking_provider"] = "heuristic"
        report["warnings"].append("ANTHROPIC_API_KEY not set – used HeuristicRankingProvider")
    ranked = ranker.rank(candidates, video_duration)
    t_rank = time.perf_counter() - t0
    report["timings"]["ranking"] = t_rank
    report["num_ranked"] = len(ranked)
    report["num_sent_to_ranker"] = min(25, len(candidates))

    # Validate timestamps
    valid_ranked: list[RankedClip] = []
    for r in ranked:
        if r.start < 0 or r.end > video_duration + 0.5 or r.end <= r.start:
            report["warnings"].append(f"Dropped invalid timestamps {r.start}-{r.end}")
            continue
        r.start = max(0.0, r.start)
        r.end = min(video_duration, r.end)
        valid_ranked.append(r)
    ranked = valid_ranked
    with open(job_dir / "candidates" / "ranked.json", "w") as f:
        json.dump([{
            "start": r.start, "end": r.end, "score": r.score,
            "reason": r.reason, "hook": r.hook, "standalone": r.standalone,
            "suggested_title": r.suggested_title,
        } for r in ranked], f, indent=2)
    print(f"Ranking ({report['ranking_provider']}): {t_rank:.1f}s | ranked={len(ranked)}")

    # 6. Select top 3 and render
    top3 = ranked[:3]
    if not top3:
        report["errors"].append("No valid ranked clips")
        _write_report(job_dir, report)
        sys.exit(1)

    renderer = FFmpegRenderer()
    report["timings"]["clip_rendering"] = {}
    report["clips"] = []
    for i, clip in enumerate(top3, 1):
        out = str(job_dir / "clips" / f"clip_{i:02d}_{clip.start:.0f}_{clip.end:.0f}.mp4")
        t0 = time.perf_counter()
        try:
            renderer.render_clip(str(source), clip.start, clip.end, out)
            meta = validate_clip(out)
            t_r = time.perf_counter() - t0
            report["timings"]["clip_rendering"][f"clip_{i}"] = t_r
            report["clips"].append({
                "index": i,
                "path": out,
                "start": clip.start,
                "end": clip.end,
                "score": clip.score,
                "title": clip.suggested_title,
                "reason": clip.reason,
                "file_size_bytes": meta["size_bytes"],
                "rendered_duration": meta["duration"],
                "render_time_s": t_r,
            })
            print(f"  Clip {i}: {clip.start:.1f}-{clip.end:.1f}s  score={clip.score:.1f}  \"{clip.suggested_title[:50]}\"")
        except Exception as e:
            report["errors"].append(f"Clip {i} render failed: {e}")
            print(f"  Clip {i} FAILED: {e}")

    total = sum(report["timings"].get(k, 0) if isinstance(report["timings"].get(k), (int, float)) else 0
                for k in ["audio_extraction", "transcription", "candidate_detection", "ranking"])
    total += sum(report["timings"]["clip_rendering"].values())
    report["timings"]["total"] = total

    _write_report(job_dir, report)
    _print_summary(report)
    print(f"\nArtifacts: {job_dir}")
    return 0 if not report["errors"] else 1


def _write_report(job_dir: Path, report: dict):
    with open(job_dir / "metadata" / "report.json", "w") as f:
        json.dump(report, f, indent=2)


def _print_summary(report: dict):
    print("\n" + "=" * 60)
    print("BENCHMARK REPORT")
    print("=" * 60)
    print(f"SOURCE VIDEO")
    print(f"  Duration:           {report.get('source_duration', 0):.1f}s")
    print(f"PIPELINE")
    t = report["timings"]
    print(f"  Audio extraction:   {t.get('audio_extraction', 0):.1f}s")
    print(f"  Transcription:      {t.get('transcription', 0):.1f}s")
    print(f"  Candidate detection:{t.get('candidate_detection', 0):.1f}s")
    print(f"  Ranking ({report.get('ranking_provider')}): {t.get('ranking', 0):.1f}s")
    print(f"  Clip rendering:")
    for k, v in t.get("clip_rendering", {}).items():
        print(f"    {k}:            {v:.1f}s")
    print(f"  TOTAL:               {t.get('total', 0):.1f}s")
    print()
    print(f"  Candidates found:   {report.get('num_candidates', 0)}")
    print(f"  Sent to ranker:     {report.get('num_sent_to_ranker', 0)}")
    print(f"  Ranked returned:    {report.get('num_ranked', 0)}")
    print(f"  Clips rendered:     {len(report.get('clips', []))}")
    for c in report.get("clips", []):
        print(f"    #{c['index']}  {c['start']:.1f}-{c['end']:.1f}s  "
              f"{c['file_size_bytes']/1024:.0f} KB  score={c['score']:.1f}  {c['title'][:40]}")
    if report.get("warnings"):
        print("\nWARNINGS:")
        for w in report["warnings"]:
            print(f"  - {w}")
    if report.get("errors"):
        print("\nERRORS:")
        for e in report["errors"]:
            print(f"  - {e}")
    print("=" * 60)


if __name__ == "__main__":
    sys.exit(main())
