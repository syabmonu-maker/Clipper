"""
FastAPI wrapper around the existing clipping pipeline.
Does not reimplement transcription/ranking/rendering logic.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

# Make pipeline importable
ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT))

JOBS_DIR = ROOT / "data" / "web_jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_BYTES = 500 * 1024 * 1024  # 500 MB
ALLOWED_EXT = {".mp4", ".mov", ".webm", ".mkv", ".m4v"}

app = FastAPI(title="AI Clipper API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job registry (filesystem is source of truth)
_jobs: Dict[str, Dict[str, Any]] = {}
_lock = threading.Lock()


class JobStatus(BaseModel):
    id: str
    status: str
    stage: str
    progress: float
    message: str
    error: Optional[str] = None
    clips: List[Dict[str, Any]] = []
    source_duration: Optional[float] = None
    timings: Dict[str, Any] = {}


def _safe_filename(name: str) -> str:
    base = Path(name).name
    base = re.sub(r"[^\w.\- ]", "_", base)
    base = base.strip("._ ") or "video"
    if len(base) > 120:
        base = base[:120]
    return base


def _job_dir(job_id: str) -> Path:
    # Prevent path traversal
    if not re.match(r"^[a-f0-9]{12}$", job_id):
        raise HTTPException(400, "Invalid job id")
    d = JOBS_DIR / job_id
    # Resolve and ensure still under JOBS_DIR
    resolved = d.resolve()
    if not str(resolved).startswith(str(JOBS_DIR.resolve())):
        raise HTTPException(400, "Invalid job path")
    return resolved


def _write_status(job_id: str, **kwargs):
    with _lock:
        job = _jobs.get(job_id, {"id": job_id})
        job.update(kwargs)
        job["updated_at"] = time.time()
        _jobs[job_id] = job
        d = _job_dir(job_id)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "status.json", "w") as f:
            json.dump(job, f, indent=2, default=str)


def _load_status(job_id: str) -> Dict[str, Any]:
    with _lock:
        if job_id in _jobs:
            return dict(_jobs[job_id])
    d = JOBS_DIR / job_id
    status_path = d / "status.json"
    if status_path.exists():
        data = json.loads(status_path.read_text())
        with _lock:
            _jobs[job_id] = data
        return data
    raise HTTPException(404, "Job not found")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/jobs")
async def create_job(file: UploadFile = File(...)):
    """Upload a video and start processing."""
    if not file.filename:
        raise HTTPException(400, "No filename")
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, f"Unsupported format. Allowed: {', '.join(sorted(ALLOWED_EXT))}")

    job_id = uuid.uuid4().hex[:12]
    d = _job_dir(job_id)
    d.mkdir(parents=True, exist_ok=True)
    (d / "clips").mkdir(exist_ok=True)
    (d / "source").mkdir(exist_ok=True)

    safe_name = _safe_filename(file.filename)
    dest = d / "source" / safe_name

    # Stream write with size limit
    size = 0
    try:
        with open(dest, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    out.close()
                    shutil.rmtree(d, ignore_errors=True)
                    raise HTTPException(400, f"File too large (max {MAX_UPLOAD_BYTES // (1024*1024)} MB)")
                out.write(chunk)
    except HTTPException:
        raise
    except Exception as e:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(500, "Upload failed") from e

    if size < 1000:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, "File too small or empty")

    _write_status(
        job_id,
        status="processing",
        stage="UPLOADING",
        progress=0.05,
        message="Upload complete",
        error=None,
        clips=[],
        filename=safe_name,
        source_path=str(dest),
        created_at=time.time(),
    )

    # Background processing
    t = threading.Thread(target=_run_pipeline, args=(job_id, str(dest)), daemon=True)
    t.start()

    return {"id": job_id, "status": "processing"}


def _run_pipeline(job_id: str, source_path: str):
    """Run the existing clipping engine; update status at each stage."""
    try:
        from providers.transcription import FasterWhisperProvider
        from pipeline.candidates import detect_candidates, refine_boundaries, select_diverse_top
        from providers.ranking import LocalHeuristicRankingProvider
        from providers.renderer import FFmpegRenderer
        from providers.framing import get_strategy
        from providers.captions import DEFAULT_STYLE
    except Exception as e:
        _write_status(job_id, status="failed", stage="FAILED", progress=0,
                      message="Pipeline import failed", error="Server configuration error")
        return

    d = _job_dir(job_id)
    timings: Dict[str, float] = {}

    def stage(name: str, prog: float, msg: str):
        _write_status(job_id, status="processing", stage=name, progress=prog, message=msg)

    try:
        # Duration
        stage("EXTRACTING_AUDIO", 0.08, "Reading video metadata")
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", source_path],
            capture_output=True, text=True, timeout=60,
        )
        try:
            duration = float(r.stdout.strip())
        except Exception:
            _write_status(job_id, status="failed", stage="FAILED", progress=0,
                          message="Could not read video", error="Invalid or unsupported video file")
            return
        if duration < 5:
            _write_status(job_id, status="failed", stage="FAILED", progress=0,
                          message="Video too short", error="Video must be at least 5 seconds")
            return
        if duration > 3 * 3600:
            _write_status(job_id, status="failed", stage="FAILED", progress=0,
                          message="Video too long", error="Video must be under 3 hours for this version")
            return

        # Audio extract
        stage("EXTRACTING_AUDIO", 0.12, "Extracting audio")
        audio_path = str(d / "audio.wav")
        t0 = time.perf_counter()
        ar = subprocess.run(
            ["ffmpeg", "-y", "-i", source_path, "-vn", "-acodec", "pcm_s16le",
             "-ar", "16000", "-ac", "1", audio_path],
            capture_output=True, text=True, timeout=600,
        )
        timings["audio"] = time.perf_counter() - t0
        if ar.returncode != 0:
            _write_status(job_id, status="failed", stage="FAILED", progress=0,
                          message="Audio extraction failed", error="Could not extract audio from video")
            return

        # Transcribe
        stage("TRANSCRIBING", 0.20, "Transcribing speech")
        stt = FasterWhisperProvider(model_size="tiny", device="cpu", compute_type="int8")
        t0 = time.perf_counter()
        transcript = stt.transcribe(audio_path)
        timings["transcription"] = time.perf_counter() - t0
        if not transcript.segments:
            _write_status(job_id, status="failed", stage="FAILED", progress=0,
                          message="No speech detected", error="Could not find spoken content in the video")
            return

        with open(d / "transcript.json", "w") as f:
            json.dump({
                "text": transcript.text,
                "duration": transcript.duration,
                "segments": [{"start": s.start, "end": s.end, "text": s.text} for s in transcript.segments],
            }, f)

        # Candidates
        stage("FINDING_CANDIDATES", 0.55, "Finding interesting moments")
        t0 = time.perf_counter()
        candidates = detect_candidates(transcript, min_dur=10.0, max_dur=55.0, max_candidates=40)
        timings["candidates"] = time.perf_counter() - t0
        if not candidates:
            _write_status(job_id, status="failed", stage="FAILED", progress=0,
                          message="No moments found", error="Could not find clip-worthy moments")
            return

        # Rank
        stage("RANKING", 0.62, "Ranking clips")
        t0 = time.perf_counter()
        ranker = LocalHeuristicRankingProvider()
        ranked = ranker.rank(candidates, duration)
        for rclip in ranked:
            s, e = refine_boundaries(rclip.start, rclip.end, transcript)
            rclip.start, rclip.end = s, e
        ranked = [r for r in ranked if r.end - r.start >= 8]
        top = select_diverse_top(ranked, k=5, min_gap=15.0)
        timings["ranking"] = time.perf_counter() - t0

        if not top:
            _write_status(job_id, status="failed", stage="FAILED", progress=0,
                          message="No clips selected", error="Ranking produced no usable clips")
            return

        # Render
        stage("RENDERING", 0.68, f"Rendering clip 0/{len(top)}")
        renderer = FFmpegRenderer(framing=get_strategy("center"), caption_style=DEFAULT_STYLE)
        all_words = []
        for seg in transcript.segments:
            all_words.extend(seg.words)

        clips_out: List[Dict[str, Any]] = []
        clips_dir = d / "clips"
        t_render_total = 0.0

        for i, clip in enumerate(top, 1):
            _write_status(job_id, status="processing", stage="RENDERING",
                          progress=0.68 + 0.28 * (i - 1) / max(1, len(top)),
                          message=f"Rendering clip {i}/{len(top)}",
                          render_current=i, render_total=len(top))
            basename = f"clip_{i:02d}"
            t0 = time.perf_counter()
            try:
                # Sequential single-variant render to stay within RAM limits
                variants = renderer.render_variants(
                    source_path, clip.start, clip.end,
                    out_dir=str(clips_dir),
                    basename=basename,
                    words=all_words,
                    transcript=transcript,
                    with_captions=True,
                    without_captions=False,
                )
                elapsed = time.perf_counter() - t0
                t_render_total += elapsed

                entry: Dict[str, Any] = {
                    "index": i,
                    "id": f"{job_id}_{i}",
                    "start": round(clip.start, 2),
                    "end": round(clip.end, 2),
                    "duration": round(clip.end - clip.start, 2),
                    "score": round(clip.score, 1),
                    "title": clip.suggested_title,
                    "reason": clip.reason,
                    "hook": clip.hook,
                    "files": {},
                }
                for vname, vdata in variants.items():
                    fname = Path(vdata["path"]).name
                    entry["files"][vname] = {
                        "filename": fname,
                        "url": f"/jobs/{job_id}/clips/{fname}",
                        "size_bytes": vdata["validation"].get("size_bytes"),
                        "valid": vdata["validation"].get("valid"),
                        "duration": vdata["validation"].get("duration"),
                        "resolution": f"{vdata['validation'].get('width')}x{vdata['validation'].get('height')}",
                    }
                # Primary convenience file
                primary = variants.get("captioned") or variants.get("clean")
                if primary:
                    entry["preview_url"] = f"/jobs/{job_id}/clips/{Path(primary['path']).name}"
                    entry["duration"] = primary["validation"].get("duration", entry["duration"])
                clips_out.append(entry)
            except Exception as e:
                # Continue with other clips
                clips_out.append({
                    "index": i, "id": f"{job_id}_{i}",
                    "error": "Render failed for this clip",
                    "start": clip.start, "end": clip.end, "score": clip.score,
                    "title": clip.suggested_title,
                })

        timings["rendering"] = t_render_total
        timings["total"] = sum(timings.values())

        _write_status(
            job_id,
            status="completed",
            stage="COMPLETED",
            progress=1.0,
            message=f"Created {len([c for c in clips_out if 'files' in c])} clips",
            error=None,
            clips=clips_out,
            source_duration=duration,
            timings={k: round(v, 2) for k, v in timings.items()},
        )
    except Exception as e:
        # Log internal detail server-side only; client gets safe message
        try:
            err_path = _job_dir(job_id) / "error.log"
            err_path.write_text(repr(e))
        except Exception:
            pass
        _write_status(
            job_id,
            status="failed",
            stage="FAILED",
            progress=0,
            message="Processing failed",
            error="An unexpected error occurred while processing your video",
        )


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    return _load_status(job_id)


@app.get("/jobs/{job_id}/progress")
def get_progress(job_id: str):
    s = _load_status(job_id)
    return {
        "id": job_id,
        "status": s.get("status"),
        "stage": s.get("stage"),
        "progress": s.get("progress", 0),
        "message": s.get("message", ""),
        "error": s.get("error"),
        "clips_ready": len(s.get("clips") or []),
        "render_current": s.get("render_current"),
        "render_total": s.get("render_total"),
        "source_duration": s.get("source_duration"),
    }


@app.get("/jobs/{job_id}/clips")
def list_clips(job_id: str):
    s = _load_status(job_id)
    return {"id": job_id, "clips": s.get("clips") or []}


@app.get("/jobs/{job_id}/clips/{filename}")
def download_clip(job_id: str, filename: str):
    # Sanitize filename
    if ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(400, "Invalid filename")
    if not re.match(r"^[\w.\-]+$", filename):
        raise HTTPException(400, "Invalid filename")
    path = _job_dir(job_id) / "clips" / filename
    if not path.exists() or not path.is_file():
        raise HTTPException(404, "Clip not found")
    # Ensure still under job clips dir
    if not str(path.resolve()).startswith(str((_job_dir(job_id) / "clips").resolve())):
        raise HTTPException(400, "Invalid path")
    return FileResponse(
        path,
        media_type="video/mp4",
        filename=filename,
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )


@app.get("/jobs/{job_id}/download-all")
def download_all(job_id: str):
    """ZIP all clips (streaming write to disk, not RAM)."""
    import zipfile
    s = _load_status(job_id)
    if s.get("status") != "completed":
        raise HTTPException(400, "Job not completed")
    d = _job_dir(job_id)
    clips_dir = d / "clips"
    zip_path = d / "all_clips.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
        for f in sorted(clips_dir.glob("*.mp4")):
            zf.write(f, f.name)
    return FileResponse(zip_path, media_type="application/zip", filename=f"clips_{job_id}.zip")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
