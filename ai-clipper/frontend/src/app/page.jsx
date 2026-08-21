"use client";

import { useCallback, useEffect, useRef, useState } from "react";

const API = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
const JOB_KEY = "aiclipper_job_id";

const STAGES = [
  "UPLOADING",
  "EXTRACTING_AUDIO",
  "TRANSCRIBING",
  "FINDING_CANDIDATES",
  "RANKING",
  "RENDERING",
  "COMPLETED",
];

function stageLabel(s: string, progress?) {
  const map: Record<string, string> = {
    UPLOADING: "Uploading",
    EXTRACTING_AUDIO: "Preparing audio",
    TRANSCRIBING: "Transcribing",
    FINDING_CANDIDATES: "Finding moments",
    RANKING: "Ranking clips",
    RENDERING: "Creating clips",
    COMPLETED: "Done",
    FAILED: "Failed",
  };
  let label = map[s] || s;
  if (s === "RENDERING" && progress?.render_current && progress?.render_total) {
    label = `Creating clips ${progress.render_current}/${progress.render_total}`;
  } else if (s === "RENDERING" && progress?.message?.toLowerCase().includes("rendering clip")) {
    label = progress.message.replace(/^Rendering/i, "Creating");
  }
  return label;
}

function friendlyError(raw?, message?): string {
  const t = `${raw || ""} ${message || ""}`.toLowerCase();
  if (t.includes("unsupported") || t.includes("allowed")) return "This file type is not supported. Please use MP4, MOV, WebM, or MKV.";
  if (t.includes("too large")) return "File is too large. Maximum size is 500 MB.";
  if (t.includes("too small") || t.includes("empty")) return "That file looks empty or corrupted.";
  if (t.includes("no speech") || t.includes("spoken content")) return "No speech was detected in this video. Try a video with clear spoken audio.";
  if (t.includes("too short")) return "Video is too short. Please use a video longer than a few seconds.";
  if (t.includes("too long")) return "Video is too long for this version (max 3 hours).";
  if (t.includes("could not read") || t.includes("invalid or unsupported")) return "Could not read this video. It may use an unsupported codec.";
  if (t.includes("audio extraction")) return "Could not extract audio from the video.";
  if (t.includes("transcription")) return "Transcription failed. Please try again.";
  if (t.includes("render")) return "Clip rendering failed for one or more moments.";
  if (t.includes("network") || t.includes("failed to fetch")) return "Cannot reach the server. Is the API running on port 8000?";
  if (raw && raw.length < 160) return raw;
  if (message && message.length < 160) return message;
  return "Something went wrong while processing your video. Please try again.";
}

export default function Home() {
  const [jobId, setJobId] = useState(null);
  const [progress, setProgress] = useState(null);
  const [job, setJob] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [uploadPct, setUploadPct] = useState(0);
  const [error, setError] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const [serverOk, setServerOk] = useState(null);
  const inputRef = useRef(null);
  const pollRef = useRef | null>(null);

  const stopPoll = () => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  };

  const fetchFullJob = async (id) => {
    const full = await fetch(`${API}/jobs/${id}`);
    if (!full.ok) throw new Error("Job not found");
    const data = await full.json();
    setJob(data);
    setProgress({
      id,
      status: data.status,
      stage: data.stage,
      progress: data.progress,
      message: data.message,
      error: data.error,
      clips_ready: data.clips?.length || 0,
    });
    return data;
  };

  const startPoll = useCallback((id) => {
    stopPoll();
    const tick = async () => {
      try {
        const r = await fetch(`${API}/jobs/${id}/progress`);
        if (!r.ok) {
          if (r.status === 404) {
            setError("Job not found. It may have expired.");
            stopPoll();
            localStorage.removeItem(JOB_KEY);
          }
          return;
        }
        const p = await r.json();
        setProgress(p);
        if (p.status === "completed" || p.status === "failed") {
          stopPoll();
          try {
            await fetchFullJob(id);
          } catch {
            /* keep progress state */
          }
          if (p.status === "failed") {
            setError(friendlyError(p.error, p.message));
          }
        }
      } catch {
        setServerOk(false);
      }
    };
    tick();
    pollRef.current = setInterval(tick, 1200);
  }, []);

  // Health + recover job from URL or localStorage
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const h = await fetch(`${API}/health`);
        if (!cancelled) setServerOk(h.ok);
      } catch {
        if (!cancelled) setServerOk(false);
      }

      const params = new URLSearchParams(window.location.search);
      const fromUrl = params.get("job");
      const fromStore = localStorage.getItem(JOB_KEY);
      const resumeId = fromUrl || fromStore;
      if (!resumeId) return;
      try {
        const data = await fetchFullJob(resumeId);
        if (cancelled) return;
        setJobId(resumeId);
        localStorage.setItem(JOB_KEY, resumeId);
        if (data.status === "processing") {
          startPoll(resumeId);
        }
      } catch {
        localStorage.removeItem(JOB_KEY);
      }
    })();
    return () => {
      cancelled = true;
      stopPoll();
    };
  }, [startPoll]);

  const setActiveJob = (id) => {
    setJobId(id);
    localStorage.setItem(JOB_KEY, id);
    const url = new URL(window.location.href);
    url.searchParams.set("job", id);
    window.history.replaceState({}, "", url.toString());
  };

  const clearJob = () => {
    stopPoll();
    setJob(null);
    setProgress(null);
    setJobId(null);
    setError(null);
    localStorage.removeItem(JOB_KEY);
    const url = new URL(window.location.href);
    url.searchParams.delete("job");
    window.history.replaceState({}, "", url.pathname);
  };

  const upload = async (file) => {
    setError(null);
    setJob(null);
    setProgress(null);
    setUploading(true);
    setUploadPct(0);

    try {
      const fd = new FormData();
      fd.append("file", file);

      const id = await new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open("POST", `${API}/jobs`);
        xhr.upload.onprogress = (e) => {
          if (e.lengthComputable) setUploadPct(Math.round((e.loaded / e.total) * 100));
        };
        xhr.onload = () => {
          if (xhr.status >= 200 && xhr.status < 300) {
            try {
              resolve(JSON.parse(xhr.responseText).id);
            } catch {
              reject(new Error("Invalid server response"));
            }
          } else {
            let msg = "Upload failed";
            try {
              const d = JSON.parse(xhr.responseText);
              msg = typeof d.detail === "string" ? d.detail : msg;
            } catch { /* */ }
            reject(new Error(msg));
          }
        };
        xhr.onerror = () => reject(new Error("Network error during upload"));
        xhr.send(fd);
      });

      setUploading(false);
      setActiveJob(id);
      startPoll(id);
    } catch (e) {
      setUploading(false);
      const msg = e instanceof Error ? e.message : "Upload failed";
      setError(friendlyError(msg));
    }
  };

  const onFiles = (files) => {
    if (!files || !files[0]) return;
    const f = files[0];
    if (!/\.(mp4|mov|webm|mkv|m4v)$/i.test(f.name)) {
      setError("Please upload MP4, MOV, WebM, or MKV");
      return;
    }
    if (f.size > 500 * 1024 * 1024) {
      setError("File too large (max 500 MB)");
      return;
    }
    upload(f);
  };

  const clips = job?.clips?.filter((c) => c.files) || [];
  const showProgress = uploading || (progress && progress.status === "processing");
  const showResults = job?.status === "completed" && clips.length > 0;
  const showFailed =
    !uploading &&
    (progress?.status === "failed" || job?.status === "failed" || !!error);

  return (
    <main className="mx-auto max-w-5xl px-4 py-8 sm:py-14">
      <header className="mb-8 text-center sm:mb-10">
        <h1 className="text-2xl font-semibold tracking-tight sm:text-4xl">AI Clipper</h1>
        <p className="mt-2 text-sm text-zinc-400 sm:text-base">
          Turn your long video into short-form clips.
        </p>
        {serverOk === false && (
          <p className="mt-3 text-sm text-amber-400">
            API unreachable at {API}. Start the backend on port 8000.
          </p>
        )}
      </header>

      {!showProgress && !showResults && !showFailed && (
        <div
          className={`mx-auto max-w-xl rounded-2xl border-2 border-dashed p-8 text-center transition sm:p-12
            ${dragOver ? "border-violet-400 bg-violet-500/10" : "border-zinc-700 bg-zinc-900/50"}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            onFiles(e.dataTransfer.files);
          }}
        >
          <p className="text-zinc-300">Drop video here</p>
          <p className="mt-1 text-sm text-zinc-500">or</p>
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            className="mt-4 rounded-lg bg-violet-600 px-5 py-2.5 text-sm font-medium hover:bg-violet-500 active:bg-violet-700"
          >
            Select video
          </button>
          <input
            ref={inputRef}
            type="file"
            accept="video/mp4,video/quicktime,video/webm,video/x-matroska,.mp4,.mov,.webm,.mkv"
            className="hidden"
            onChange={(e) => onFiles(e.target.files)}
          />
          <p className="mt-4 text-xs text-zinc-600">MP4, MOV, WebM, MKV · max 500 MB</p>
        </div>
      )}

      {error && showFailed && !showProgress && (
        <div className="mx-auto mt-4 max-w-xl rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-4 text-center">
          <p className="font-medium text-red-200">Something went wrong</p>
          <p className="mt-1 text-sm text-red-300/90">{error}</p>
          <button
            type="button"
            className="mt-4 text-sm text-zinc-400 underline hover:text-zinc-200"
            onClick={clearJob}
          >
            Try again
          </button>
        </div>
      )}

      {showProgress && (
        <div className="mx-auto max-w-xl rounded-2xl border border-zinc-800 bg-zinc-900/80 p-5 sm:p-6">
          <p className="mb-4 text-center text-sm text-zinc-300 sm:text-base">
            {uploading ? `Uploading… ${uploadPct}%` : progress?.message || "Processing your video…"}
          </p>
          <div className="mb-6 h-2 overflow-hidden rounded-full bg-zinc-800">
            <div
              className="h-full rounded-full bg-violet-500 transition-all duration-500"
              style={{
                width: `${uploading ? uploadPct : Math.round((progress?.progress || 0) * 100)}%`,
              }}
            />
          </div>
          <ul className="space-y-2.5 text-sm">
            {STAGES.filter((s) => s !== "FAILED").map((s) => {
              const current = progress?.stage || (uploading ? "UPLOADING" : "");
              const idx = STAGES.indexOf(s);
              const curIdx = STAGES.indexOf(current);
              const done = curIdx > idx || progress?.status === "completed";
              const active = current === s;
              return (
                <li key={s} className="flex items-center gap-2">
                  <span
                    className={`w-4 text-center ${
                      done ? "text-emerald-400" : active ? "text-violet-400" : "text-zinc-600"
                    }`}
                  >
                    {done ? "✓" : active ? "●" : "○"}
                  </span>
                  <span className={done || active ? "text-zinc-200" : "text-zinc-600"}>
                    {stageLabel(s, progress)}
                  </span>
                </li>
              );
            })}
          </ul>
          {jobId && (
            <p className="mt-4 text-center text-xs text-zinc-600">
              Job {jobId} · you can refresh this page safely
            </p>
          )}
        </div>
      )}

      {showResults && (
        <section>
          <div className="mb-6 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h2 className="text-lg font-semibold sm:text-xl">Your Clips</h2>
              <p className="text-sm text-zinc-500">
                {clips.length} clips
                {job?.source_duration ? ` · source ${Math.round(job.source_duration)}s` : ""}
                {job?.timings?.total ? ` · ${Math.round(job.timings.total)}s processing` : ""}
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <a
                href={`${API}/jobs/${jobId}/download-all`}
                className="rounded-lg border border-zinc-700 px-4 py-2 text-sm hover:bg-zinc-800"
              >
                Download all
              </a>
              <button
                type="button"
                className="rounded-lg bg-zinc-800 px-4 py-2 text-sm hover:bg-zinc-700"
                onClick={clearJob}
              >
                New video
              </button>
            </div>
          </div>

          <div className="grid gap-5 sm:grid-cols-2">
            {clips.map((c) => {
              const captioned = c.files?.captioned;
              const clean = c.files?.clean;
              const preview = captioned?.url || clean?.url || c.preview_url;
              const src = preview ? `${API}${preview}` : undefined;
              return (
                <article
                  key={c.id || c.index}
                  className="overflow-hidden rounded-2xl border border-zinc-800 bg-zinc-900"
                >
                  <div className="mx-auto aspect-[9/16] max-h-[70vh] bg-black sm:max-h-[420px]">
                    {src ? (
                      <video
                        src={src}
                        controls
                        playsInline
                        preload="metadata"
                        className="h-full w-full object-contain"
                      />
                    ) : (
                      <div className="flex h-full items-center justify-center text-zinc-600">
                        No preview
                      </div>
                    )}
                  </div>
                  <div className="space-y-2 p-4">
                    <div className="flex items-start justify-between gap-2">
                      <h3 className="text-sm font-medium leading-snug sm:text-base">
                        {c.title || `Clip #${c.index}`}
                      </h3>
                      <span className="shrink-0 rounded-full bg-violet-500/20 px-2 py-0.5 text-xs text-violet-300">
                        {Math.round(c.score)}
                      </span>
                    </div>
                    <p className="text-xs text-zinc-500">
                      Clip #{c.index} · {Number(c.duration).toFixed(1)}s
                      {c.start != null ? ` · ${c.start.toFixed(1)}–${c.end.toFixed(1)}s` : ""}
                    </p>
                    {c.reason && (
                      <p className="line-clamp-2 text-xs text-zinc-400">{c.reason}</p>
                    )}
                    <div className="flex flex-wrap gap-2 pt-1">
                      {captioned && (
                        <a
                          href={`${API}${captioned.url}`}
                          download={captioned.filename}
                          className="rounded-md bg-violet-600 px-3 py-1.5 text-xs font-medium hover:bg-violet-500"
                        >
                          Download
                        </a>
                      )}
                      {clean && (
                        <a
                          href={`${API}${clean.url}`}
                          download={clean.filename}
                          className="rounded-md border border-zinc-600 px-3 py-1.5 text-xs hover:bg-zinc-800"
                        >
                          Download clean
                        </a>
                      )}
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        </section>
      )}

      <footer className="mt-12 text-center text-xs text-zinc-600 sm:mt-16">
        Local AI Clipper · no account required
      </footer>
    </main>
  );
}
