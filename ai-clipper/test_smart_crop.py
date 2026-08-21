#!/usr/bin/env python3
"""Phase 5 smart crop validation harness."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from providers.framing import SmartCropStrategy, CenterCropStrategy, get_strategy
from providers.renderer import FFmpegRenderer, validate_output
from providers.captions import DEFAULT_STYLE

OUT = Path("test_smart/out")
OUT.mkdir(parents=True, exist_ok=True)


def probe(path: str):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,duration", "-show_entries", "format=duration",
         "-of", "json", path],
        capture_output=True, text=True,
    )
    info = json.loads(r.stdout)
    w = h = 0
    for s in info.get("streams", []):
        w = int(s.get("width") or 0)
        h = int(s.get("height") or 0)
    dur = float(info.get("format", {}).get("duration") or 0)
    return w, h, dur


def run_case(name: str, source: str, start: float = 0.0, end: float | None = None):
    print(f"\n{'='*60}\nCASE: {name}\n  source={source}")
    w, h, dur = probe(source)
    if end is None:
        end = min(dur, 12.0)
    print(f"  src={w}x{h}  clip={start:.1f}-{end:.1f}s ({end-start:.1f}s)")

    smart = SmartCropStrategy(sample_fps=3.0)
    t0 = time.perf_counter()
    frame = smart.build_for_clip(source, start, end, w, h)
    analysis_t = time.perf_counter() - t0
    report = dict(smart.last_report)
    report["analysis_total"] = round(analysis_t, 3)
    report["description"] = frame.description
    print(f"  framing: {frame.description}")
    print(f"  report: {json.dumps(report, indent=2)}")

    out_path = str(OUT / f"{name}_smart.mp4")
    renderer = FFmpegRenderer(framing=smart, caption_style=DEFAULT_STYLE)
    t1 = time.perf_counter()
    # Re-use strategy so last_report is same; renderer will call build_for_clip again
    renderer.render(source, start, end, out_path, captions=False)
    render_t = time.perf_counter() - t1
    val = validate_output(out_path, expected_dur=end - start)
    print(f"  render: {render_t:.1f}s  valid={val.get('valid')}  {val.get('width')}x{val.get('height')}  "
          f"dur={val.get('duration')}  errs={val.get('errors')}")

    # Also center for comparison
    out_c = str(OUT / f"{name}_center.mp4")
    FFmpegRenderer(framing=CenterCropStrategy()).render(source, start, end, out_c, captions=False)

    return {
        "name": name,
        "source_duration": round(dur, 2),
        "clip_duration": round(end - start, 2),
        "analysis": report,
        "render_time": round(render_t, 2),
        "validation": {k: val.get(k) for k in ("valid", "width", "height", "duration", "errors", "playable")},
        "output": out_path,
    }


def main():
    cases = [
        ("A_center", "test_smart/speaker_center.mp4"),
        ("B_left", "test_smart/speaker_left.mp4"),
        ("C_right", "test_smart/speaker_right.mp4"),
        ("D_moving", "test_smart/speaker_moving.mp4"),
        ("F_noface", "test_smart/no_face.mp4"),
        ("real_doc", "longer_sample.mp4", 9.0, 25.0),
    ]
    results = []
    for c in cases:
        if len(c) == 2:
            name, src = c
            if not Path(src).exists():
                print(f"SKIP {name}: missing {src}")
                continue
            results.append(run_case(name, src))
        else:
            name, src, s, e = c
            if not Path(src).exists():
                print(f"SKIP {name}")
                continue
            results.append(run_case(name, src, s, e))

    summary = OUT / "report.json"
    summary.write_text(json.dumps(results, indent=2))
    print(f"\n{'='*60}\nSUMMARY → {summary}")
    for r in results:
        a = r["analysis"]
        print(f"  {r['name']}: mode={a.get('crop_mode') or a.get('fallback')}  "
              f"det={a.get('detections')}/{a.get('sampled_frames')}  "
              f"valid={r['validation'].get('valid')}  "
              f"t_det={a.get('detection_time')}s t_rend={r['render_time']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
