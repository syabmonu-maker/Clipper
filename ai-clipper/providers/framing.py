"""9:16 framing strategies: center crop and smart subject-aware crop."""
from __future__ import annotations

import json
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
YUNET_MODEL = ROOT / "models" / "face_detection_yunet_2023mar.onnx"


@dataclass
class FrameSpec:
    """Describes how to transform source frames to 1080x1920."""
    vf: str
    target_w: int = 1080
    target_h: int = 1920
    description: str = ""
    meta: dict = field(default_factory=dict)


class FramingStrategy(ABC):
    @abstractmethod
    def build(self, src_w: int, src_h: int) -> FrameSpec:
        ...

    def build_for_clip(
        self,
        source_path: str,
        start: float,
        end: float,
        src_w: int,
        src_h: int,
    ) -> FrameSpec:
        """Optional clip-aware path. Default: static build()."""
        return self.build(src_w, src_h)


class CenterCropStrategy(FramingStrategy):
    """Scale so the frame fills 9:16, then center-crop. No black bars."""

    def build(self, src_w: int, src_h: int) -> FrameSpec:
        target_aspect = 1080 / 1920
        src_aspect = src_w / max(1, src_h)
        if src_aspect > target_aspect:
            vf = "scale=-2:1920,crop=1080:1920"
        else:
            vf = "scale=1080:-2,crop=1080:1920"
        return FrameSpec(vf=vf, description="center_crop")


@dataclass
class FaceHit:
    t: float
    cx: float  # normalized 0..1 center x of dominant face
    cy: float
    score: float
    n_faces: int


class SmartCropStrategy(FramingStrategy):
    """
    Subject-aware 9:16 crop using YuNet face detection on sampled frames.

    - Samples ~3 fps (configurable)
    - Tracks dominant / most consistent face
    - EMA smoothing + dead-zone hysteresis
    - Falls back to center crop when confidence is poor
    """

    def __init__(
        self,
        sample_fps: float = 3.0,
        score_threshold: float = 0.55,
        dead_zone: float = 0.04,      # normalized x – ignore smaller moves
        ema_alpha: float = 0.35,
        min_detections: int = 3,
        analysis_width: int = 640,
    ):
        self.sample_fps = sample_fps
        self.score_threshold = score_threshold
        self.dead_zone = dead_zone
        self.ema_alpha = ema_alpha
        self.min_detections = min_detections
        self.analysis_width = analysis_width
        self._detector = None
        self.last_report: dict = {}

    def build(self, src_w: int, src_h: int) -> FrameSpec:
        # Static fallback when no clip context
        return CenterCropStrategy().build(src_w, src_h)

    def build_for_clip(
        self,
        source_path: str,
        start: float,
        end: float,
        src_w: int,
        src_h: int,
    ) -> FrameSpec:
        t0 = time.perf_counter()
        try:
            hits, n_sampled = self._detect_faces(source_path, start, end, src_w, src_h)
        except Exception as e:
            self.last_report = {"error": str(e), "fallback": "center"}
            return CenterCropStrategy().build(src_w, src_h)

        detect_t = time.perf_counter() - t0

        if len(hits) < self.min_detections:
            self.last_report = {
                "sampled_frames": n_sampled,
                "detections": len(hits),
                "fallback": "center",
                "reason": "insufficient_detections",
                "detection_time": round(detect_t, 3),
            }
            return CenterCropStrategy().build(src_w, src_h)

        t1 = time.perf_counter()
        path = self._smooth_path(hits)
        crop_xs = self._path_to_crop_x(path, src_w, src_h)
        path_t = time.perf_counter() - t1

        # Significant horizontal motion?
        xs = [c for _, c in crop_xs]
        span = max(xs) - min(xs) if xs else 0
        mean_x = sum(xs) / len(xs)

        target_aspect = 1080 / 1920
        src_aspect = src_w / max(1, src_h)

        if src_aspect <= target_aspect:
            # Already tall enough – center (or slight vertical bias unused)
            vf = "scale=1080:-2,crop=1080:1920"
            desc = "smart_crop_passthrough_tall"
            crop_mode = "center_tall"
        elif span < src_w * 0.03:
            # Stable subject – single crop position (no jitter)
            crop_w = int(round(src_h * target_aspect))
            crop_w = min(crop_w, src_w)
            x = int(max(0, min(src_w - crop_w, mean_x)))
            # scale height to 1920 then crop width; easier as crop then scale
            vf = f"crop={crop_w}:{src_h}:{x}:0,scale=1080:1920"
            desc = "smart_crop_static"
            crop_mode = "static"
        else:
            # Time-varying crop via piecewise-linear expression
            vf = self._build_moving_crop_vf(crop_xs, start, end, src_w, src_h)
            desc = "smart_crop_moving"
            crop_mode = "moving"

        self.last_report = {
            "sampled_frames": n_sampled,
            "detections": len(hits),
            "detection_time": round(detect_t, 3),
            "path_time": round(path_t, 3),
            "crop_mode": crop_mode,
            "crop_span_px": round(span, 1),
            "mean_crop_x": round(mean_x, 1),
            "fallback": None,
        }
        return FrameSpec(vf=vf, description=desc, meta=dict(self.last_report))

    # ── detection ──────────────────────────────────────────────

    def _get_detector(self, input_w: int, input_h: int):
        if not YUNET_MODEL.exists():
            raise FileNotFoundError(f"YuNet model missing: {YUNET_MODEL}")
        import cv2
        det = cv2.FaceDetectorYN_create(
            str(YUNET_MODEL),
            "",
            (input_w, input_h),
            self.score_threshold,
            0.3,
            5000,
        )
        return det

    def _detect_faces(
        self,
        source_path: str,
        start: float,
        end: float,
        src_w: int,
        src_h: int,
    ) -> Tuple[List[FaceHit], int]:
        import cv2
        import numpy as np

        duration = max(0.5, end - start)
        # analysis height keeps aspect
        aw = self.analysis_width
        ah = max(64, int(round(aw * src_h / max(1, src_w))))

        # Extract sampled frames via ffmpeg pipe (low-res, no full decode to disk)
        fps = self.sample_fps
        n_expect = max(1, int(duration * fps))
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start:.3f}",
            "-t", f"{duration:.3f}",
            "-i", source_path,
            "-vf", f"fps={fps},scale={aw}:{ah}",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "pipe:1",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        frame_bytes = aw * ah * 3
        det = self._get_detector(aw, ah)

        hits: List[FaceHit] = []
        n_sampled = 0
        # Track identity by x-position history for multi-person
        while True:
            raw = proc.stdout.read(frame_bytes) if proc.stdout else b""
            if len(raw) < frame_bytes:
                break
            n_sampled += 1
            t = start + (n_sampled - 1) / fps
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((ah, aw, 3))
            det.setInputSize((aw, ah))
            _, faces = det.detect(frame)
            if faces is None or len(faces) == 0:
                continue
            # faces: x, y, w, h, score, ...
            # YuNet face vector: x,y,w,h, landmarks..., score(at index 14)
            best = None
            for f in faces:
                score = float(f[14]) if len(f) > 14 else float(f[4])
                if score < self.score_threshold:
                    continue
                cx = (float(f[0]) + float(f[2]) / 2.0) / aw
                cy = (float(f[1]) + float(f[3]) / 2.0) / ah
                area = float(f[2]) * float(f[3])
                rank = score * (1 + area / (aw * ah))
                if best is None or rank > best[0]:
                    best = (rank, cx, cy, score, len(faces))
            if best:
                hits.append(FaceHit(t=t, cx=best[1], cy=best[2], score=best[3], n_faces=best[4]))

        proc.wait(timeout=30)
        return hits, n_sampled

    def _smooth_path(self, hits: List[FaceHit]) -> List[Tuple[float, float]]:
        """EMA + dead-zone on normalized cx. Prefer consistently visible subject."""
        # Dominant subject: median of cx among high-score hits, then track nearest
        sorted_hits = sorted(hits, key=lambda h: h.t)
        cx0 = sorted([h.cx for h in sorted_hits], key=lambda x: x)[len(sorted_hits) // 2]
        smoothed = []
        prev = cx0
        for h in sorted_hits:
            # Prefer face near previous track (multi-person stability)
            target = h.cx
            if abs(h.cx - prev) > 0.25 and h.n_faces > 1:
                # jump – keep previous bias slightly
                target = 0.7 * prev + 0.3 * h.cx
            delta = target - prev
            if abs(delta) < self.dead_zone:
                cx = prev  # hysteresis
            else:
                cx = prev + self.ema_alpha * delta
            cx = max(0.0, min(1.0, cx))
            smoothed.append((h.t, cx))
            prev = cx
        return smoothed

    def _path_to_crop_x(
        self, path: List[Tuple[float, float]], src_w: int, src_h: int
    ) -> List[Tuple[float, float]]:
        """Map normalized face cx → crop left x so face sits near horizontal center of 9:16 window."""
        target_aspect = 1080 / 1920
        crop_w = int(round(src_h * target_aspect))
        crop_w = min(crop_w, src_w)
        out = []
        for t, cx in path:
            face_x = cx * src_w
            # center the crop on face
            x = face_x - crop_w / 2.0
            x = max(0, min(src_w - crop_w, x))
            out.append((t, x))
        return out

    def _build_moving_crop_vf(
        self,
        crop_xs: List[Tuple[float, float]],
        start: float,
        end: float,
        src_w: int,
        src_h: int,
    ) -> str:
        """Piecewise-linear crop x(t) for FFmpeg crop filter."""
        target_aspect = 1080 / 1920
        crop_w = int(round(src_h * target_aspect))
        crop_w = min(crop_w, src_w)

        # Relative times inside the clipped segment (ffmpeg -ss makes t start ~0)
        pts = [(max(0.0, t - start), x) for t, x in crop_xs]
        if not pts:
            x0 = (src_w - crop_w) // 2
            return f"crop={crop_w}:{src_h}:{x0}:0,scale=1080:1920"

        # Downsample to ≤12 keyframes to keep expression small
        if len(pts) > 12:
            step = len(pts) / 12.0
            pts = [pts[int(i * step)] for i in range(12)]

        # Build nested if expression: x = if(lt(t,t1), lerp0, if(lt(t,t2), lerp1, ...))
        def lerp_expr(t0, x0, t1, x1):
            if abs(t1 - t0) < 1e-3:
                return f"{x0:.1f}"
            # x0 + (x1-x0)*(t-t0)/(t1-t0)
            return f"{x0:.1f}+({x1:.1f}-{x0:.1f})*(t-{t0:.3f})/{(t1-t0):.3f}"

        expr = f"{pts[-1][1]:.1f}"
        for i in range(len(pts) - 2, -1, -1):
            t0, x0 = pts[i]
            t1, x1 = pts[i + 1]
            seg = lerp_expr(t0, x0, t1, x1)
            expr = f"if(lt(t\\,{t1:.3f})\\,{seg}\\,{expr})"

        return f"crop={crop_w}:{src_h}:'{expr}':0,scale=1080:1920"


class FaceTrackingStrategy(SmartCropStrategy):
    """Alias for SmartCropStrategy."""
    pass


class SpeakerTrackingStrategy(SmartCropStrategy):
    """Alias – speaker tracking uses same face-based path for MVP."""
    pass


def get_strategy(name: str = "center") -> FramingStrategy:
    name = (name or "center").lower().strip()
    if name in ("smart", "face", "face_tracking", "speaker", "speaker_tracking"):
        return SmartCropStrategy()
    return CenterCropStrategy()
