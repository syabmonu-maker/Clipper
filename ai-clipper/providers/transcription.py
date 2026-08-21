"""Transcription providers."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import List

from .base import Transcript, TranscriptSegment, TranscriptionProvider, WordTimestamp


class FasterWhisperProvider(TranscriptionProvider):
    """Local CPU faster-whisper. Suitable for sandbox / offline. Production should use Groq/Deepgram."""

    def __init__(self, model_size: str = "base", device: str = "cpu", compute_type: str = "int8"):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            print(f"[STT] Loading faster-whisper model={self.model_size} device={self.device} compute={self.compute_type}")
            self._model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        return self._model

    def transcribe(self, audio_path: str) -> Transcript:
        model = self._load()
        t0 = time.perf_counter()
        segments_iter, info = model.transcribe(
            audio_path,
            word_timestamps=True,
            vad_filter=True,
            beam_size=1,  # speed over marginal accuracy for POC
        )
        segments: List[TranscriptSegment] = []
        full_text_parts: List[str] = []
        for seg in segments_iter:
            words = []
            if seg.words:
                for w in seg.words:
                    words.append(WordTimestamp(word=w.word, start=w.start, end=w.end, probability=getattr(w, "probability", 1.0)))
            text = seg.text.strip()
            if text:
                full_text_parts.append(text)
                segments.append(TranscriptSegment(
                    text=text,
                    start=float(seg.start),
                    end=float(seg.end),
                    words=words,
                ))
        elapsed = time.perf_counter() - t0
        print(f"[STT] Transcription finished in {elapsed:.1f}s | language={info.language} | segments={len(segments)}")
        duration = float(info.duration) if info.duration else (segments[-1].end if segments else 0.0)
        return Transcript(
            text=" ".join(full_text_parts),
            segments=segments,
            language=info.language or "en",
            duration=duration,
        )


class GroqWhisperProvider(TranscriptionProvider):
    """Production primary: Groq Whisper large-v3-turbo. Requires GROQ_API_KEY."""

    def __init__(self, model: str = "whisper-large-v3-turbo"):
        self.model = model
        self.api_key = os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY not set")

    def transcribe(self, audio_path: str) -> Transcript:
        # Placeholder for production; implement with official Groq SDK / HTTP when key available.
        raise NotImplementedError("Groq provider ready for production key; use FasterWhisperProvider in sandbox")
