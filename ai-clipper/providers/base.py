"""Provider interfaces for the clipping pipeline."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, List, Optional


@dataclass
class WordTimestamp:
    word: str
    start: float
    end: float
    probability: float = 1.0


@dataclass
class TranscriptSegment:
    text: str
    start: float
    end: float
    words: List[WordTimestamp] = field(default_factory=list)
    speaker: Optional[str] = None


@dataclass
class Transcript:
    text: str
    segments: List[TranscriptSegment]
    language: str = "en"
    duration: float = 0.0


@dataclass
class Candidate:
    start: float
    end: float
    text: str
    score_hint: float = 0.0
    reason_hint: str = ""
    context_before: str = ""
    context_after: str = ""


@dataclass
class RankedClip:
    start: float
    end: float
    score: float
    reason: str
    hook: str
    standalone: bool
    suggested_title: str
    text: str = ""


class TranscriptionProvider(ABC):
    @abstractmethod
    def transcribe(self, audio_path: str) -> Transcript:
        """Return timestamped transcript. Must include word-level timestamps where possible."""
        ...


class RankingProvider(ABC):
    @abstractmethod
    def rank(self, candidates: List[Candidate], video_duration: float) -> List[RankedClip]:
        """Return validated, ranked clips. Timestamps must be within [0, video_duration]."""
        ...


class VideoRenderer(ABC):
    @abstractmethod
    def render_clip(self, source_path: str, start: float, end: float, output_path: str) -> str:
        """Cut [start, end] from source and write a valid MP4. Return output_path."""
        ...
