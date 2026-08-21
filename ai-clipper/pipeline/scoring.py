"""Deterministic Engagement Potential scoring – improved with quality penalties."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

from providers.base import Candidate

WEIGHTS = {
    "hook": 0.16,
    "novelty": 0.10,
    "emotion": 0.08,
    "story_payoff": 0.14,
    "clarity": 0.12,
    "standalone": 0.14,
    "curiosity": 0.10,
    "info_density": 0.08,
    "duration": 0.08,
}

QUESTION_RE = re.compile(r"\?")
NUMBER_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?%?\b|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|"
    r"hundred|thousand|million|billion|miles?|years?|percent)\b", re.I
)
CONTRAST_RE = re.compile(
    r"\b(?:but|however|yet|although|instead|rather|actually|surprisingly|"
    r"unexpectedly|on the other hand|in contrast|despite)\b", re.I
)
EMOTION_RE = re.compile(
    r"\b(?:amazing|incredible|shocking|terrifying|beautiful|love|hate|fear|hope|"
    r"dream|crisis|disaster|miracle|heart|pain|joy|angry|excited|worried|proud|"
    r"grateful|sorry|never|always|impossible|unbelievable|powerful|devastating|"
    r"inspiring|wonder|awe)\b", re.I
)
STORY_RE = re.compile(
    r"\b(?:story|once|when i|i remember|years ago|back then|suddenly|then|"
    r"finally|the day|one day|it happened|ended up|turned out|born|grow up|"
    r"meet someone|you're about to)\b", re.I
)
CONCLUSION_RE = re.compile(
    r"\b(?:so|therefore|in conclusion|the point is|what this means|the key|"
    r"remember|never forget|that's why|in the end|ultimately|the lesson|"
    r"you're about to|this is why)\b", re.I
)
CURIOSITY_RE = re.compile(
    r"\b(?:what if|imagine|secret|hidden|nobody|most people|you might|"
    r"did you know|here's why|the reason|surprising|weird|strange|mystery|"
    r"what would it be like|to witness)\b", re.I
)
FILLER_RE = re.compile(
    r"\b(?:um|uh|like|you know|sort of|kind of|basically|literally|right|yeah)\b", re.I
)
WEAK_OPEN_RE = re.compile(
    r"^(?:and|so|well|okay|alright|um|uh|the|a|an|this|that|it|he|she|they)\b", re.I
)


@dataclass
class ScoreBreakdown:
    hook: float = 0.0
    novelty: float = 0.0
    emotion: float = 0.0
    story_payoff: float = 0.0
    clarity: float = 0.0
    standalone: float = 0.0
    curiosity: float = 0.0
    info_density: float = 0.0
    duration: float = 0.0
    filler_penalty: float = 0.0
    context_penalty: float = 0.0
    incomplete_penalty: float = 0.0
    total: float = 0.0
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "hook": round(self.hook, 1),
            "novelty": round(self.novelty, 1),
            "emotion": round(self.emotion, 1),
            "story_payoff": round(self.story_payoff, 1),
            "clarity": round(self.clarity, 1),
            "standalone": round(self.standalone, 1),
            "curiosity": round(self.curiosity, 1),
            "info_density": round(self.info_density, 1),
            "duration": round(self.duration, 1),
            "filler_penalty": round(self.filler_penalty, 1),
            "context_penalty": round(self.context_penalty, 1),
            "incomplete_penalty": round(self.incomplete_penalty, 1),
            "engagement_potential": round(self.total, 1),
            "reasons": self.reasons[:7],
        }


def score_candidate(c: Candidate, video_duration: float) -> ScoreBreakdown:
    text = c.text.strip()
    lower = text.lower()
    words = text.split()
    n_words = max(1, len(words))
    dur = max(0.1, c.end - c.start)
    bd = ScoreBreakdown()
    sents = [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip()) > 3]

    # --- Hook ---
    first = sents[0] if sents else text[:80]
    if QUESTION_RE.search(first):
        bd.hook += 50
        bd.reasons.append("opens with question")
    if CURIOSITY_RE.search(first):
        bd.hook += 25
        bd.reasons.append("curiosity opener")
    if NUMBER_RE.search(first):
        bd.hook += 15
    if not WEAK_OPEN_RE.search(first) and len(first.split()) <= 14:
        bd.hook += 15
    if WEAK_OPEN_RE.search(first):
        bd.hook -= 20
        bd.reasons.append("weak opening word")
    bd.hook = max(0, min(100, bd.hook))

    # --- Novelty / contrast ---
    contrasts = len(CONTRAST_RE.findall(text))
    bd.novelty = min(100, contrasts * 30 + (20 if NUMBER_RE.search(text) else 0))
    if contrasts:
        bd.reasons.append(f"contrast ({contrasts})")

    # --- Emotion (capped – alone should not dominate) ---
    emos = len(EMOTION_RE.findall(text))
    bd.emotion = min(70, emos * 18)  # hard cap
    if emos:
        bd.reasons.append(f"emotion words ({emos})")

    # --- Story / payoff ---
    story = len(STORY_RE.findall(text))
    concl = len(CONCLUSION_RE.findall(text))
    bd.story_payoff = min(100, story * 22 + concl * 28)
    if story:
        bd.reasons.append("story markers")
    if concl:
        bd.reasons.append("payoff/conclusion")

    # --- Clarity ---
    avg_len = n_words / max(1, len(sents))
    if 6 <= avg_len <= 20:
        bd.clarity = 75
    elif 4 <= avg_len <= 28:
        bd.clarity = 50
    else:
        bd.clarity = 25
    if text.rstrip().endswith((".", "!", "?")):
        bd.clarity = min(100, bd.clarity + 15)

    # --- Standalone ---
    bd.standalone = 55
    # Heavy early pronouns without setup → missing context
    early = lower[:50]
    if re.search(r"\b(this|that|it|they|he|she|those|these)\b", early) and not re.search(
        r"\b(i|we|you|the|a|an)\b", early
    ):
        bd.standalone -= 30
        bd.context_penalty += 25
        bd.reasons.append("possible missing context")
    if QUESTION_RE.search(text) or CONCLUSION_RE.search(text) or NUMBER_RE.search(text):
        bd.standalone += 20
    if len(sents) >= 2:
        bd.standalone += 10
    bd.standalone = max(0, min(100, bd.standalone))

    # --- Curiosity ---
    cur = len(CURIOSITY_RE.findall(text)) + (1 if QUESTION_RE.search(text) else 0)
    bd.curiosity = min(100, cur * 28)
    if cur:
        bd.reasons.append("curiosity signals")

    # --- Info density ---
    nums = len(NUMBER_RE.findall(text))
    unique_ratio = len(set(w.lower() for w in words)) / n_words
    bd.info_density = min(100, nums * 18 + unique_ratio * 45)
    if nums:
        bd.reasons.append(f"numbers ({nums})")

    # --- Duration ---
    if 18 <= dur <= 45:
        bd.duration = 100
        bd.reasons.append(f"ideal duration ({dur:.0f}s)")
    elif 12 <= dur < 18 or 45 < dur <= 58:
        bd.duration = 65
    elif 8 <= dur < 12 or 58 < dur <= 70:
        bd.duration = 35
    else:
        bd.duration = 10

    # --- Filler ---
    fillers = len(FILLER_RE.findall(text))
    bd.filler_penalty = min(35, (fillers / n_words) * 180)
    if fillers > 2:
        bd.reasons.append(f"filler (−{bd.filler_penalty:.0f})")

    # --- Incomplete thought penalty ---
    if not text.rstrip().endswith((".", "!", "?")) and len(sents) < 2:
        bd.incomplete_penalty += 20
        bd.reasons.append("incomplete thought")
    if n_words < 15:
        bd.incomplete_penalty += 15
        bd.reasons.append("too short for complete idea")

    raw = (
        WEIGHTS["hook"] * bd.hook
        + WEIGHTS["novelty"] * bd.novelty
        + WEIGHTS["emotion"] * bd.emotion
        + WEIGHTS["story_payoff"] * bd.story_payoff
        + WEIGHTS["clarity"] * bd.clarity
        + WEIGHTS["standalone"] * bd.standalone
        + WEIGHTS["curiosity"] * bd.curiosity
        + WEIGHTS["info_density"] * bd.info_density
        + WEIGHTS["duration"] * bd.duration
    )
    penalties = bd.filler_penalty * 0.45 + bd.context_penalty * 0.5 + bd.incomplete_penalty * 0.5
    bd.total = max(0.0, min(100.0, raw - penalties))
    return bd
