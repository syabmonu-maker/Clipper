"""Ranking providers – local heuristic (default) + Claude (optional)."""
from __future__ import annotations

import json
import os
import re
import time
from typing import List

from pydantic import BaseModel, Field, field_validator

from providers.base import Candidate, RankedClip, RankingProvider
from pipeline.scoring import score_candidate


class RankedClipSchema(BaseModel):
    start: float
    end: float
    score: float = Field(ge=0, le=100)
    reason: str
    hook: str
    standalone: bool
    suggested_title: str

    @field_validator("end")
    @classmethod
    def end_after_start(cls, v, info):
        start = info.data.get("start")
        if start is not None and v <= start:
            raise ValueError("end must be > start")
        return v


class RankingResponseSchema(BaseModel):
    candidates: List[RankedClipSchema]


CLAUDE_SYSTEM = """You are an expert short-form video editor. Rank candidate moments for social media clips.
Return ONLY valid JSON:
{"candidates":[{"start":float,"end":float,"score":0-100,"reason":str,"hook":str,"standalone":bool,"suggested_title":str}]}
Prefer 15-50s standalone clips with strong hooks. Sort by score descending. Max 8 results.
"""


class LocalHeuristicRankingProvider(RankingProvider):
    """Fully local Engagement Potential scoring. No API keys required."""

    def rank(self, candidates: List[Candidate], video_duration: float) -> List[RankedClip]:
        print("[Ranking] LocalHeuristicRankingProvider (Engagement Potential Score)")
        ranked: List[RankedClip] = []
        for c in candidates:
            bd = score_candidate(c, video_duration)
            title = _make_title(c.text)
            hook = c.text.split(".")[0].strip()[:140] if c.text else ""
            ranked.append(RankedClip(
                start=max(0.0, c.start),
                end=min(video_duration, c.end),
                score=round(bd.total, 1),
                reason="; ".join(bd.reasons[:4]) or "transcript signals",
                hook=hook,
                standalone=bd.standalone >= 50,
                suggested_title=title,
                text=c.text,
            ))
        ranked.sort(key=lambda x: x.score, reverse=True)
        return ranked[:10]


class ClaudeRankingProvider(RankingProvider):
    def __init__(self, model: str = "claude-haiku-4-5-20251001"):
        self.model = model
        self.api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")

    def rank(self, candidates: List[Candidate], video_duration: float) -> List[RankedClip]:
        import anthropic
        client = anthropic.Anthropic(api_key=self.api_key)
        items = []
        for i, c in enumerate(candidates[:25]):
            items.append({
                "id": i, "start": round(c.start, 2), "end": round(c.end, 2),
                "text": c.text[:700],
                "context_before": (c.context_before or "")[-180:],
                "context_after": (c.context_after or "")[:180],
            })
        user_msg = f"Video duration: {video_duration:.1f}s\nCandidates:\n{json.dumps(items)}\nRank and return JSON only."
        t0 = time.perf_counter()
        resp = client.messages.create(
            model=self.model, max_tokens=2048, system=CLAUDE_SYSTEM,
            messages=[{"role": "user", "content": user_msg}],
        )
        print(f"[Claude] Ranking finished in {time.perf_counter()-t0:.1f}s")
        raw = resp.content[0].text if resp.content else ""
        match = re.search(r"\{[\s\S]*\}", raw)
        if not match:
            raise ValueError(f"Claude returned no JSON: {raw[:400]}")
        validated = RankingResponseSchema.model_validate(json.loads(match.group(0)))
        ranked = []
        for item in validated.candidates:
            start = max(0.0, min(item.start, video_duration - 0.5))
            end = max(start + 1.0, min(item.end, video_duration))
            ranked.append(RankedClip(
                start=start, end=end, score=item.score, reason=item.reason,
                hook=item.hook, standalone=item.standalone,
                suggested_title=item.suggested_title,
            ))
        ranked.sort(key=lambda x: x.score, reverse=True)
        return ranked


def _make_title(text: str, max_len: int = 55) -> str:
    text = text.strip()
    if not text:
        return "Clip"
    first = re.split(r"[.!?]", text)[0].strip()
    if len(first) > 12:
        text = first
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rsplit(" ", 1)[0] + "…"
