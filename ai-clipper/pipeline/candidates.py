"""Improved candidate detection, boundary refine, diversity-aware selection."""
from __future__ import annotations

import re
from typing import List, Tuple

from providers.base import Candidate, Transcript, WordTimestamp
from pipeline.scoring import score_candidate


def detect_candidates(
    transcript: Transcript,
    min_dur: float = 10.0,
    max_dur: float = 55.0,
    max_candidates: int = 50,
) -> List[Candidate]:
    segs = transcript.segments
    if not segs:
        return []

    candidates: List[Candidate] = []
    n = len(segs)

    # 1. All reasonable consecutive windows
    for i in range(n):
        text_parts = []
        start = segs[i].start
        end = segs[i].end
        for j in range(i, n):
            text_parts.append(segs[j].text)
            end = segs[j].end
            dur = end - start
            if dur > max_dur + 8:
                break
            if min_dur <= dur <= max_dur:
                text = " ".join(text_parts).strip()
                if len(text.split()) >= 8:
                    before = " ".join(s.text for s in segs[max(0, i - 2):i])
                    after = " ".join(s.text for s in segs[j + 1:min(n, j + 3)])
                    candidates.append(Candidate(
                        start=start, end=end, text=text,
                        score_hint=0.0, reason_hint="window",
                        context_before=before, context_after=after,
                    ))

    # 2. Question-centered
    for i, seg in enumerate(segs):
        if "?" in seg.text:
            for back in range(0, 3):
                for fwd in range(0, 4):
                    si = max(0, i - back)
                    ei = min(n - 1, i + fwd)
                    start, end = segs[si].start, segs[ei].end
                    if min_dur * 0.6 <= (end - start) <= max_dur + 12:
                        text = " ".join(s.text for s in segs[si:ei + 1]).strip()
                        if len(text.split()) >= 6:
                            candidates.append(Candidate(
                                start=start, end=end, text=text,
                                score_hint=1.2, reason_hint="question",
                                context_before="", context_after="",
                            ))

    # 3. Pause boundaries
    for i in range(n - 1):
        gap = segs[i + 1].start - segs[i].end
        if gap >= 0.7:
            end = segs[i].end
            for back in range(0, min(i + 1, 6)):
                si = i - back
                start = segs[si].start
                if min_dur <= (end - start) <= max_dur:
                    text = " ".join(s.text for s in segs[si:i + 1]).strip()
                    if len(text.split()) >= 8:
                        candidates.append(Candidate(
                            start=start, end=end, text=text,
                            score_hint=0.7, reason_hint="pause",
                            context_before="", context_after=segs[i + 1].text,
                        ))

    # 4. Strong-signal starts
    signal_re = re.compile(
        r"\b(?:but|however|actually|secret|mistake|never|always|percent|%|"
        r"\d+|what if|imagine|you're about|born|miracle)\b|\?",
        re.I,
    )
    for i, seg in enumerate(segs):
        if signal_re.search(seg.text):
            for length in range(1, min(5, n - i + 1)):
                ei = i + length - 1
                start, end = segs[i].start, segs[ei].end
                if min_dur * 0.7 <= (end - start) <= max_dur + 5:
                    text = " ".join(s.text for s in segs[i:ei + 1]).strip()
                    candidates.append(Candidate(
                        start=start, end=end, text=text,
                        score_hint=0.9, reason_hint="signal",
                        context_before="", context_after="",
                    ))

    # Score
    for c in candidates:
        bd = score_candidate(c, transcript.duration)
        c.score_hint = bd.total

    candidates.sort(key=lambda c: c.score_hint, reverse=True)
    deduped = _dedup_overlapping(candidates, iou_threshold=0.50)
    return deduped[:max_candidates]


def select_diverse_top(
    ranked: List,  # List[RankedClip]
    k: int = 5,
    min_gap: float = 25.0,
) -> List:
    """Pick top-k with temporal diversity – avoid all clips from same region."""
    if not ranked:
        return []
    selected = []
    for c in ranked:
        mid = (c.start + c.end) / 2
        if any(abs(mid - (s.start + s.end) / 2) < min_gap for s in selected):
            continue
        selected.append(c)
        if len(selected) >= k:
            break
    # If still short, fill with next best regardless of gap
    if len(selected) < k:
        for c in ranked:
            if c not in selected:
                selected.append(c)
            if len(selected) >= k:
                break
    return selected


def _dedup_overlapping(cands: List[Candidate], iou_threshold: float = 0.50) -> List[Candidate]:
    kept: List[Candidate] = []
    for c in cands:
        overlap = False
        for k in kept:
            inter = max(0.0, min(c.end, k.end) - max(c.start, k.start))
            union = max(c.end, k.end) - min(c.start, k.start)
            if union > 0 and inter / union >= iou_threshold:
                overlap = True
                break
        if not overlap:
            kept.append(c)
    return kept


def refine_boundaries(
    start: float,
    end: float,
    transcript: Transcript,
    pad_before: float = 0.20,
    pad_after: float = 0.30,
    target_min: float = 10.0,
    target_max: float = 55.0,
) -> Tuple[float, float]:
    words: List[WordTimestamp] = []
    for seg in transcript.segments:
        words.extend(seg.words)

    if not words:
        s, e = start, end
        for seg in transcript.segments:
            if seg.start <= start <= seg.end:
                s = seg.start
            if seg.start <= end <= seg.end:
                e = seg.end
        s = max(0.0, s - pad_before)
        e = min(transcript.duration, e + pad_after)
        return round(s, 3), round(e, 3)

    def nearest_start(t: float) -> float:
        best, best_d = words[0].start, abs(t - words[0].start)
        for w in words:
            d = abs(w.start - t)
            if d < best_d:
                best_d, best = d, w.start
        return best

    def nearest_end(t: float) -> float:
        best, best_d = words[-1].end, abs(t - words[-1].end)
        for w in words:
            d = abs(w.end - t)
            if d < best_d:
                best_d, best = d, w.end
        return best

    s = nearest_start(start)
    e = nearest_end(end)
    s = max(0.0, s - pad_before)
    e = min(transcript.duration, e + pad_after)
    if e - s < target_min:
        e = min(transcript.duration, s + target_min)
    if e - s > target_max:
        e = s + target_max
    return round(s, 3), round(e, 3)
