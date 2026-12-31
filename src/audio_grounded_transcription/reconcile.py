"""Multi-model transcription reconciliation and playability auditing."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .pitch import midi_to_name


@dataclass(frozen=True)
class NoteEvent:
    """Canonical note event shared across transcription models and truth JSON."""

    pitch: int
    start: float
    end: float
    velocity: int = 80
    track: int = 0
    confidence: float = 1.0
    grace: bool = False
    review: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ConflictItem:
    """Disputed note event detected when transcription sources disagree."""

    kind: str  # "missing_support" | "extra_candidate"
    source: str
    pitch: int
    pitch_name: str
    time: float
    confidence: float
    supporting_sources: tuple[str, ...]


@dataclass(frozen=True)
class PlayabilityIssue:
    """Playability or engraving anomaly detected on a canonical piano note list."""

    kind: str  # "hand_crossing" | "wide_span" | "same_pitch_overlap"
    time: float
    detail: str


def match_note_streams(
    reference: Sequence[NoteEvent],
    predictions: Sequence[NoteEvent],
    *,
    onset_tol_sec: float = 0.175,
) -> tuple[dict[int, NoteEvent], list[NoteEvent]]:
    """Optimally match predicted notes to reference notes per pitch via Hungarian assignment."""
    ref_by_pitch: dict[int, list[int]] = defaultdict(list)
    pred_by_pitch: dict[int, list[int]] = defaultdict(list)
    for idx, n in enumerate(reference):
        ref_by_pitch[n.pitch].append(idx)
    for idx, n in enumerate(predictions):
        pred_by_pitch[n.pitch].append(idx)

    used_pred: set[int] = set()
    matched: dict[int, NoteEvent] = {}
    sentinel = 1e6

    for pitch, ref_indices in ref_by_pitch.items():
        pred_indices = pred_by_pitch.get(pitch)
        if not pred_indices:
            continue
        ref_t = np.array([reference[i].start for i in ref_indices], dtype=np.float64)
        pred_t = np.array([predictions[j].start for j in pred_indices], dtype=np.float64)
        cost = np.abs(pred_t[None, :] - ref_t[:, None])
        cost[cost > onset_tol_sec] = sentinel

        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols):
            if cost[r, c] >= sentinel / 2.0:
                continue
            p_idx = pred_indices[c]
            used_pred.add(p_idx)
            matched[ref_indices[r]] = predictions[p_idx]

    unmatched = [n for j, n in enumerate(predictions) if j not in used_pred]
    return matched, unmatched


def reconcile_sources(
    anchor_notes: Sequence[NoteEvent],
    sources: Mapping[str, Sequence[NoteEvent]],
    *,
    onset_tol_sec: float = 0.175,
    min_consensus_sources: int = 2,
    extra_confidence_threshold: float = 0.5,
) -> tuple[list[dict], list[ConflictItem]]:
    """Cross-verify an anchor note list against multiple model/signal transcription streams.

    Returns:
        - per-note support records with matched evidence from each source
        - a conflict queue listing weakly supported anchor notes and high-confidence extras
    """
    support_table: list[dict] = [
        {"note": n.to_dict(), "pitch_name": midi_to_name(n.pitch), "matches": {}}
        for n in anchor_notes
    ]
    conflicts: list[ConflictItem] = []

    for source_name, stream in sources.items():
        matched, unmatched = match_note_streams(anchor_notes, stream, onset_tol_sec=onset_tol_sec)
        for idx, pred in matched.items():
            support_table[idx]["matches"][source_name] = pred.to_dict()
        for extra in unmatched:
            if extra.confidence >= extra_confidence_threshold:
                conflicts.append(
                    ConflictItem(
                        kind="extra_candidate",
                        source=source_name,
                        pitch=extra.pitch,
                        pitch_name=midi_to_name(extra.pitch),
                        time=extra.start,
                        confidence=extra.confidence,
                        supporting_sources=(source_name,),
                    )
                )

    for idx, row in enumerate(support_table):
        supporters = tuple(sorted(row["matches"].keys()))
        if len(supporters) < min_consensus_sources:
            n = anchor_notes[idx]
            conflicts.append(
                ConflictItem(
                    kind="missing_support",
                    source="anchor",
                    pitch=n.pitch,
                    pitch_name=midi_to_name(n.pitch),
                    time=n.start,
                    confidence=n.confidence,
                    supporting_sources=supporters,
                )
            )

    conflicts.sort(key=lambda c: (c.time, c.pitch, c.kind))
    return support_table, conflicts


def audit_playability(
    notes: Sequence[NoteEvent],
    *,
    rh_track: int = 0,
    lh_track: int = 1,
    chord_window_sec: float = 0.03,
    max_hand_span_semitones: int = 12,
    overlap_tol_sec: float = 0.005,
) -> list[PlayabilityIssue]:
    """Audit piano score note events for hand-crossings, >octave spans, and same-pitch overlaps."""
    issues: list[PlayabilityIssue] = []
    regular = sorted([n for n in notes if not n.grace], key=lambda n: (n.start, n.pitch))

    # Group simultaneous onsets into chords for span and crossing checks.
    groups: list[list[NoteEvent]] = []
    for n in regular:
        if groups and (n.start - groups[-1][0].start) <= chord_window_sec:
            groups[-1].append(n)
        else:
            groups.append([n])

    for grp in groups:
        t0 = grp[0].start
        rh = sorted({n.pitch for n in grp if n.track == rh_track})
        lh = sorted({n.pitch for n in grp if n.track == lh_track})
        if rh and lh and min(rh) <= max(lh):
            issues.append(
                PlayabilityIssue(
                    kind="hand_crossing",
                    time=t0,
                    detail=f"RH min {midi_to_name(min(rh))} <= LH max {midi_to_name(max(lh))}",
                )
            )
        for label, pitches in (("RH", rh), ("LH", lh)):
            if pitches and (max(pitches) - min(pitches)) > max_hand_span_semitones:
                span_names = " ".join(midi_to_name(p) for p in pitches)
                issues.append(
                    PlayabilityIssue(
                        kind="wide_span",
                        time=t0,
                        detail=f"{label} span {max(pitches) - min(pitches)} semitones: {span_names}",
                    )
                )

    # Check same-pitch overlaps within the same track.
    by_track_pitch: dict[tuple[int, int], list[NoteEvent]] = defaultdict(list)
    for n in regular:
        by_track_pitch[(n.track, n.pitch)].append(n)
    for (track_id, pitch), seq in by_track_pitch.items():
        seq.sort(key=lambda n: n.start)
        for a, b in zip(seq, seq[1:]):
            if b.start < a.end - overlap_tol_sec:
                issues.append(
                    PlayabilityIssue(
                        kind="same_pitch_overlap",
                        time=b.start,
                        detail=f"Track {track_id} {midi_to_name(pitch)} overlaps ({a.end:.3f}s > {b.start:.3f}s)",
                    )
                )

    issues.sort(key=lambda x: (x.time, x.kind))
    return issues
