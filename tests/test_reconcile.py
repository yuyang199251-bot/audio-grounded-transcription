from audio_grounded_transcription.reconcile import (
    NoteEvent,
    audit_playability,
    match_note_streams,
    reconcile_sources,
)


def test_hungarian_matching_and_reconcile():
    anchor = [
        NoteEvent(pitch=60, start=0.50, end=1.00, track=0),
        NoteEvent(pitch=64, start=0.50, end=1.00, track=0),
        NoteEvent(pitch=67, start=1.00, end=1.50, track=0),
    ]
    kong = [
        NoteEvent(pitch=60, start=0.51, end=1.01, confidence=0.95),
        NoteEvent(pitch=64, start=0.49, end=0.99, confidence=0.90),
        NoteEvent(pitch=72, start=1.20, end=1.60, confidence=0.88),  # extra candidate
    ]
    transkun = [
        NoteEvent(pitch=60, start=0.505, end=1.00, confidence=0.92),
        NoteEvent(pitch=64, start=0.502, end=1.00, confidence=0.91),
        NoteEvent(pitch=67, start=1.01, end=1.50, confidence=0.80),
    ]

    matched, unmatched = match_note_streams(anchor, kong)
    assert len(matched) == 2
    assert len(unmatched) == 1 and unmatched[0].pitch == 72

    support, conflicts = reconcile_sources(
        anchor,
        {"kong": kong, "transkun": transkun},
        min_consensus_sources=2,
        extra_confidence_threshold=0.5,
    )
    assert len(support) == 3
    kinds = {(c.kind, c.pitch) for c in conflicts}
    assert ("missing_support", 67) in kinds
    assert ("extra_candidate", 72) in kinds


def test_playability_audit_flags_crossing_span_and_overlap():
    notes = [
        # Hand crossing: RH=58 (Bb3) <= LH=60 (C4)
        NoteEvent(pitch=58, start=0.0, end=0.5, track=0),
        NoteEvent(pitch=60, start=0.0, end=0.5, track=1),
        # Wide span in RH: C4 (60) to E5 (76) = 16 semitones > 12
        NoteEvent(pitch=60, start=1.0, end=1.5, track=0),
        NoteEvent(pitch=76, start=1.0, end=1.5, track=0),
        # Same-pitch overlap on RH: second C4 starts before first ends
        NoteEvent(pitch=60, start=1.3, end=1.8, track=0),
    ]
    issues = audit_playability(notes)
    kinds = {issue.kind for issue in issues}
    assert kinds == {"hand_crossing", "wide_span", "same_pitch_overlap"}
