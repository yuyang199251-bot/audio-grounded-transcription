"""Audio-Grounded Transcription: forensic audio verification and score QA toolkit."""

from .pitch import (
    inharmonic_partial_hz,
    midi_to_hz,
    hz_to_midi,
    midi_to_name,
    name_to_midi,
)
from .signals import (
    AudioTrack,
    load_audio,
    resample_audio,
    build_signal_variants,
)
from .forensics import (
    PartialReading,
    AttackCorrelationMatch,
    analyze_partials,
    detect_onset_novelty,
    spectral_peaks,
    correlate_attack_against_references,
    export_audition_slice,
)
from .reconcile import (
    NoteEvent,
    ConflictItem,
    PlayabilityIssue,
    match_note_streams,
    reconcile_sources,
    audit_playability,
)
from .verify import (
    MidiVerificationReport,
    LilyPondLogReport,
    PdfVerificationReport,
    verify_lilypond_log,
    verify_midi_against_truth,
    verify_midi_track_parity,
    verify_pdf_engraving,
)

__all__ = [
    "AudioTrack",
    "AttackCorrelationMatch",
    "ConflictItem",
    "LilyPondLogReport",
    "MidiVerificationReport",
    "NoteEvent",
    "PartialReading",
    "PdfVerificationReport",
    "PlayabilityIssue",
    "analyze_partials",
    "audit_playability",
    "build_signal_variants",
    "correlate_attack_against_references",
    "detect_onset_novelty",
    "export_audition_slice",
    "hz_to_midi",
    "inharmonic_partial_hz",
    "load_audio",
    "match_note_streams",
    "midi_to_hz",
    "midi_to_name",
    "name_to_midi",
    "reconcile_sources",
    "resample_audio",
    "spectral_peaks",
    "verify_lilypond_log",
    "verify_midi_against_truth",
    "verify_midi_track_parity",
    "verify_pdf_engraving",
]

__version__ = "0.1.0"
